"""
HTTP API that drives the same Cartesia Line WebSocket protocol as `cartesia chat <port>`:
`user_state` (speaking) -> `message` (user text) -> `user_state` (idle) per user turn,
using the real `line.voice_agent_app.ConversationRunner` (identical to the CLI).

Mount with `mount(fastapi_app, get_agent, pre_call_handler)`; start the app via
`run_with_chat_api.py` so `main.py` stays unchanged.

Env: `CARTESIA_CHAT_AGENT_WAIT_SEC` (default 300) — max wait for each agent `process()` turn
before reading the WebSocket outbox. Do not rely on inter-token silence; the LLM often pauses
longer than 1–2s between streamed chunks.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
import uuid
from asyncio import QueueEmpty
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Optional

from fastapi import APIRouter, HTTPException

from src.speech_text import join_speech_chunks
from line.voice_agent_app import (
    AgentConfig,
    AgentEnv,
    CallRequest,
    ConversationRunner,
    PreCallResult,
)
from pydantic import BaseModel, Field

# Max time to wait for agent.process to finish (streaming LLM) before reading the outbox.
# Do not use inter-chunk "silence" alone: the LLM often pauses >2s between tokens.
_DEFAULT_AGENT_WAIT_SEC = 300.0

logger = logging.getLogger(__name__)

_get_agent: Optional[Callable[..., Awaitable[Any]]] = None
_pre_call_handler: Optional[Callable[[CallRequest], Awaitable[Optional[PreCallResult]]]] = None

router = APIRouter(prefix="/v1", tags=["cartesia-chat"])


def mount(
    fastapi_app: Any,
    *,
    get_agent: Callable[..., Awaitable[Any]],
    pre_call_handler: Optional[Callable[[CallRequest], Awaitable[Optional[PreCallResult]]]] = None,
) -> None:
    global _get_agent, _pre_call_handler
    _get_agent = get_agent
    _pre_call_handler = pre_call_handler
    fastapi_app.include_router(router)


def _agent_wait_seconds() -> float:
    return float(os.environ.get("CARTESIA_CHAT_AGENT_WAIT_SEC", str(_DEFAULT_AGENT_WAIT_SEC)))


class _MemoryWebSocket:
    """Minimal async WebSocket stand-in for ConversationRunner (in-process)."""

    def __init__(self, inbox: asyncio.Queue, outbox: asyncio.Queue) -> None:
        self._in = inbox
        self._out = outbox

    async def accept(self) -> None:
        return

    async def receive_json(self) -> Any:
        return await self._in.get()

    async def send_json(self, data: Any) -> None:
        if isinstance(data, dict):
            await self._out.put(data)
        else:
            await self._out.put(json.loads(json.dumps(data, default=str)))

    async def close(self) -> None:
        return


@dataclass
class _Session:
    id: str
    inbox: asyncio.Queue = field(default_factory=asyncio.Queue)
    outbox: asyncio.Queue = field(default_factory=asyncio.Queue)
    call_request: Optional[CallRequest] = None
    # Same ConversationRunner instance the background task is running; used to await agent turns.
    runner: Optional[ConversationRunner] = None
    runner_task: Optional[asyncio.Task] = None
    turn_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    closed: bool = False
    pre_call_config: dict[str, Any] | None = None  # TTS/STT from pre_call_handler (like POST /chats)

    def ws(self) -> _MemoryWebSocket:
        return _MemoryWebSocket(self.inbox, self.outbox)


_sessions: dict[str, _Session] = {}


def _max_sessions() -> int:
    import os

    return int(os.environ.get("CARTESIA_CHAT_MAX_SESSIONS", "256"))


async def _apply_pre_call(req: CallRequest) -> dict[str, Any] | None:
    """Merge metadata into `req` and return pre_call `config` dict (if any), matching VoiceAgentApp /chats."""
    if not _pre_call_handler:
        return None
    result = await _pre_call_handler(req)
    if result is None:
        raise HTTPException(status_code=403, detail="Call rejected (pre_call_handler returned None)")
    if result.metadata:
        req.metadata = {**(req.metadata or {}), **result.metadata}
    return result.config


def _call_from_payload(payload: dict[str, Any] | None) -> CallRequest:
    p = payload or {}
    from_val = p.get("from", p.get("from_", "unknown"))
    metadata = dict(p.get("metadata") or {})
    metadata["cartesia_chat_api"] = True
    metadata["cartesia_transport"] = "http"
    return CallRequest(
        call_id=p.get("call_id", "unknown"),
        from_=from_val,
        to=p.get("to", "unknown"),
        agent_call_id=p.get("agent_call_id", p.get("call_id", "unknown")),
        agent=AgentConfig(**(p.get("agent") or {})),
        metadata=metadata,
    )


def _finalize_http_chat_turn_trace(runner: ConversationRunner | None) -> None:
    """Text chat has no TTS ``AgentTurnEnded``; commit deferred Langfuse traces after each HTTP turn."""
    if runner is None:
        return
    env = getattr(runner, "env", None)
    if env is None:
        return
    try:
        from src.logging.langfuse_tracing import end_pending_trace_safely

        end_pending_trace_safely(env)
    except Exception:
        logger.debug("HTTP chat Langfuse finalize skipped", exc_info=True)


async def _start_runner(sess: _Session, call_request: CallRequest) -> None:
    if not _get_agent:
        raise HTTPException(status_code=500, detail="get_agent is not bound; mount the router on startup")

    config = await _apply_pre_call(call_request)
    sess.call_request = call_request
    sess.pre_call_config = config if config else None
    env = AgentEnv(asyncio.get_running_loop())
    setattr(env, "cartesia_chat_api", True)
    setattr(env, "cartesia_transport", "http")
    try:
        spec = await _get_agent(env, call_request)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"get_agent failed: {e!s}") from e

    w = sess.ws()
    r = ConversationRunner(w, spec, env)
    sess.runner = r

    async def _run() -> None:
        try:
            await r.run()
        except asyncio.CancelledError:
            raise
        except Exception:
            # Runner may log; end session
            if not sess.closed:
                await sess.outbox.put({"type": "error", "content": "ConversationRunner crashed (see server logs)."})
        finally:
            sess.closed = True

    sess.runner_task = asyncio.create_task(_run())
    # Let CallStarted and any greeting begin
    await asyncio.sleep(0)


async def _wait_for_line_agent_task(
    cr: Optional[ConversationRunner], timeout: float
) -> None:
    """
    Wait until ConversationRunner has no running agent `process()` task, or until timeout.

    The Line receive loop does not await `agent_task`; if we read the outbox with a "silence"
    heuristic, we return mid-stream, leave later chunks in the queue, and the next user turn
    can misbehave or appear to hang.
    """
    if cr is None:
        return
    deadline = time.monotonic() + timeout
    # Let the run loop consume our queued user_state / message / idle events.
    await asyncio.sleep(0.15)
    t0 = time.monotonic()
    saw_running = False
    while time.monotonic() < deadline:
        t = cr.agent_task
        if t is not None and not t.done():
            saw_running = True
        elif t is not None and t.done():
            return
        # t is None: not started yet, or cleared between cancel and next _start_agent_task
        if not saw_running and (time.monotonic() - t0) > 2.0:
            return
        await asyncio.sleep(0.02)
    logger.warning(
        "Timed out after %.0fs waiting for line agent task to finish",
        timeout,
    )


def _drain_outbox_fully(out: asyncio.Queue) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    while True:
        try:
            items.append(out.get_nowait())
        except QueueEmpty:
            return items


async def _drain_outbox_after_agent(out: asyncio.Queue) -> list[dict[str, Any]]:
    await asyncio.sleep(0)
    items = _drain_outbox_fully(out)
    await asyncio.sleep(0.02)
    items.extend(_drain_outbox_fully(out))
    return items


def _queue_agent_delivery_acks(sess: _Session, events: list[dict[str, Any]]) -> None:
    """
    Mirror delivered assistant speech back into Line history.

    Real Cartesia clients acknowledge played assistant audio with ``agent_state`` and
    ``agent_speech`` messages. The HTTP chat shim has no TTS client, but the Line
    runner still needs those acknowledgements so prior assistant/tool output is
    merged before the next user turn instead of after it.
    """
    speech_parts: list[str] = []
    for event in events:
        if event.get("type") != "message":
            continue
        text = str(event.get("content") or "")
        if text:
            speech_parts.append(text)
    if not speech_parts:
        return

    sess.inbox.put_nowait({"type": "agent_state", "value": "speaking"})
    for text in speech_parts:
        sess.inbox.put_nowait({"type": "agent_speech", "content": text})
    sess.inbox.put_nowait({"type": "agent_state", "value": "idle"})
    logger.debug("Queued %d agent speech acknowledgement(s) for HTTP chat", len(speech_parts))


_MAX_AUTO_ACK_ROUNDS = 5
_TAKE_BUTTON_OUT = "TakeButtonAcknowledgemt"
_SHOW_INSTRUCTIONS_OUT = "show_instructions"


def _simulator_auto_ack_enabled(sess: _Session) -> bool:
    req = sess.call_request
    if req is None:
        return False
    meta = req.metadata or {}
    return bool(meta.get("simulator_auto_ack_ui"))


def _acks_for_wire_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    need_take = False
    need_instructions = False
    for event in events:
        if event.get("type") != "custom":
            continue
        meta = event.get("metadata")
        if not isinstance(meta, dict):
            continue
        ctype = str(meta.get("type") or "").strip()
        if ctype == _TAKE_BUTTON_OUT:
            need_take = True
        if ctype == _SHOW_INSTRUCTIONS_OUT or meta.get("action") == _SHOW_INSTRUCTIONS_OUT:
            need_instructions = True
    out: list[dict[str, Any]] = []
    if need_take:
        out.append({"type": "custom", "metadata": {"type": "TakeButtonAcknowledgementAck"}})
    if need_instructions:
        out.append({"type": "custom", "metadata": {"action": "agreed"}})
    return out


async def _drain_with_auto_ui_acks(sess: _Session, agent_wait: float) -> list[dict[str, Any]]:
    """Drain outbox; inject TakeButton / instructions acks when ``simulator_auto_ack_ui`` is set."""
    if not _simulator_auto_ack_enabled(sess):
        raw = await _drain_outbox_after_agent(sess.outbox)
        _queue_agent_delivery_acks(sess, raw)
        return _coalesce_consecutive_message_events(raw)

    all_raw: list[dict[str, Any]] = []
    for _ in range(_MAX_AUTO_ACK_ROUNDS):
        await _wait_for_line_agent_task(sess.runner, agent_wait)
        batch = await _drain_outbox_after_agent(sess.outbox)
        all_raw.extend(batch)
        acks = _acks_for_wire_events(batch)
        if not acks:
            break
        for ack in acks:
            sess.inbox.put_nowait(ack)
    _queue_agent_delivery_acks(sess, all_raw)
    return _coalesce_consecutive_message_events(all_raw)


def _coalesce_consecutive_message_events(
    events: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """One bubble per agent utterance; avoid double-counting ``message`` + transcript pairs."""
    if not events:
        return []
    out: list[dict[str, Any]] = []
    buf: list[str] = []
    speech_source: str | None = None

    def _append_speech(text: str) -> None:
        if not text:
            return
        if buf and text == buf[-1] and len(text.strip()) > 8:
            return
        buf.append(text)

    def _flush() -> None:
        nonlocal speech_source
        if not buf:
            speech_source = None
            return
        merged = join_speech_chunks(buf)
        buf.clear()
        speech_source = None
        if merged:
            out.append({"type": "message", "content": merged})

    for e in events:
        t = e.get("type")
        if t == "custom":
            meta = e.get("metadata") or {}
            if (
                isinstance(meta, dict)
                and meta.get("type") == "transcript"
                and meta.get("role") == "agent"
            ):
                partial = meta.get("partial")
                text = str(meta.get("text") or "")
                if speech_source == "message":
                    buf.clear()
                speech_source = "transcript"
                if partial is True and text:
                    _append_speech(text)
                    continue
                if partial is False:
                    if text:
                        _append_speech(text)
                    _flush()
                    continue
        if t == "message" and e.get("content") is not None:
            if speech_source == "transcript":
                continue
            speech_source = "message"
            _append_speech(str(e["content"]))
            continue
        _flush()
        out.append(e)
    _flush()
    return out


def _err_check(events: list[dict[str, Any]]) -> None:
    for e in events:
        if e.get("type") == "error":
            raise HTTPException(status_code=502, detail=e.get("content", "Runner error"))


def _text_from_message_events(events: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for e in events:
        if e.get("type") == "message" and e.get("content") is not None:
            parts.append(str(e["content"]))
    return join_speech_chunks(parts)


def _tool_items(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build OpenAI-style `tool_calls` from Line `tool_call` WebSocket events (results stay in `events`)."""
    out: list[dict[str, Any]] = []
    for e in events:
        if e.get("type") != "tool_call":
            continue
        args = e.get("arguments", {})
        arg_str = args if isinstance(args, str) else json.dumps(args, default=str)
        out.append(
            {
                "id": e.get("id") or f"call_{len(out)}",
                "type": "function",
                "function": {
                    "name": e.get("name", ""),
                    "arguments": arg_str,
                },
            }
        )
    return out


def _last_user_text(messages: list[dict[str, Any]]) -> str:
    for m in reversed(messages):
        if m.get("role") == "user" and m.get("content") is not None:
            c = m["content"]
            return c if isinstance(c, str) else str(c)
    raise HTTPException(status_code=400, detail="No user message in `messages`")


# --- Pydantic ---


class CreateSessionBody(BaseModel):
    """Optional Cartesia /chats-style `call` object (call_id, from, to, agent_call_id, agent, metadata)."""

    call: dict[str, Any] = Field(default_factory=dict)


class ChatCompletionBody(BaseModel):
    model: str = "cartesia-line"
    session_id: str | None = None
    messages: list[dict[str, Any]] = Field(
        default_factory=list,
        description="OpenAI-style; only the last user turn is sent (state lives on the server).",
    )
    call: dict[str, Any] | None = None
    stream: bool = False
    new_session: bool = Field(
        default=True,
        description="If no session_id, create a new Line runner session.",
    )
    # When true, the assistant `content` joins text from the initial CallStarted run and this user turn.
    include_call_started_in_assistant_text: bool = False


class SessionOut(BaseModel):
    session_id: str
    events: list[dict[str, Any]]
    pre_call: dict[str, Any] | None = None


class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    session_id: str
    choices: list[dict[str, Any]]
    events: list[dict[str, Any]]  # same wire as Cartesia WebSocket to the client
    pre_call: dict[str, Any] | None = None


# --- Routes ---


@router.post("/sessions", response_model=SessionOut)
async def create_session(body: CreateSessionBody) -> dict[str, Any]:
    if len(_sessions) >= _max_sessions():
        raise HTTPException(status_code=503, detail="Max sessions; delete some or increase CARTESIA_CHAT_MAX_SESSIONS")

    sid = str(uuid.uuid4())
    sess = _Session(id=sid)
    cr = _call_from_payload(body.call)
    await _start_runner(sess, cr)
    _sessions[sid] = sess
    w = _agent_wait_seconds()
    events = await _drain_with_auto_ui_acks(sess, w)
    _err_check(events)
    _finalize_http_chat_turn_trace(sess.runner)
    return {
        "session_id": sid,
        "events": events,
        "pre_call": sess.pre_call_config,
    }


@router.post("/chat/completions", response_model=ChatCompletionResponse)
async def chat_completions(body: ChatCompletionBody) -> dict[str, Any]:
    if body.stream:
        raise HTTPException(status_code=400, detail="stream=true is not implemented; use stream=false")
    if not body.messages:
        raise HTTPException(status_code=400, detail="`messages` must include at least one user message")
    if len(_sessions) >= _max_sessions() and (not body.session_id or body.session_id not in _sessions):
        raise HTTPException(status_code=503, detail="Max sessions")

    user_text = _last_user_text(body.messages)
    agent_wait = _agent_wait_seconds()

    sid: str
    if body.session_id:
        if body.session_id not in _sessions:
            raise HTTPException(status_code=404, detail="Unknown session_id")
        sid = body.session_id
    else:
        if not body.new_session:
            raise HTTPException(status_code=400, detail="session_id required when new_session is false")
        sid = str(uuid.uuid4())
        sess = _Session(id=sid)
        cr = _call_from_payload(body.call or {})
        await _start_runner(sess, cr)
        _sessions[sid] = sess
    sess = _sessions[sid]
    if sess.closed:
        raise HTTPException(status_code=410, detail="Session is closed; create a new one")

    all_events: list[dict[str, Any]] = []
    initial_events: list[dict[str, Any]] = []

    async with sess.turn_lock:
        if not body.session_id:
            initial_events = await _drain_with_auto_ui_acks(sess, agent_wait)
            _err_check(initial_events)
        else:
            initial_events = []
        sess.inbox.put_nowait({"type": "user_state", "value": "speaking"})
        sess.inbox.put_nowait({"type": "message", "content": user_text})
        sess.inbox.put_nowait({"type": "user_state", "value": "idle"})

        turn_events = await _drain_with_auto_ui_acks(sess, agent_wait)
        _err_check(turn_events)
        if body.session_id:
            all_events = turn_events
        else:
            all_events = initial_events + turn_events

        _finalize_http_chat_turn_trace(sess.runner)

    assistant = _text_from_message_events(turn_events)
    if body.include_call_started_in_assistant_text:
        assistant = _text_from_message_events(initial_events) + assistant
    tool_calls = _tool_items(turn_events)
    msg: dict[str, Any] = {"role": "assistant", "content": assistant or None}
    if tool_calls:
        msg["tool_calls"] = tool_calls
    return {
        "id": f"chatcmpl-{uuid.uuid4()}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": body.model,
        "session_id": sid,
        "choices": [
            {
                "index": 0,
                "message": msg,
                "finish_reason": "stop",
            }
        ],
        "events": all_events,
        "pre_call": sess.pre_call_config,
    }


@router.delete("/sessions/{session_id}")
async def delete_session(session_id: str) -> dict[str, str]:
    s = _sessions.pop(session_id, None)
    if s and s.runner_task and not s.runner_task.done():
        s.runner_task.cancel()
        try:
            await s.runner_task
        except asyncio.CancelledError:
            pass
    return {"ok": "true", "session_id": session_id}
