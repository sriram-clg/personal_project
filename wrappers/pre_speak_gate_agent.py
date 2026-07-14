"""
PreSpeakGateAgent: gate UI acknowledgement around the inner agent's first speak.

``gate_mode="pre"`` (role play): emit TakeButton, wait for ack, then forward CallStarted.
``gate_mode="post"`` (behavioural / flag_wait): forward CallStarted first; after a clean
AgentTurnEnded (no UserTurnStarted in that turn), emit TakeButton and wait for ack.
"""

from __future__ import annotations

import dataclasses
import logging
from typing import Any, AsyncIterator

from line.events import (
    AgentHandedOff,
    AgentTurnEnded,
    AgentTurnStarted,
    CallEnded,
    CallStarted,
    UserDtmfSent,
    UserTextSent,
    UserTurnEnded,
    UserTurnStarted,
)
try:
    from line.events import UserCustomSent
except ImportError:
    UserCustomSent = None

from line.events import AgentSendCustom, AgentSendText

from src.speech_text import join_speech_chunks
from src.logging.observability_tracing import (
    conversation_history_from_agent,
    log_wait_flag_trace,
)

logger = logging.getLogger(__name__)

GATE_MODE_PRE = "pre"
GATE_MODE_POST = "post"

# Outbound UI signal (type-only metadata per product spec; spelling intentional).
DEFAULT_FRONTEND_WAIT_TYPE = "TakeButtonAcknowledgemt"
# Inbound: frontend sends this when user pressed the button (distinct from outbound type).
INBOUND_ACK_TYPE = "TakeButtonAcknowledgementAck"
POST_GATE_ACK_TEXT = "Please go ahead with your answer."

# Set on ``env`` while waiting for ``TakeButtonAcknowledgementAck``; root ``SilenceNudgeAgent`` skips nudges when true.
ENV_AWAITING_TAKE_BUTTON_ACK = "cartetia_awaiting_take_button_ack"


def _env_set(env: Any, key: str, value: bool) -> None:
    """Best-effort write to agent env (dict-like or plain object)."""
    if env is None:
        return
    try:
        if hasattr(env, "__setitem__"):
            env[key] = value
        else:
            setattr(env, key, value)
    except Exception:
        logger.debug("pre_speak: env set %r failed", key, exc_info=True)


def _env_get_bool(env: Any, key: str) -> bool:
    """Read a boolean from agent env; false if missing or unreadable."""
    if env is None:
        return False
    try:
        if hasattr(env, "get") and callable(getattr(env, "get", None)):
            return bool(env.get(key, False))
        if hasattr(env, "__getitem__"):
            return bool(env[key])
    except (KeyError, TypeError):
        pass
    try:
        return bool(getattr(env, key, False))
    except Exception:
        return False


def _user_turn_started_during_agent_turn(event: Any) -> bool:
    """True when ``UserTurnStarted`` appears after the last ``AgentTurnStarted`` before this ``AgentTurnEnded``."""
    if not isinstance(event, AgentTurnEnded):
        return False
    history = list(getattr(event, "history", None) or [])
    if not history:
        return False
    end_idx = len(history)
    if history and isinstance(history[-1], AgentTurnEnded):
        end_idx = len(history) - 1
    start_idx = -1
    for idx in range(end_idx - 1, -1, -1):
        if isinstance(history[idx], AgentTurnStarted):
            start_idx = idx
            break
    if start_idx < 0:
        return False
    for ev in history[start_idx + 1 : end_idx]:
        if isinstance(ev, UserTurnStarted):
            return True
    return False


def _clear_nested_llm_histories(agent: Any) -> None:
    """Best-effort reset of Line LlmAgent conversation buffers so a new segment starts clean."""
    visited: set[int] = set()

    def visit(a: Any) -> None:
        if a is None:
            return
        aid = id(a)
        if aid in visited:
            return
        visited.add(aid)
        history = getattr(a, "history", None)
        if history is not None:
            clear_fn = getattr(history, "clear", None)
            if callable(clear_fn):
                try:
                    clear_fn()
                except Exception:
                    logger.debug("flag_wait: history.clear() failed", exc_info=True)
            else:
                local = getattr(history, "_local_history", None)
                if isinstance(local, list):
                    try:
                        local.clear()
                    except Exception:
                        logger.debug("flag_wait: _local_history.clear failed", exc_info=True)
        for attr in ("_inner", "_next_agent", "_llm_agent"):
            visit(getattr(a, attr, None))

    visit(agent)


def _extract_nested_memories(agent: Any) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Best-effort read of global/module memory from nested wrappers."""
    visited: set[int] = set()
    found_global: dict[str, Any] | None = None
    found_module: dict[str, Any] | None = None

    def visit(a: Any) -> None:
        nonlocal found_global, found_module
        if a is None or (found_global is not None and found_module is not None):
            return
        aid = id(a)
        if aid in visited:
            return
        visited.add(aid)
        gm = getattr(a, "_global_memory", None)
        mm = getattr(a, "_module_memory", None)
        if found_global is None and isinstance(gm, dict):
            found_global = gm
        if found_module is None and isinstance(mm, dict):
            found_module = mm
        for attr in ("_inner", "_next_agent", "_llm_agent"):
            visit(getattr(a, attr, None))

    visit(agent)
    return found_global, found_module


def _call_started_clean_history() -> Any:
    """CallStarted with empty history when the event type supports it (back-to-back role-play isolation)."""
    try:
        return CallStarted(history=[])
    except TypeError:
        return CallStarted()


class PreSpeakGateAgent:
    """
    Wraps the next agent in the chain.

    Pre mode: CallStarted -> TakeButton -> ack -> inner CallStarted (first speak).
    Post mode: CallStarted -> inner speaks -> clean AgentTurnEnded -> TakeButton -> ack -> released.
    """

    run_filter = [
        CallStarted,
        AgentTurnEnded,
        AgentTurnStarted,
        UserTurnEnded,
        UserTextSent,
        UserDtmfSent,
        AgentHandedOff,
        CallEnded,
    ] + ([UserCustomSent] if UserCustomSent is not None else [])

    cancel_filter: list[type] = []

    def __init__(
        self,
        inner: Any,
        frontend_signal_type: str = DEFAULT_FRONTEND_WAIT_TYPE,
        agent_name: str | None = None,
        gate_mode: str = GATE_MODE_POST,
    ) -> None:
        self._inner = inner
        self._frontend_signal_type = frontend_signal_type or DEFAULT_FRONTEND_WAIT_TYPE
        self._agent_name = (agent_name or "").strip() or "pre_speak_gate"
        self._gate_mode = gate_mode if gate_mode in (GATE_MODE_PRE, GATE_MODE_POST) else GATE_MODE_POST
        # pre: idle | waiting | released
        # post: idle | delivering | waiting_ack | released
        self._phase = "idle"

    @property
    def _system_prompt(self) -> str | None:
        return getattr(self._inner, "_system_prompt", None)

    def _is_inbound_ack(self, event: Any) -> bool:
        if UserCustomSent is None or not isinstance(event, UserCustomSent):
            return False
        meta = event.metadata or {}
        if not isinstance(meta, dict):
            return False
        return meta.get("type") == INBOUND_ACK_TYPE

    async def _release_and_start_inner(self, env: Any) -> AsyncIterator[Any]:
        """Pre mode: after ack, clear history and run inner CallStarted (first speak)."""
        self._phase = "released"
        _env_set(env, ENV_AWAITING_TAKE_BUTTON_ACK, False)
        _clear_nested_llm_histories(self._inner)
        start_evt = _call_started_clean_history()
        if dataclasses.is_dataclass(start_evt) and not isinstance(start_evt, type):
            try:
                start_evt = dataclasses.replace(start_evt, history=[])
            except (TypeError, ValueError):
                pass

        chunks: list[str] = []
        async for out in self._inner.process(env, start_evt):
            if isinstance(out, AgentSendText):
                chunk = getattr(out, "text", "") or str(out)
                chunks.append(chunk)
            yield out

        spoken = join_speech_chunks(chunks)
        if spoken:
            agent_name = (
                getattr(self._inner, "_agent_name", None)
                or self._agent_name
                or ""
            )
            try:
                global_memory, module_memory = _extract_nested_memories(self._inner)
                log_wait_flag_trace(
                    env,
                    spoken,
                    agent_name=agent_name,
                    global_memory=global_memory,
                    module_memory=module_memory,
                    conversation_history=conversation_history_from_agent(
                        start_evt, self._inner
                    ),
                )
            except Exception:
                pass

    def _emit_take_button(self) -> AgentSendCustom:
        return AgentSendCustom(metadata={"type": self._frontend_signal_type})

    async def _forward_inner(self, env: Any, event: Any) -> AsyncIterator[Any]:
        async for out in self._inner.process(env, event):
            yield out

    async def _maybe_gate_after_delivery(self, env: Any, event: Any) -> AsyncIterator[Any]:
        if self._phase != "delivering":
            return
        if not isinstance(event, AgentTurnEnded):
            return
        if _user_turn_started_during_agent_turn(event):
            return
        self._phase = "waiting_ack"
        _env_set(env, ENV_AWAITING_TAKE_BUTTON_ACK, True)
        yield self._emit_take_button()

    async def _process_post(self, env: Any, event: Any) -> AsyncIterator[Any]:
        if self._phase == "released":
            async for out in self._forward_inner(env, event):
                yield out
            return

        if self._phase == "waiting_ack":
            if isinstance(event, CallEnded):
                self._phase = "released"
                _env_set(env, ENV_AWAITING_TAKE_BUTTON_ACK, False)
                async for out in self._forward_inner(env, event):
                    yield out
                return

            if UserCustomSent is not None and isinstance(event, UserCustomSent):
                if self._is_inbound_ack(event):
                    self._phase = "released"
                    _env_set(env, ENV_AWAITING_TAKE_BUTTON_ACK, False)
                    yield AgentSendText(text=POST_GATE_ACK_TEXT)
                return

            if isinstance(
                event,
                (UserTurnEnded, UserTurnStarted, UserTextSent, UserDtmfSent),
            ):
                return

            return

        if self._phase == "delivering":
            if isinstance(event, CallEnded):
                self._phase = "released"
                _env_set(env, ENV_AWAITING_TAKE_BUTTON_ACK, False)
                async for out in self._forward_inner(env, event):
                    yield out
                return

            async for out in self._forward_inner(env, event):
                yield out

            async for out in self._maybe_gate_after_delivery(env, event):
                yield out
            return

        # idle -> delivering on CallStarted
        if isinstance(event, CallStarted):
            self._phase = "delivering"
            _env_set(env, ENV_AWAITING_TAKE_BUTTON_ACK, False)
            async for out in self._forward_inner(env, event):
                yield out
            return

        if isinstance(event, CallEnded):
            self._phase = "released"
            async for out in self._forward_inner(env, event):
                yield out
            return

        return

    async def _process_pre(self, env: Any, event: Any) -> AsyncIterator[Any]:
        if self._phase == "released":
            async for out in self._forward_inner(env, event):
                yield out
            return

        if self._phase == "waiting":
            if isinstance(event, CallEnded):
                self._phase = "released"
                _env_set(env, ENV_AWAITING_TAKE_BUTTON_ACK, False)
                async for out in self._forward_inner(env, event):
                    yield out
                return

            if UserCustomSent is not None and isinstance(event, UserCustomSent):
                if self._is_inbound_ack(event):
                    async for out in self._release_and_start_inner(env):
                        yield out
                return

            return

        if isinstance(event, CallStarted):
            self._phase = "waiting"
            _env_set(env, ENV_AWAITING_TAKE_BUTTON_ACK, True)
            yield self._emit_take_button()
            return

        if isinstance(event, CallEnded):
            self._phase = "released"
            _env_set(env, ENV_AWAITING_TAKE_BUTTON_ACK, False)
            async for out in self._forward_inner(env, event):
                yield out
            return

        if isinstance(
            event,
            (UserTurnEnded, UserTurnStarted, UserTextSent, UserDtmfSent),
        ):
            return

        return

    async def process(self, env: Any, event: Any) -> AsyncIterator[Any]:
        if self._gate_mode == GATE_MODE_POST:
            async for out in self._process_post(env, event):
                yield out
        else:
            async for out in self._process_pre(env, event):
                yield out
