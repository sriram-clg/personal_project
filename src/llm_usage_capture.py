"""
Capture LiteLLM usage from Line LlmAgent streaming so agent_turn shows token usage, cost, and stream duration.

LlmAgent uses LiteLLM under the hood (line.llm_agent.provider). With stream_options={"include_usage": True},
LiteLLM sends usage in the last stream chunk. We patch the Line provider's stream to store that chunk
and wrap the agent's chat() so we can read it after the turn.

Optional JSON debug log (Chat Simulator / manual compare with Langfuse): set ``LLM_AGENT_USAGE_JSON=1``
→ ``logs/llm_agent_litellm_usage.json`` (see ``src.logging.llm_agent_usage_json``).
"""

from __future__ import annotations

import asyncio
import json
import os
import time
import uuid
from typing import Any, AsyncIterator, Dict

_USAGE_DEBUG = os.environ.get("USAGE_DEBUG", "").strip().lower() in ("1", "true", "yes")
_USAGE_DEBUG_LOG = os.environ.get("USAGE_DEBUG_LOG", "/tmp/cartetia_usage_debug.jsonl")


def _usage_debug_log(step: str, **data: Any) -> None:
    if not _USAGE_DEBUG:
        return
    try:
        row = {"ts": time.time(), "step": step, **data}
        line = json.dumps(row, default=str)
        with open(_USAGE_DEBUG_LOG, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        pass

# Lazy patch so we only touch line when this module is used
_patched_legacy = False
_patched_http = False

_LANGFUSE_LLM_AGENT_ATTRS = (
    "_langfuse_env",
    "_langfuse_agent_name",
    "_langfuse_prompt_preview",
    "_langfuse_prompt_label",
    "_langfuse_tool_usage_label",
    "_langfuse_acknowledgement_instructions_label",
    "_langfuse_connector_instructions_label",
    "_langfuse_role_play_prompt_labels",
)


def resolve_langfuse_llm_agent(agent: Any) -> Any | None:
    """Walk ``_inner`` / ``_llm_agent`` to the Line ``LlmAgent`` that owns ``_llm.chat``.

    ``inject_usage_capture`` patches that agent's chat stream. Langfuse attrs must live on
    the same object so ``_UsageCaptureStreamWrapper`` can start ``agent_turn`` and read
    usage onto ``env`` after each stream.
    """
    visited: set[int] = set()
    cur: Any = agent
    while cur is not None and id(cur) not in visited:
        visited.add(id(cur))
        llm = getattr(cur, "_llm", None)
        if llm is not None and getattr(llm, "chat", None) is not None:
            return cur
        cur = (
            getattr(cur, "_inner", None)
            or getattr(cur, "_llm_agent", None)
            or getattr(cur, "_wrapped", None)
        )
    return None


def bind_langfuse_to_llm_agent(
    agent: Any,
    env: Any,
    *,
    agent_name: str = "",
    prompt_preview: str = "",
    prompt_label: str | None = None,
    tool_usage_label: str | None = None,
    acknowledgement_instructions_label: str | None = None,
    connector_instructions_label: str | None = None,
    role_play_prompt_labels: dict[str, str] | None = None,
) -> None:
    """Attach Langfuse tracing attrs on the patched Line ``LlmAgent``, not on outer wrappers."""
    target = resolve_langfuse_llm_agent(agent) or agent
    try:
        target._langfuse_env = env
        target._langfuse_agent_name = agent_name or ""
        target._langfuse_prompt_preview = prompt_preview or ""
        target._langfuse_prompt_label = prompt_label
        target._langfuse_tool_usage_label = tool_usage_label
        target._langfuse_acknowledgement_instructions_label = acknowledgement_instructions_label
        target._langfuse_connector_instructions_label = connector_instructions_label
        target._langfuse_role_play_prompt_labels = role_play_prompt_labels
    except Exception:
        pass


def clear_langfuse_llm_agent_attrs(agent: Any) -> None:
    """Remove Langfuse attrs from every agent in the wrapper chain."""
    visited: set[int] = set()
    cur: Any = agent
    while cur is not None and id(cur) not in visited:
        visited.add(id(cur))
        for key in _LANGFUSE_LLM_AGENT_ATTRS:
            try:
                delattr(cur, key)
            except AttributeError:
                pass
        for key in ("_current_stream",):
            try:
                delattr(cur, key)
            except AttributeError:
                pass
        cur = (
            getattr(cur, "_inner", None)
            or getattr(cur, "_llm_agent", None)
            or getattr(cur, "_wrapped", None)
        )


def usage_dict_from_litellm_chunk(chunk: Any) -> dict[str, Any] | None:
    """Extract token/cost/model from a LiteLLM stream chunk's ``usage`` field only (no inferred cost)."""
    if chunk is None:
        return None
    usage = getattr(chunk, "usage", None)
    if usage is None and isinstance(chunk, dict):
        usage = chunk.get("usage")
    if usage is None and getattr(chunk, "choices", None):
        choices = chunk.choices
        if choices and len(choices) > 0:
            usage = getattr(choices[0], "usage", None)
    if usage is None:
        return None
    out: dict[str, Any] = {}
    if hasattr(usage, "prompt_tokens"):
        out["input_tokens"] = usage.prompt_tokens
    elif isinstance(usage, dict):
        out["input_tokens"] = usage.get("prompt_tokens") or usage.get("input_tokens")
    if hasattr(usage, "completion_tokens"):
        out["output_tokens"] = usage.completion_tokens
    elif isinstance(usage, dict):
        out["output_tokens"] = usage.get("completion_tokens") or usage.get("output_tokens")
    if hasattr(usage, "cost") and isinstance(getattr(usage, "cost"), (int, float)):
        out["cost"] = float(usage.cost)
    elif isinstance(usage, dict) and usage.get("cost") is not None:
        try:
            out["cost"] = float(usage["cost"])
        except (TypeError, ValueError):
            pass
    if hasattr(chunk, "model") and isinstance(getattr(chunk, "model"), str):
        out["model"] = chunk.model
    elif isinstance(chunk, dict) and chunk.get("model"):
        out["model"] = str(chunk["model"])
    return out if out else None


def _merge_llm_usage_dicts(base: dict[str, Any] | None, extra: dict[str, Any]) -> dict[str, Any]:
    """Sum token/cost fields across multiple ``_llm.chat()`` calls in one ``call_turn``."""
    merged = dict(base or {})
    for key in ("input_tokens", "output_tokens"):
        a = merged.get(key)
        b = extra.get(key)
        if b is not None:
            try:
                merged[key] = int(a or 0) + int(b)
            except (TypeError, ValueError):
                merged[key] = int(b)
    if extra.get("cost") is not None:
        try:
            merged["cost"] = float(merged.get("cost") or 0) + float(extra["cost"])
        except (TypeError, ValueError):
            pass
    if extra.get("model"):
        merged["model"] = extra["model"]
    return merged


def accumulate_agent_llm_usage_from_chunk(env: Any, chunk: Any) -> None:
    """Merge usage from one chat stream into env (loopback tools may call ``chat()`` twice per turn)."""
    if env is None or chunk is None:
        return
    partial = usage_dict_from_litellm_chunk(chunk)
    if not partial:
        return
    try:
        from src.logging.langfuse_tracing import _ENV_KEY_AGENT_ACCUMULATED_USAGE

        existing = (
            env.get(_ENV_KEY_AGENT_ACCUMULATED_USAGE)
            if hasattr(env, "get")
            else getattr(env, _ENV_KEY_AGENT_ACCUMULATED_USAGE, None)
        )
        merged = _merge_llm_usage_dicts(
            existing if isinstance(existing, dict) else None, partial
        )
        if hasattr(env, "__setitem__"):
            env[_ENV_KEY_AGENT_ACCUMULATED_USAGE] = merged
        else:
            setattr(env, _ENV_KEY_AGENT_ACCUMULATED_USAGE, merged)
    except Exception:
        pass


def get_accumulated_agent_llm_usage(env: Any) -> dict[str, Any] | None:
    """Return merged usage accumulated across chat streams for the current turn."""
    if env is None:
        return None
    try:
        from src.logging.langfuse_tracing import _ENV_KEY_AGENT_ACCUMULATED_USAGE

        raw = (
            env.get(_ENV_KEY_AGENT_ACCUMULATED_USAGE)
            if hasattr(env, "get")
            else getattr(env, _ENV_KEY_AGENT_ACCUMULATED_USAGE, None)
        )
        return dict(raw) if isinstance(raw, dict) and raw else None
    except Exception:
        return None


def _patch_line_chat_stream() -> None:
    """Patch Line chat streams so we can read the last LiteLLM chunk (usage/cost).

    cartesia-line 0.2.x routes most models through ``http_provider._ChatStream``, not the
    legacy ``provider._ChatStream``; both must be patched or turn-scoped accumulated usage stays empty.
    """
    _patch_legacy_provider_chat_stream()
    _patch_http_provider_chat_stream()


def _patch_legacy_provider_chat_stream() -> None:
    global _patched_legacy
    if _patched_legacy:
        return
    try:
        from line.llm_agent.provider import _ChatStream
        from line.llm_agent.provider import StreamChunk, ToolCall

        _original_init = _ChatStream.__init__
        _original_aiter = _ChatStream.__aiter__

        def _patched_init(self: Any, llm_kwargs: Dict[str, Any]) -> None:
            _original_init(self, llm_kwargs)
            self._last_chunk = None  # last raw LiteLLM chunk (has .usage when include_usage=True)
            self._llm_kwargs_for_log = dict(llm_kwargs) if isinstance(llm_kwargs, dict) else {}

        async def _patched_aiter(self: Any) -> AsyncIterator[Any]:
            from src.logging.litellm_call_log import (
                is_litellm_call_logging_enabled,
                log_litellm_stream_cancelled,
                log_litellm_stream_finish,
                log_litellm_stream_incomplete,
                log_litellm_stream_start,
                log_litellm_stream_error,
                summarize_litellm_kwargs,
            )

            if self._response is None:
                raise RuntimeError("Stream not started. Use 'async with' context manager.")
            llm_kw = getattr(self, "_llm_kwargs_for_log", None) or {}
            summary = summarize_litellm_kwargs(llm_kw) if isinstance(llm_kw, dict) else {}
            call_id = uuid.uuid4().hex[:10]
            if is_litellm_call_logging_enabled():
                log_litellm_stream_start(call_id=call_id, source="agent_stream", summary=summary)

            tool_calls: Dict[int, Any] = {}
            t0 = time.perf_counter()
            chunk_count = 0
            last_finish_reason: str | None = None

            try:
                async for chunk in self._response:
                    chunk_count += 1
                    self._last_chunk = chunk  # capture for usage extraction
                    text = None
                    if chunk.choices and chunk.choices[0].delta:
                        delta = chunk.choices[0].delta
                        text = getattr(delta, "content", None)
                        tc_delta = getattr(delta, "tool_calls", None)
                        if tc_delta:
                            for tc in tc_delta:
                                idx = tc.index
                                if idx not in tool_calls:
                                    tool_calls[idx] = ToolCall(
                                        id=tc.id or "",
                                        name=tc.function.name if tc.function else "",
                                    )
                                else:
                                    if tc.id:
                                        tool_calls[idx].id = tc.id
                                    if tc.function and tc.function.name:
                                        tool_calls[idx].name = tc.function.name
                                if tc.function and tc.function.arguments:
                                    existing = tool_calls[idx].arguments
                                    new_args = tc.function.arguments
                                    if not existing:
                                        tool_calls[idx].arguments = new_args
                                    elif not existing.endswith("}"):
                                        tool_calls[idx].arguments += new_args
                                    provider_fields = getattr(tc, "provider_specific_fields", None)
                                    if provider_fields:
                                        thought_sig = provider_fields.get("thought_signature")
                                        if thought_sig:
                                            tool_calls[idx].thought_signature = thought_sig
                    finish_reason = None
                    if chunk.choices and chunk.choices[0].finish_reason:
                        finish_reason = chunk.choices[0].finish_reason
                        last_finish_reason = finish_reason
                        if finish_reason in ("tool_calls", "stop"):
                            for tc in tool_calls.values():
                                tc.is_complete = True
                    yield StreamChunk(
                        text=text,
                        tool_calls=list(tool_calls.values()) if tool_calls else [],
                        is_final=finish_reason is not None,
                    )
            except asyncio.CancelledError:
                if is_litellm_call_logging_enabled():
                    log_litellm_stream_cancelled(
                        call_id=call_id, source="agent_stream", summary=summary, chunk_count=chunk_count
                    )
                raise
            except BaseException as exc:
                if is_litellm_call_logging_enabled():
                    log_litellm_stream_error(
                        call_id=call_id, source="agent_stream", summary=summary, chunk_count=chunk_count, exc=exc
                    )
                raise
            else:
                if is_litellm_call_logging_enabled():
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    if last_finish_reason is not None:
                        log_litellm_stream_finish(
                            call_id=call_id,
                            source="agent_stream",
                            summary=summary,
                            finish_reason=last_finish_reason,
                            chunk_count=chunk_count,
                            duration_ms=dt_ms,
                        )
                    elif chunk_count > 0:
                        log_litellm_stream_incomplete(
                            call_id=call_id,
                            source="agent_stream",
                            summary=summary,
                            chunk_count=chunk_count,
                            duration_ms=dt_ms,
                        )

        _ChatStream.__init__ = _patched_init
        _ChatStream.__aiter__ = _patched_aiter
        _patched_legacy = True
    except Exception:
        pass


def _patch_http_provider_chat_stream() -> None:
    """Patch ``http_provider._ChatStream`` (default path for cartesia-line 0.2.x)."""
    global _patched_http
    if _patched_http:
        return
    try:
        import inspect
        from typing import cast

        from line.llm_agent import http_provider as _http_provider
        from line.llm_agent.http_provider import (
            _ArgState,
            _ChatStream,
            _ClosableAsyncIterable,
            _feed_tool_args,
        )
        from line.llm_agent.provider import StreamChunk, ToolCall

        _original_init = _ChatStream.__init__

        def _patched_init(self: Any, llm_kwargs: Dict[str, Any]) -> None:
            _original_init(self, llm_kwargs)
            self._last_chunk = None
            self._llm_kwargs_for_log = dict(llm_kwargs) if isinstance(llm_kwargs, dict) else {}

        async def _patched_aiter(self: Any) -> AsyncIterator[Any]:
            response = cast(
                _ClosableAsyncIterable, await _http_provider.acompletion(**self._kwargs)
            )
            try:
                tool_calls: Dict[int, ToolCall] = {}
                arg_states: Dict[int, _ArgState] = {}

                async for chunk in response:
                    self._last_chunk = chunk
                    text = None
                    if chunk.choices and chunk.choices[0].delta:
                        delta = chunk.choices[0].delta
                        text = getattr(delta, "content", None)

                        tc_delta = getattr(delta, "tool_calls", None)
                        if tc_delta:
                            for tc in tc_delta:
                                idx = tc.index
                                if idx not in tool_calls:
                                    tool_calls[idx] = ToolCall(
                                        id=tc.id or "",
                                        name=tc.function.name if tc.function else "",
                                    )
                                else:
                                    if tc.id:
                                        tool_calls[idx].id = tc.id
                                    if tc.function and tc.function.name:
                                        tool_calls[idx].name = tc.function.name

                                if tc.function and tc.function.arguments:
                                    arg_states[idx] = _feed_tool_args(
                                        arg_states.get(idx), tc.function.arguments
                                    )
                                    tool_calls[idx].arguments = arg_states[idx].args

                                provider_fields = getattr(tc, "provider_specific_fields", None)
                                if provider_fields:
                                    thought_sig = provider_fields.get("thought_signature")
                                    if thought_sig:
                                        tool_calls[idx].thought_signature = thought_sig

                    finish_reason = None
                    if chunk.choices and chunk.choices[0].finish_reason:
                        finish_reason = chunk.choices[0].finish_reason
                        if finish_reason in ("tool_calls", "stop"):
                            for tc in tool_calls.values():
                                tc.is_complete = True

                    yield StreamChunk(
                        text=text,
                        tool_calls=list(tool_calls.values()) if tool_calls else [],
                        is_final=finish_reason is not None,
                    )
            finally:
                aclose = getattr(response, "aclose", None)
                if callable(aclose):
                    result = aclose()
                    if inspect.isawaitable(result):
                        await result

        _ChatStream.__init__ = _patched_init
        _ChatStream.__aiter__ = _patched_aiter
        _patched_http = True
    except Exception:
        pass


def set_agent_llm_stream_duration_ms(env: Any, ms: float) -> None:
    """Accumulate wall-clock duration (ms) of Line LLM chat streams for this turn.

    Loopback tools (e.g. ``ask_followup``) trigger additional ``_llm.chat()`` calls
    within a single ``call_turn``; each invocation opens a fresh ``_UsageCaptureStream
    Wrapper`` whose ``__aexit__`` calls this helper. Accumulating instead of
    overwriting keeps the Langfuse ``agent_turn`` ``duration_ms`` metadata consistent
    with the span's actual end-time (which covers the union of all chat calls because
    ``start_agent_turn_span`` is idempotent and only opens the span on the first call).
    Cleared between turns by ``end_turn_trace`` / ``_clear_current_turn_trace_state``.
    """
    if env is None:
        return
    try:
        val = float(ms)
        existing = get_agent_llm_stream_duration_ms(env) or 0.0
        new_val = existing + val
        if hasattr(env, "__setitem__"):
            env["agent_llm_stream_duration_ms"] = new_val
        else:
            setattr(env, "agent_llm_stream_duration_ms", new_val)
    except Exception:
        pass


def _stream_has_context_manager(stream: Any) -> bool:
    """True when ``stream`` supports ``async with`` (e.g. ``http_provider._ChatStream``).

    Line's ``LlmProvider.chat`` returns a bare async generator from ``_empty_stream()``
    when the conversation is skipped; that object has no ``__aenter__``.
    """
    return callable(getattr(stream, "__aenter__", None)) and callable(
        getattr(stream, "__aexit__", None)
    )


def _last_chunk_from_stream(stream: Any) -> Any:
    """Read the last raw LiteLLM chunk stored by a patched Line chat stream."""
    if stream is None:
        return None
    last = getattr(stream, "_last_chunk", None)
    if last is not None:
        return last
    # ``_UsageCaptureStreamWrapper`` may wrap another wrapper around the real stream.
    inner = getattr(stream, "_inner", None)
    if inner is not None and inner is not stream:
        return _last_chunk_from_stream(inner)
    return None


def get_agent_llm_stream_duration_ms(env: Any) -> float | None:
    """Read agent_llm_stream_duration_ms from env."""
    if env is None:
        return None
    v = env.get("agent_llm_stream_duration_ms") if hasattr(env, "get") else getattr(env, "agent_llm_stream_duration_ms", None)
    if v is None:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


class _UsageCaptureStreamWrapper:
    """Wraps Line ``_ChatStream`` so we can read the last LiteLLM chunk after the turn.

    Line's ``LlmAgent`` iterates with bare ``async for chunk in stream`` (no ``async with``),
    so capture logic must run from ``__aiter__`` as well as ``__aexit__``. On stream completion we
    merge usage from ``_inner._last_chunk`` onto env, and record
    stream duration. ``start_agent_turn_span`` runs at stream start when ``_langfuse_env`` is set;
    ``finish_agent_turn_trace`` ends the span with tokens/cost.
    """

    def __init__(self, inner: Any, agent: Any) -> None:
        self._inner = inner
        self._agent = agent
        self._agent_turn_start_time: float | None = None
        self._in_context = False
        self._capture_done = False

    async def _on_stream_enter(self) -> None:
        if self._in_context:
            return
        self._in_context = True
        self._capture_done = False
        if _stream_has_context_manager(self._inner):
            await self._inner.__aenter__()
        self._agent._current_stream = self
        env = getattr(self._agent, "_langfuse_env", None)
        if env is not None:
            try:
                from src.logging.observability_tracing import (
                    mark_agent_chat_invoked_this_turn,
                    start_agent_turn_span,
                )

                mark_agent_chat_invoked_this_turn(env)
                start_agent_turn_span(
                    env,
                    agent_name=getattr(self._agent, "_langfuse_agent_name", "") or "",
                    prompt=getattr(self._agent, "_langfuse_prompt_preview", "") or "",
                    prompt_label=getattr(self._agent, "_langfuse_prompt_label", None) or None,
                    tool_usage_label=getattr(self._agent, "_langfuse_tool_usage_label", None) or None,
                    acknowledgement_instructions_label=getattr(
                        self._agent, "_langfuse_acknowledgement_instructions_label", None
                    )
                    or None,
                    connector_instructions_label=getattr(
                        self._agent, "_langfuse_connector_instructions_label", None
                    )
                    or None,
                )
            except Exception:
                pass
            self._agent_turn_start_time = time.perf_counter()

    async def _on_stream_exit(self, *args: Any) -> Any:
        has_cm = _stream_has_context_manager(self._inner)
        if self._capture_done:
            if has_cm:
                return await self._inner.__aexit__(*args)
            return None
        self._capture_done = True
        try:
            env = getattr(self._agent, "_langfuse_env", None)
            last_chunk = _last_chunk_from_stream(self._inner)
            if last_chunk is not None:
                accumulate_agent_llm_usage_from_chunk(env, last_chunk)
                _usage_debug_log(
                    "stream_aexit",
                    has_usage=bool(usage_dict_from_litellm_chunk(last_chunk)),
                    usage=usage_dict_from_litellm_chunk(last_chunk),
                    has_langfuse_env=env is not None,
                )
            else:
                _usage_debug_log("stream_aexit", last_chunk=None, has_langfuse_env=env is not None)
            elapsed_ms: float | None = None
            if self._agent_turn_start_time is not None and env is not None:
                elapsed_ms = (time.perf_counter() - self._agent_turn_start_time) * 1000
                set_agent_llm_stream_duration_ms(env, elapsed_ms)
            try:
                from src.logging.llm_agent_usage_json import append_llm_agent_usage_record

                append_llm_agent_usage_record(
                    agent=self._agent,
                    env=env,
                    stream=self._inner,
                    last_chunk=last_chunk,
                    usage=usage_dict_from_litellm_chunk(last_chunk) if last_chunk is not None else None,
                    stream_duration_ms=elapsed_ms,
                )
            except Exception:
                pass
            if has_cm:
                return await self._inner.__aexit__(*args)
            return None
        finally:
            self._agent._current_stream = None
            self._agent_turn_start_time = None
            self._in_context = False

    async def __aenter__(self) -> _UsageCaptureStreamWrapper:
        await self._on_stream_enter()
        return self

    async def __aexit__(self, *args: Any) -> Any:
        return await self._on_stream_exit(*args)

    async def _iter_with_capture(self) -> AsyncIterator[Any]:
        """Support Line's bare ``async for`` (no ``async with``) on the chat stream."""
        managed = False
        if not self._in_context:
            await self._on_stream_enter()
            managed = True
        try:
            async for chunk in self._inner:
                yield chunk
        finally:
            if managed:
                await self._on_stream_exit(None, None, None)

    def __aiter__(self) -> AsyncIterator[Any]:
        return self._iter_with_capture()


def inject_usage_capture(agent: Any) -> None:
    """Patch an LlmAgent so that after each turn we can read the last LiteLLM chunk and get usage.
    Call this after creating the agent. Requires stream_options={"include_usage": True} in the
    agent's config.extra (we add that in the factory).
    """
    _patch_line_chat_stream()
    if not getattr(agent, "_llm", None):
        return
    original_chat = agent._llm.chat
    if getattr(original_chat, "_usage_capture_wrapped", False):
        return
    def _wrapped_chat(*args: Any, **kwargs: Any) -> Any:
        stream = original_chat(*args, **kwargs)
        return _UsageCaptureStreamWrapper(stream, agent)
    _wrapped_chat._usage_capture_wrapped = True  # type: ignore[attr-defined]
    agent._llm.chat = _wrapped_chat  # type: ignore[method-assign]
