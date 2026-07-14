"""
Central LiteLLM call logging (Cartesia-style timestamps, stderr).

**On by default** so calls show next to Line / Uvicorn logs without extra env.
Disable with: LITELLM_CALL_LOG=0 | false | no | off

Monkeypatches litellm.acompletion / litellm.completion after app import.
Stream lifecycle (cancel / incomplete) is logged from llm_usage_capture._patched_aiter.
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys
import time
import uuid
from typing import Any

_LOG = logging.getLogger("cartesia.litellm")
_LOG.propagate = False
_handler_installed = False
_litellm_wrappers_installed = False

_SILENCE_LOG = logging.getLogger("cartesia.silence")
_silence_stderr_handler_installed = False

_ORIG_ACOMPLETION: Any = None
_ORIG_COMPLETION: Any = None


def is_litellm_call_logging_enabled() -> bool:
    """Default enabled; set LITELLM_CALL_LOG=0/false/no/off to turn off."""
    raw = os.getenv("LITELLM_CALL_LOG", "").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return False
    return True


def _ensure_stderr_handler() -> None:
    global _handler_installed
    if _handler_installed:
        return
    fmt = logging.Formatter(
        "%(asctime)s.%(msecs)03d | %(levelname)-8s | %(name)s:%(funcName)s:%(lineno)d - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    h = logging.StreamHandler(sys.stderr)
    h.setFormatter(fmt)
    _LOG.addHandler(h)
    _LOG.setLevel(logging.DEBUG)
    _handler_installed = True


def ensure_cartesia_silence_stderr_logging() -> None:
    """Mirror ``cartesia.litellm`` stderr formatting for ``cartesia.silence`` (nudge + guarded path).

    Set ``SILENCE_LOG_LEVEL=DEBUG`` to include DEBUG lines (e.g. per-tool in silence replay).
    """
    global _silence_stderr_handler_installed
    if _silence_stderr_handler_installed:
        return
    fmt = logging.Formatter(
        "%(asctime)s.%(msecs)03d | %(levelname)-8s | %(name)s:%(funcName)s:%(lineno)d - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    h = logging.StreamHandler(sys.stderr)
    h.setFormatter(fmt)
    _SILENCE_LOG.addHandler(h)
    if os.getenv("SILENCE_LOG_LEVEL", "").strip().upper() == "DEBUG":
        _SILENCE_LOG.setLevel(logging.DEBUG)
    else:
        _SILENCE_LOG.setLevel(logging.INFO)
    _SILENCE_LOG.propagate = False
    _silence_stderr_handler_installed = True


def summarize_litellm_kwargs(kwargs: dict[str, Any]) -> dict[str, Any]:
    """Safe summary for logs (no message bodies, no secrets)."""
    out: dict[str, Any] = {}
    for key in ("model", "stream", "temperature", "max_tokens", "n", "top_p", "response_format"):
        if key in kwargs and kwargs[key] is not None:
            out[key] = kwargs[key]
    msgs = kwargs.get("messages")
    if isinstance(msgs, list):
        out["message_count"] = len(msgs)
        roles: list[str] = []
        for m in msgs:
            if isinstance(m, dict) and m.get("role"):
                roles.append(str(m["role"]))
        if roles:
            out["message_roles"] = roles
    tools = kwargs.get("tools")
    if tools is not None:
        out["tools_present"] = bool(tools)
        if isinstance(tools, list):
            out["tools_count"] = len(tools)
    return out


def _usage_bits(response: Any) -> dict[str, Any]:
    bits: dict[str, Any] = {}
    usage = getattr(response, "usage", None)
    if usage is None:
        return bits
    for name in ("prompt_tokens", "completion_tokens", "total_tokens"):
        v = getattr(usage, name, None)
        if v is None and isinstance(usage, dict):
            v = usage.get(name)
        if v is not None:
            bits[name] = v
    return bits


def log_litellm_stream_start(*, call_id: str, source: str, summary: dict[str, Any]) -> None:
    if not is_litellm_call_logging_enabled():
        return
    _ensure_stderr_handler()
    _LOG.info('-> LLM stream start source=%s call_id=%s %s', source, call_id, summary)


def log_litellm_stream_finish(
    *,
    call_id: str,
    source: str,
    summary: dict[str, Any],
    finish_reason: str | None,
    chunk_count: int,
    duration_ms: float,
) -> None:
    if not is_litellm_call_logging_enabled():
        return
    _ensure_stderr_handler()
    _LOG.info(
        '<- LLM stream done source=%s call_id=%s finish_reason=%r chunks=%s duration_ms=%.1f %s',
        source,
        call_id,
        finish_reason,
        chunk_count,
        duration_ms,
        summary,
    )


def log_litellm_stream_cancelled(*, call_id: str, source: str, summary: dict[str, Any], chunk_count: int) -> None:
    if not is_litellm_call_logging_enabled():
        return
    _ensure_stderr_handler()
    _LOG.warning(
        '!! LLM stream cancelled source=%s call_id=%s chunks=%s %s',
        source,
        call_id,
        chunk_count,
        summary,
    )


def log_litellm_stream_error(
    *, call_id: str, source: str, summary: dict[str, Any], chunk_count: int, exc: BaseException
) -> None:
    if not is_litellm_call_logging_enabled():
        return
    _ensure_stderr_handler()
    _LOG.error(
        '!! LLM stream error source=%s call_id=%s chunks=%s exc=%s: %s',
        source,
        call_id,
        chunk_count,
        type(exc).__name__,
        exc,
        exc_info=True,
    )


def log_litellm_stream_incomplete(
    *,
    call_id: str,
    source: str,
    summary: dict[str, Any],
    chunk_count: int,
    duration_ms: float,
) -> None:
    if not is_litellm_call_logging_enabled():
        return
    _ensure_stderr_handler()
    _LOG.warning(
        '!! LLM stream incomplete (no terminal finish_reason) source=%s call_id=%s chunks=%s duration_ms=%.1f %s',
        source,
        call_id,
        chunk_count,
        duration_ms,
        summary,
    )


def install_litellm_call_logging() -> None:
    """Patch litellm.acompletion / completion once; no-op if disabled."""
    global _litellm_wrappers_installed, _ORIG_ACOMPLETION, _ORIG_COMPLETION
    if _litellm_wrappers_installed:
        return
    if not is_litellm_call_logging_enabled():
        return
    _ensure_stderr_handler()
    import litellm as _lm

    _ORIG_ACOMPLETION = _lm.acompletion
    _ORIG_COMPLETION = _lm.completion

    async def _wrapped_acompletion(*args: Any, **kwargs: Any) -> Any:
        call_id = uuid.uuid4().hex[:10]
        summary = summarize_litellm_kwargs(kwargs)
        _LOG.info('-> LLM acompletion start call_id=%s source=acompletion %s', call_id, summary)
        t0 = time.perf_counter()
        try:
            resp = await _ORIG_ACOMPLETION(*args, **kwargs)
        except asyncio.CancelledError:
            _LOG.warning(
                '!! LLM acompletion cancelled call_id=%s source=acompletion duration_ms=%.1f %s',
                call_id,
                (time.perf_counter() - t0) * 1000.0,
                summary,
            )
            raise
        except Exception:
            _LOG.error(
                '!! LLM acompletion failed call_id=%s source=acompletion %s',
                call_id,
                summary,
                exc_info=True,
            )
            raise
        dt_ms = (time.perf_counter() - t0) * 1000.0
        extra = _usage_bits(resp)
        _LOG.info(
            '<- LLM acompletion ok call_id=%s source=acompletion duration_ms=%.1f response_type=%s %s %s',
            call_id,
            dt_ms,
            type(resp).__name__,
            extra,
            summary,
        )
        return resp

    def _wrapped_completion(*args: Any, **kwargs: Any) -> Any:
        call_id = uuid.uuid4().hex[:10]
        summary = summarize_litellm_kwargs(kwargs)
        _LOG.info('-> LLM completion start call_id=%s source=completion %s', call_id, summary)
        t0 = time.perf_counter()
        try:
            resp = _ORIG_COMPLETION(*args, **kwargs)
        except Exception:
            _LOG.error(
                '!! LLM completion failed call_id=%s source=completion %s',
                call_id,
                summary,
                exc_info=True,
            )
            raise
        dt_ms = (time.perf_counter() - t0) * 1000.0
        extra = _usage_bits(resp)
        _LOG.info(
            '<- LLM completion ok call_id=%s source=completion duration_ms=%.1f response_type=%s %s %s',
            call_id,
            dt_ms,
            type(resp).__name__,
            extra,
            summary,
        )
        return resp

    _lm.acompletion = _wrapped_acompletion  # type: ignore[method-assign]
    _lm.completion = _wrapped_completion  # type: ignore[method-assign]
    _litellm_wrappers_installed = True
