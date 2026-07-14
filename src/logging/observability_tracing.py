"""
Dual observability: Langfuse (prompts + traces) and Braintrust (sessions + traces).

Langfuse mapping (reference):
- Session: one per call via ``session_id`` on env.
- Trace: one ``call_turn`` per user turn.
- Spans: nested generations, tools, guards, MongoDB, etc.

Braintrust mapping (see :mod:`src.logging.braintrust_tracing`):
- Session: one ``call.session`` per call (``start_call_session`` on ``call_started``).
- Trace: one ``call_turn`` per user↔agent exchange (child of session export); I/O =
  ``user_message`` / ``agent_response``.
- Spans: ``input_guard``, ``agent_turn``, tools, etc. nested under that ``call_turn`` only.
"""

from __future__ import annotations

import logging
from typing import Any, Callable

from src.logging import braintrust_tracing as _bt
from src.logging import langfuse_tracing as _lf
from src.logging.tracing_flags import braintrust_tracing_enabled, langfuse_tracing_enabled

_logger = logging.getLogger(__name__)

# Re-export constants and pure helpers (single implementation).
SILENCE_TIMEOUT_TRACE_INPUT = _lf.SILENCE_TIMEOUT_TRACE_INPUT
CALL_ENDED_RESPONSE = _lf.CALL_ENDED_RESPONSE
TOOLS_WITH_LLM_CHILD_GENERATION = _bt.TOOLS_WITH_LLM_CHILD_GENERATION

conversation_history_from_agent = _lf.conversation_history_from_agent
refresh_conversation_history_on_env = _lf.refresh_conversation_history_on_env
extract_tts_delivered_text = _lf.extract_tts_delivered_text
extract_agent_text_from_call_end_history = _lf.extract_agent_text_from_call_end_history
align_delivered_spacing = _lf.align_delivered_spacing
compute_turn_latency_ms = _lf.compute_turn_latency_ms
clear_langfuse_env_from_agent = _lf.clear_langfuse_env_from_agent

# Langfuse env helpers/constants used by wrappers (e.g. silence_nudge) for read-only env access.
_get = _lf._get
_set_env = _lf._set_env
_del_env = _lf._del_env
_ENV_KEY_CURRENT_AGENT_NAME = _lf._ENV_KEY_CURRENT_AGENT_NAME
_ENV_KEY_LAST_TRACE_OUTPUT = _lf._ENV_KEY_LAST_TRACE_OUTPUT
_ENV_KEY_LAST_TRACE_REF = _lf._ENV_KEY_LAST_TRACE_REF
_ENV_KEY_CURRENT_TRACE = _lf._ENV_KEY_CURRENT_TRACE
_ENV_KEY_AGENT_ACCUMULATED_USAGE = _lf._ENV_KEY_AGENT_ACCUMULATED_USAGE


def _langfuse_active() -> bool:
    return langfuse_tracing_enabled() and _lf._get_client() is not None


def _braintrust_active() -> bool:
    return braintrust_tracing_enabled() and _bt._get_logger() is not None


def _dual(name: str, lf_fn: Callable[..., Any], bt_fn: Callable[..., Any] | None) -> Callable[..., Any]:
    def wrapped(*args: Any, **kwargs: Any) -> Any:
        result: Any = None
        if _langfuse_active():
            result = lf_fn(*args, **kwargs)
        if bt_fn is not None and _braintrust_active():
            try:
                bt_result = bt_fn(*args, **kwargs)
                if result is None and bt_result is not None:
                    return bt_result
            except Exception:
                _logger.warning("Braintrust mirror %s failed", name, exc_info=True)
        return result

    wrapped.__name__ = getattr(lf_fn, "__name__", name)
    wrapped.__doc__ = lf_fn.__doc__
    return wrapped


# Functions mirrored to both backends (same names as langfuse_tracing public API).
_DUAL_NAMES = (
    "mark_end_call_on_turn",
    "set_role_play_prompt_labels_on_env",
    "set_agent_prompt_labels_on_env",
    "clear_agent_prompt_labels_on_env",
    "begin_open_agent_intro_trace",
    "abandon_open_agent_intro_trace",
    "log_intro_trace",
    "has_current_turn_trace",
    "is_silence_timeout_trace_input",
    "merge_user_input_into_current_turn_trace",
    "abandon_current_turn_trace",
    "ensure_turn_trace_for_user_input",
    "has_committed_call_turn",
    "commit_inflight_turn_trace_on_call_end",
    "finalize_traces_on_call_end",
    "reconcile_last_trace_with_tts_delivery",
    "append_text_to_last_trace",
    "start_turn_trace",
    "record_agent_turn_started",
    "start_input_guard_span",
    "end_input_guard_span",
    "mark_agent_chat_invoked_this_turn",
    "is_agent_chat_invoked_this_turn",
    "sanitize_agent_turn_llm_usage",
    "has_agent_turn_span",
    "start_agent_turn_span",
    "end_agent_turn_span",
    "mark_agent_turn_ended_in_stream",
    "pop_agent_turn_ended_in_stream",
    "finish_agent_turn_trace",
    "add_input_guard_span",
    "resolve_tool_call_id_for_langfuse",
    "ensure_tool_span_for_loopback_tool",
    "start_tool_llm_generation_span",
    "end_tool_llm_generation_span",
    "start_tool_span",
    "end_tool_span",
    "mongodb_span_begin",
    "mongodb_span_end",
    "add_tool_span",
    "add_prompt_span",
    "add_agent_generation_span",
    "add_tool_prompt_span",
    "end_turn_trace",
    "log_question_delivery_trace",
    "log_silence_nudge_trace",
    "log_wait_flag_trace",
    "stash_role_play_opening_trace_for_wait_flag",
)

for _name in _DUAL_NAMES:
    globals()[_name] = _dual(_name, getattr(_lf, _name), getattr(_bt, _name, None))


def start_question_delivery_generation_span(*args: Any, **kwargs: Any) -> Any:
    lf_gen = (
        _lf.start_question_delivery_generation_span(*args, **kwargs)
        if _langfuse_active()
        else None
    )
    if _braintrust_active():
        try:
            _bt.start_question_delivery_generation_span(*args, **kwargs)
        except Exception:
            _logger.warning("Braintrust start_question_delivery_generation_span failed", exc_info=True)
    return lf_gen


def end_question_delivery_generation_span(gen: Any | None, **kwargs: Any) -> None:
    if _langfuse_active():
        _lf.end_question_delivery_generation_span(gen, **kwargs)
    if _braintrust_active():
        try:
            _bt.end_question_delivery_generation_span(
                None,
                env=kwargs.get("env"),
                **{k: v for k, v in kwargs.items() if k != "env"},
            )
        except Exception:
            _logger.warning("Braintrust end_question_delivery_generation_span failed", exc_info=True)


def start_call_session(env: Any) -> None:
    """Braintrust session root (Langfuse uses session_id on each trace only)."""
    if _braintrust_active():
        try:
            _bt.start_call_session(env)
        except Exception:
            _logger.warning("Braintrust start_call_session failed", exc_info=True)


def end_call_session(env: Any) -> None:
    if _braintrust_active():
        try:
            _bt.end_call_session(env)
        except Exception:
            _logger.warning("Braintrust end_call_session failed", exc_info=True)


def flush() -> None:
    if _langfuse_active():
        _lf.flush()
    if _braintrust_active():
        try:
            _bt.flush()
        except Exception:
            _logger.warning("Braintrust flush failed", exc_info=True)
