"""
Braintrust tracing for voice call sessions.

Hierarchy (aligned with :mod:`src.logging.langfuse_tracing` and Braintrust session-root stitching):

- **Session** (one per call): root task span named ``session_id``, ``span.export()`` on env,
  ended at ``call_started``. Exactly one session per ``session_id``.
- **Trace** (one per user↔agent exchange): ``call_turn`` task span, child of the session export.
  **Input** = ``user_message``; **output** = ``agent_response`` (plus eval fields).
- **Spans** (under that ``call_turn`` only): ``input_guard``, ``agent_turn``, tools,
  ``question_delivery_generation``, ``system_prompt``, MongoDB, etc.

**TTS (Langfuse parity):** ``end_turn_trace`` / ``log_*_trace`` write the LLM-streamed
``response`` but **defer** ``call_turn`` ``.end()`` until ``reconcile_last_trace_with_tts_delivery``
runs on ``AgentTurnEnded`` (or ``end_pending_trace_safely`` on call end). ``response`` is then
rewritten to TTS-confirmed audio; ``end_time_ns`` is taken from ``_ENV_KEY_LAST_TRACE_PENDING_END_NS``.

Do not start LLM/tool observations at the logger root without a parent ``call_turn``.

Set ``BRAINTRUST_API_KEY`` to enable. Project: ``BRAINTRUST_PROJECT`` (default ``nextgen-cartetia``).
Optional ``TRACE_TAG`` (``DEV`` / ``PROD``) on session and traces.
"""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Any

from src.logging.tracing_call_turn_io import call_turn_input_payload, call_turn_output_payload
from src.logging.tracing_node_type import enrich_io_dict
from src.speech_text import join_speech_chunks

from src.logging.tracing_flags import braintrust_tracing_enabled
from src.logging.tracing_turn_output import (
    merge_call_turn_output,
    snapshot_call_turn_fields_from_output,
    strip_internal_trace_output_keys,
)
from src.logging.tracing_eval_context import (
    attach_eval_context_to_call_turn_output,
    build_session_eval_metadata_for_span,
    conversation_history_before_for_turn,
    get_session_eval_metadata,
    refresh_scorer_inputs_for_response,
    stash_conversation_history_before_for_turn,
)
from src.logging.langfuse_tracing import (
    align_delivered_spacing,
    conversation_history_from_agent,
    extract_agent_text_from_call_end_history,
    extract_tts_delivered_text,
    refresh_conversation_history_on_env,
)

_BT_SPAN_START_NS_ATTR = "_bt_tool_start_ns"
_BT_GEN_START_NS_ATTR = "_bt_gen_start_ns"
_BT_AGENT_GEN_START_NS_ATTR = "_bt_agent_gen_start_ns"

_logger_bt: Any = None


def _enabled() -> bool:
    """True when Braintrust API key is set and logger initialized successfully."""
    return _get_logger() is not None


def _get_logger():
    global _logger_bt
    if not braintrust_tracing_enabled():
        return None
    if not (os.getenv("BRAINTRUST_API_KEY") or "").strip():
        return None
    if _logger_bt is None:
        try:
            from braintrust import init_logger

            project = (os.getenv("BRAINTRUST_PROJECT") or "nextgen-cartetia").strip()
            _logger_bt = init_logger(project=project, set_current=False)
            _logger.info("Braintrust logger initialized for project=%s", project)
        except Exception as exc:
            _logger_bt = False
            _logger.warning(
                "Braintrust disabled: failed to init logger (%s). "
                "Ensure `braintrust` is installed (run `uv lock && uv sync`) and "
                "BRAINTRUST_API_KEY is valid.",
                exc,
            )
    return _logger_bt if _logger_bt is not False else None


def _as_type_to_bt(as_type: str, name: str) -> str:
    if as_type == "tool":
        return "tool"
    if as_type == "generation":
        return "llm"
    n = (name or "").strip().lower()
    if n in ("input_guard", "system_prompt", "mongodb", "question_delivery", "tool_prompt"):
        return "function"
    if n in ("call_turn", "call.session", "wait_flag"):
        return "task"
    return "function" if as_type == "span" else "task"


def _usage_to_metrics(
    usage_details: dict[str, int] | None = None,
    cost_details: dict[str, float] | None = None,
    *,
    llm_duration_ms: float | None = None,
) -> dict[str, float] | None:
    metrics: dict[str, float] = {}
    if usage_details:
        inp = usage_details.get("input")
        out = usage_details.get("output")
        if inp is not None:
            metrics["prompt_tokens"] = float(inp)
        if out is not None:
            metrics["completion_tokens"] = float(out)
        if inp is not None and out is not None:
            metrics["total_tokens"] = float(inp) + float(out)
    if cost_details and cost_details.get("total") is not None:
        try:
            # Braintrust logs UI column is ``estimated_cost`` (not ``total_cost``).
            metrics["estimated_cost"] = float(cost_details["total"])
        except (TypeError, ValueError):
            pass
    if llm_duration_ms is not None:
        try:
            metrics["llm_duration"] = float(llm_duration_ms) / 1000.0
        except (TypeError, ValueError):
            pass
    return metrics or None


def _call_turn_input_payload(user_message: str, agent_name: str, *, env: Any | None = None) -> dict[str, Any]:
    """``call_turn`` input: user speech + receiving agent (Braintrust omits ``user_message``)."""
    return call_turn_input_payload(
        user_message,
        agent_name,
        env=env,
        include_user_message=False,
    )


def _call_turn_output_payload(
    response: str,
    agent_name: str,
    *,
    env: Any | None = None,
    global_memory: dict[str, Any] | None = None,
    module_memory: dict[str, Any] | None = None,
    classification: str | None = None,
    classification_reason: str | None = None,
    interrupted: bool = False,
    duration_ms: float | None = None,
    **extra: Any,
) -> dict[str, Any]:
    """``call_turn`` output: agent speech + eval fields."""
    return call_turn_output_payload(
        response,
        agent_name,
        env=env,
        global_memory=global_memory,
        module_memory=module_memory,
        classification=classification,
        classification_reason=classification_reason,
        interrupted=interrupted,
        duration_ms=duration_ms,
        **extra,
    )


def _sync_open_call_turn_input(env: Any) -> None:
    """Write the current user message on the open ``call_turn`` (visible before the turn ends)."""
    root = _get(env, _ENV_KEY_CURRENT_TRACE)
    if root is None:
        return
    user = (_get(env, _ENV_KEY_TURN_USER_INPUT) or "").strip()
    agent = (
        (_get(env, _ENV_KEY_TURN_RECEIVING_AGENT_NAME) or "").strip()
        or (_get(env, _ENV_KEY_CURRENT_AGENT_NAME) or "").strip()
    )
    _obs_update(root, input=_call_turn_input_payload(user, agent, env=env))


def _require_session_export(env: Any) -> bool:
    """Ensure this call has exactly one Braintrust session root (idempotent)."""
    if env is None or not _get_session_id(env):
        return False
    if _get(env, _ENV_KEY_SESSION_EXPORT):
        return True
    start_call_session(env)
    if _get(env, _ENV_KEY_SESSION_EXPORT):
        return True
    _logger.warning(
        "Braintrust session export missing after start_call_session (session_id=%s)",
        _get_session_id(env),
    )
    return False


def _get_active_call_turn_root(env: Any) -> Any | None:
    """Return the open ``call_turn`` for nesting spans (no side effects)."""
    root = _get(env, _ENV_KEY_CURRENT_TRACE)
    if root is not None:
        return root
    return _get(env, _ENV_KEY_AGENT_INTRO_OPEN_ROOT)


def _open_call_turn_shell(
    env: Any,
    agent_name: str,
    *,
    user_message: str = "",
    intro_open: bool = False,
) -> Any | None:
    """Start a ``call_turn`` under the session when none is open (question/intro paths)."""
    existing = _get_active_call_turn_root(env)
    if existing is not None:
        return existing
    logger = _get_logger()
    if not logger:
        return None
    normalized = _normalize_trace_agent_name(agent_name)
    root = _start_root_call_turn(
        logger,
        env,
        name="call_turn",
        input=_call_turn_input_payload(user_message, normalized, env=env),
        as_type="task",
    )
    if root is None:
        return None
    _apply_trace_correlating_attributes(root, env, trace_name="call_turn")
    if intro_open:
        _set_env(env, _ENV_KEY_AGENT_INTRO_OPEN_ROOT, root)
    return root


def _take_intro_open_call_turn(env: Any) -> Any | None:
    """Return and clear ``_ENV_KEY_AGENT_INTRO_OPEN_ROOT`` for finalization."""
    root = _get(env, _ENV_KEY_AGENT_INTRO_OPEN_ROOT)
    if root is not None:
        _del_env(env, _ENV_KEY_AGENT_INTRO_OPEN_ROOT)
        _del_env(env, _ENV_KEY_AGENT_INTRO_START_NS)
    return root


def _coerce_observability_object(value: Any) -> Any:
    """Ensure span input/output logged to Braintrust are objects, not JSON strings."""
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        text = value.strip()
        if text.startswith("{"):
            try:
                parsed = json.loads(text)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                pass
    return value


def _env_event_fields(
    env: Any | None,
    *,
    input: Any = None,
    output: Any = None,
    metadata: dict[str, Any] | None = None,
    metrics: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Build Braintrust ``start_span`` / ``span.log`` event fields (see trace-application-logic docs)."""
    event: dict[str, Any] = {}
    if input is not None:
        event["input"] = enrich_io_dict(_coerce_observability_object(input), env=env)
    if output is not None:
        event["output"] = enrich_io_dict(_coerce_observability_object(output), env=env)
    meta: dict[str, Any] = {}
    if env is not None:
        meta.update(_trace_metadata_from_env(env) or {})
        sid = _get_session_id(env)
        if sid:
            meta["session_id"] = sid
    if metadata:
        meta.update(metadata)
    if meta:
        event["metadata"] = meta
    if metrics:
        event["metrics"] = metrics
    tags = _trace_tags_from_env()
    if tags:
        event["tags"] = tags
    return event


def _export_span(span: Any) -> str | None:
    if span is None:
        return None
    try:
        exported = span.export()
        return exported if isinstance(exported, str) and exported.strip() else None
    except Exception:
        return None


def _update_trace_export(
    env: Any,
    *,
    output: Any = None,
    input: Any = None,
    metadata: dict[str, Any] | None = None,
    metrics: dict[str, float] | None = None,
) -> bool:
    """Update an already-ended turn via ``update_span(export)`` (TTS reconciliation path)."""
    export = _get(env, _ENV_KEY_LAST_TRACE_EXPORT)
    if not export:
        return False
    try:
        from braintrust import update_span

        kw: dict[str, Any] = {}
        if output is not None:
            kw["output"] = enrich_io_dict(_coerce_observability_object(output), env=env)
        if input is not None:
            kw["input"] = enrich_io_dict(_coerce_observability_object(input), env=env)
        if metadata:
            kw["metadata"] = metadata
        if metrics:
            kw["metrics"] = metrics
        tags = _trace_tags_from_env()
        if tags:
            kw["tags"] = tags
        if kw:
            update_span(export, **kw)
        return True
    except Exception:
        return False


def _obs_start(
    parent: Any,
    *,
    name: str,
    input: Any = None,
    as_type: str = "span",
    model: str | None = None,
    usage_details: dict[str, int] | None = None,
    cost_details: dict[str, float] | None = None,
    parent_export: str | None = None,
    env: Any | None = None,
) -> Any:
    bt_type = _as_type_to_bt(as_type, name)
    kw: dict[str, Any] = {
        "name": name,
        "span_attributes": {"type": bt_type},
        "set_current": False,
    }
    if parent_export:
        kw["parent"] = parent_export
    extra_meta: dict[str, Any] | None = {"model": model} if model else None
    # Token/cost metrics are logged once at span end via ``_obs_update`` so Braintrust does not
    # double-count start + end merge rows in dashboards (Langfuse only sets usage on update/end).
    _ = usage_details, cost_details
    event = _env_event_fields(
        env,
        input=input,
        metadata=extra_meta,
    )
    return parent.start_span(**kw, **event)


def _start_root_call_turn(logger: Any, env: Any, **kwargs: Any) -> Any | None:
    """Start a ``call_turn`` trace under the session export (never a logger-root orphan)."""
    if env is not None and not _require_session_export(env):
        return None
    export = _get(env, _ENV_KEY_SESSION_EXPORT) if env is not None else None
    if env is not None and not export:
        return None
    return _obs_start(logger, parent_export=export, env=env, **kwargs)


def _obs_start_under_call_turn(env: Any, parent: Any | None, **kwargs: Any) -> Any | None:
    """Start a nested span; *parent* must be the active ``call_turn``."""
    if parent is None:
        return None
    return _obs_start(parent, env=env, **kwargs)


def _obs_update(
    span: Any,
    *,
    output: Any = None,
    input: Any = None,
    metadata: dict[str, Any] | None = None,
    model: str | None = None,
    usage_details: dict[str, int] | None = None,
    cost_details: dict[str, float] | None = None,
    metrics: dict[str, float] | None = None,
    tags: list[str] | None = None,
    env: Any | None = None,
    **extra: Any,
) -> None:
    if span is None:
        return
    _ = extra
    log_kw: dict[str, Any] = {}
    if output is not None:
        log_kw["output"] = enrich_io_dict(_coerce_observability_object(output), env=env)
    if input is not None:
        log_kw["input"] = enrich_io_dict(_coerce_observability_object(input), env=env)
    meta = dict(metadata) if metadata else {}
    if model:
        meta["model"] = model
    usage_metrics = _usage_to_metrics(usage_details, cost_details)
    if usage_metrics:
        log_kw["metrics"] = {**(metrics or {}), **usage_metrics}
    elif metrics:
        log_kw["metrics"] = metrics
    if meta:
        log_kw["metadata"] = meta
    bt_tags = tags or _trace_tags_from_env()
    if bt_tags:
        log_kw["tags"] = bt_tags
    if log_kw:
        try:
            span.log(**log_kw)
        except Exception:
            pass


def _obs_end(span: Any, *, end_time: float | int | None = None) -> None:
    if span is None:
        return
    try:
        if end_time is not None:
            et = float(end_time)
            if et > 1e12:
                et = et / 1e9
            span.end(end_time=et)
        else:
            span.end()
    except Exception:
        pass


def _end_time_sec_from_start_and_duration_ms(start_ns: int | None, duration_ms: float | None) -> float | None:
    if start_ns is None or duration_ms is None:
        return None
    try:
        return float(start_ns) / 1e9 + float(duration_ms) / 1000.0
    except (TypeError, ValueError):
        return None


def _pending_end_sec_from_ns(pending_ns: int | float | None) -> float | None:
    if pending_ns is None:
        return None
    try:
        v = float(pending_ns)
        return v / 1e9 if v > 1e12 else v
    except (TypeError, ValueError):
        return None


def start_call_session(env: Any) -> None:
    """Start ``call.session`` root task span; store export on env for child traces.

    Follows Braintrust session-root pattern: export parent id, end session span, attach
    turns with ``parent=export`` so they group in Sessions / Thread view.
    """
    logger = _get_logger()
    if not logger or env is None:
        return
    session_id = _get_session_id(env)
    if not session_id or _get(env, _ENV_KEY_SESSION_EXPORT):
        return
    try:
        event = _env_event_fields(
            env,
            input={"session_id": session_id, "event": "call_started"},
            metadata={
                "trace_name": "call.session",
                "flow_config": get_session_eval_metadata(env).get("flow_config") or {},
            },
        )
        span = logger.start_span(
            name="call.session",
            span_attributes={"type": "task"},
            set_current=False,
            **event,
        )
        exported = _export_span(span)
        if exported:
            _set_env(env, _ENV_KEY_SESSION_EXPORT, exported)
        _obs_end(span)
    except Exception:
        _logger.warning("Braintrust start_call_session failed", exc_info=True)


def end_call_session(env: Any) -> None:
    """Finalize session span and clear export (call ended)."""
    if env is None:
        return
    try:
        end_pending_trace_safely(env, on_call_end=True)
    except Exception:
        pass
    export = _get(env, _ENV_KEY_SESSION_EXPORT)
    if export:
        try:
            from braintrust import update_span

            sid = _get_session_id(env) or ""
            last_out = _get(env, _ENV_KEY_LAST_TRACE_OUTPUT)
            gm = (
                (last_out or {}).get("global_memory")
                if isinstance(last_out, dict) and isinstance(last_out.get("global_memory"), dict)
                else {}
            )
            eval_meta = build_session_eval_metadata_for_span(env, gm)
            session_meta = {
                "session_id": sid,
                "trace_name": "call.session",
                "flow_config": eval_meta.get("flow_config") or {},
                "eval_meta": {
                    "screening_results": eval_meta.get("screening_results") or {},
                    "module_tools_map": eval_meta.get("module_tools_map") or {},
                    "repetition_filler_max_count": eval_meta.get("repetition_filler_max_count", 5),
                    "candidate_intro_info_json": eval_meta.get("candidate_intro_info_json") or "",
                    "persona_context": eval_meta.get("persona_context") or "",
                    "supported_languages": eval_meta.get("supported_languages") or [],
                },
            }
            update_span(
                export,
                output={
                    "session_id": sid,
                    "event": "call_ended",
                    "last_turn": last_out if isinstance(last_out, dict) else {},
                },
                metadata=session_meta,
                metrics={"end": time.time()},
            )
        except Exception:
            _logger.debug("Braintrust end_call_session update_span failed", exc_info=True)
    _del_env(env, _ENV_KEY_SESSION_EXPORT)



_logger = logging.getLogger(__name__)

# Shape for LLM usage passed from LiteLLM or Line LlmAgent
LLMUsageDict = dict[str, Any]  # input_tokens, output_tokens, cost, duration_ms, model (optional)

_ENV_KEY_CURRENT_TRACE = "_bt_current_trace"
_ENV_KEY_SESSION_ID = "session_id"
_ENV_KEY_SESSION_EXPORT = "_bt_session_export"
_ENV_KEY_CALL_METADATA = "call_metadata"
_ENV_KEY_INPUT_GUARD_SPAN = "_bt_input_guard_span"
_ENV_KEY_INPUT_GUARD_GEN_SPAN = "_bt_input_guard_generation_span"
_ENV_KEY_TOOL_SPANS = "_bt_tool_spans"  # storage key (see _allocate_tool_span_storage_key) -> observation
_ENV_KEY_TOOL_ANON_SEQ = "_bt_tool_anon_seq"  # int counter for synthetic keys when tool_call_id is empty
_ENV_KEY_TOOL_GEN_SPANS = "_bt_tool_gen_spans"  # tool_call_id -> open generation span (inner LLM)
# Set on span objects in-process so end() can pass end_time (latency in UI matches duration_ms).
_ENV_KEY_AGENT_ACCUMULATED_USAGE = "_bt_agent_accumulated_llm_usage"
# Set when ``_UsageCaptureStreamWrapper`` opens a Line ``_llm.chat()`` stream this ``call_turn``.
_ENV_KEY_AGENT_CHAT_INVOKED_THIS_TURN = "_bt_agent_chat_invoked_this_turn"
_ENV_KEY_TOOL_LOOPBACK_MS = "_bt_tool_loopback_duration_ms"  # tool_call_id -> loopback body duration (ms)
# Same key as agents.input_guard._LANGFUSE_GUARD_PROMPT_MD (generation input markdown).
_ENV_KEY_GUARD_PROMPT_MD = "_bt_guard_prompt_md"
_ENV_KEY_TOOL_SPANS_PENDING = "_bt_tool_spans_pending"  # list of (tool_call_id, tool_name) for matching on return
_ENV_KEY_AGENT_TURN_GEN = "_bt_agent_turn_gen"  # generation span for agent LLM turn (started when stream starts, ended when stream ends)
_ENV_KEY_AGENT_TURN_ENDED_IN_STREAM = "_bt_agent_turn_ended_in_stream"  # set by stream wrapper when it ends the span so we don't add_agent_generation_span
_ENV_KEY_USER_TURN_ENDED_TS = "_bt_user_turn_ended_ts"  # perf_counter() when UserTurnEnded is received (trace start)
_ENV_KEY_AGENT_TURN_STARTED_TS = "_bt_agent_turn_started_ts"  # perf_counter() when first agent output is yielded (AgentTurnStarted)
_ENV_KEY_TURN_TRACE_START_NS = "_bt_turn_trace_start_ns"  # time_ns() when trace started, for end_time on trace span
_ENV_KEY_HAS_COMMITTED_CALL_TURN = "_bt_has_committed_call_turn"  # set after end_turn_trace; never cleared
_ENV_KEY_LAST_TRACE_REF = "_bt_last_trace_ref"    # observation ref from the last committed call_turn
_ENV_KEY_LAST_TRACE_EXPORT = "_bt_last_trace_export"  # optional export handle (non-TTS paths)
_ENV_KEY_LAST_TRACE_OUTPUT = "_bt_last_trace_output"  # output dict of the last committed call_turn
# Snapshot of eval fields (memory, classification) at ``end_turn_trace`` time so TTS
# reconciliation on ``AgentTurnEnded`` cannot drop them when rewriting ``response``.
_ENV_KEY_LAST_TRACE_FIELDS = "_bt_last_trace_fields"
# end_time_ns to use when finalizing the trace deferred for AgentTurnEnded
# reconciliation (same contract as Langfuse ``_ENV_KEY_LAST_TRACE_PENDING_END_NS``).
_ENV_KEY_LAST_TRACE_PENDING_END_NS = "_bt_last_trace_pending_end_ns"
_ENV_KEY_TURN_USER_INPUT = "_bt_turn_user_input"  # user_input stored at start_turn_trace for retrieval
# Agent that received the user turn (set at start_turn_trace); input.agent_name stays this even on handoff.
_ENV_KEY_TURN_RECEIVING_AGENT_NAME = "_bt_turn_receiving_agent_name"
_ENV_KEY_PENDING_USER_INPUT = "_bt_pending_user_input"  # accumulated input from zero-response turns
_ENV_KEY_CURRENT_AGENT_NAME = "_bt_current_agent_name"  # plain string updated on every agent change; used by silence_nudge
# Open ``call_turn`` root started before first-question intro paraphrase LiteLLM so
# ``question_delivery_generation`` can nest under the same trace as :func:`log_intro_trace` finalizes.
_ENV_KEY_AGENT_INTRO_OPEN_ROOT = "_bt_agent_intro_open_root"
_ENV_KEY_QUESTION_DELIVERY_GEN = "_bt_question_delivery_gen"
# time.time_ns() captured right before the intro / no-user-speech ``call_turn`` root span is started.
# Used to set ``end_time`` so the trace's user-perceived latency renders as 0 ms in Langfuse
# (no user spoke, so there is no UserTurnEnded -> first AgentSendText interval to measure).
_ENV_KEY_AGENT_INTRO_START_NS = "_bt_agent_intro_start_ns"
_ENV_KEY_AGENT_PROMPT_LABEL = "_bt_agent_prompt_label"
_ENV_KEY_TOOL_USAGE_LABEL = "_bt_tool_usage_label"
_ENV_KEY_ACK_INSTRUCTIONS_LABEL = "_bt_ack_instructions_label"
_ENV_KEY_CONNECTOR_INSTRUCTIONS_LABEL = "_bt_connector_instructions_label"
_ENV_KEY_ROLE_PLAY_PROMPT_LABELS = "_bt_role_play_prompt_labels"
_ENV_KEY_INPUT_GUARD_PROMPT_LABEL = "_bt_input_guard_prompt_label"
# Latest merged SDK+local transcript; used when a trace commits without an explicit history arg.
_ENV_KEY_LATEST_CONVERSATION_HISTORY = "_bt_latest_conversation_history"
# Build-time role-play opener metadata stashed on CallStarted until log_wait_flag_trace.
_ENV_KEY_ROLE_PLAY_OPENING_PENDING = "_bt_role_play_opening_pending"

# Langfuse ``call_turn`` input when ``GuardedLlmAgent`` handles a server silence nudge
# (synthetic ``UserTurnEnded``). Must match ``wrappers/guarded_llm_agent`` silence path.
SILENCE_TIMEOUT_TRACE_INPUT = "(silence timeout)"

# Recorded on ``call_turn`` output when the call ends (e.g. ``end_call``) before the agent
# delivered any speech for that turn — distinct from a mid-call empty/interrupted turn.
CALL_ENDED_RESPONSE = "<call_ended>"

_ENV_KEY_END_CALL_THIS_TURN = "_bt_end_call_this_turn"


def _call_turn_response_for_langfuse(response: str, *, use_call_ended_sentinel: bool) -> str:
    """Return *response* when non-empty; otherwise ``<call_ended>`` or ``""`` per *use_call_ended_sentinel*."""
    text = (response or "").strip()
    if text:
        return text
    return CALL_ENDED_RESPONSE if use_call_ended_sentinel else ""


def mark_end_call_on_turn(env: Any) -> None:
    """Mark the current ``call_turn`` so an empty final response is logged as ``<call_ended>`` on hangup."""
    if env is not None:
        _set_env(env, _ENV_KEY_END_CALL_THIS_TURN, True)


def _conversation_history_for_trace_output(
    env: Any, explicit: str | None = None
) -> str | None:
    """Resolve conversation history for Langfuse trace output (explicit arg wins, then env stash)."""
    if explicit is not None and str(explicit).strip():
        return str(explicit).strip()
    stashed = _get(env, _ENV_KEY_LATEST_CONVERSATION_HISTORY)
    if stashed is not None and str(stashed).strip():
        return str(stashed).strip()
    return None


def _resolve_conversation_history_for_trace(
    env: Any,
    conversation_history: str | None = None,
    *,
    response_fallback: str | None = None,
) -> str:
    """Resolve transcript text for trace output; optional single-turn ``agent:`` fallback."""
    hist = _conversation_history_for_trace_output(env, conversation_history)
    if hist:
        return hist
    spoken = (response_fallback or "").strip()
    if spoken:
        return f"agent: {json.dumps(spoken)}"
    return ""


def _apply_eval_context_to_call_turn(
    env: Any,
    output: dict[str, Any],
    *,
    input_dict: dict[str, Any] | None = None,
    user_input: str = "",
    input_agent_name: str = "",
    output_agent_name: str = "",
    tags: list[str] | None = None,
) -> dict[str, Any] | None:
    """Attach ``eval_context`` + ``scorer_data`` for Braintrust online scorers."""
    if env is None or not isinstance(output, dict):
        return None
    return attach_eval_context_to_call_turn_output(
        output,
        env,
        input_agent_name=input_agent_name,
        output_agent_name=output_agent_name,
        user_input=user_input,
        conversation_history_before=conversation_history_before_for_turn(env),
        tags=tags,
        input_payload=input_dict,
    )


def _merge_eval_meta_into_trace_meta(
    trace_meta: dict[str, Any] | None,
    eval_meta: dict[str, Any] | None,
) -> dict[str, Any]:
    merged = dict(trace_meta or {})
    if isinstance(eval_meta, dict):
        merged.update(eval_meta)
    return merged


def _refresh_eval_context_after_output_merge(output: dict[str, Any], response: str) -> None:
    refresh_scorer_inputs_for_response(output, response)
    if "response" in output:
        output["response"] = (response or "").strip()


def _attach_conversation_history_to_output(
    output: dict[str, Any], env: Any, conversation_history: str | None = None
) -> None:
    hist = _resolve_conversation_history_for_trace(env, conversation_history)
    if hist:
        output["conversation_history"] = hist


def _normalize_trace_agent_name(agent_name: str | None) -> str:
    """Normalize agent names for trace consistency.

    - Module agents: ``node_id_question_id``
    - Connector agents: ``node_id``
    - Wait-flag wrappers: collapse ``*_flag_wait_*`` to ``node_id_question_id``
    """
    raw = (agent_name or "").strip()
    if not raw:
        return ""
    marker = "_flag_wait_"
    if marker in raw:
        node_id, _, qid = raw.partition(marker)
        node_id = node_id.strip()
        qid = qid.strip()
        if node_id and qid:
            return f"{node_id}_{qid}"
        return node_id or qid
    return raw


def _with_prompt_labels(
    payload: dict[str, Any],
    *,
    prompt_label: str | None = None,
    tool_usage_label: str | None = None,
    acknowledgement_instructions_label: str | None = None,
    connector_instructions_label: str | None = None,
    role_play_prompt_labels: dict[str, str] | None = None,
    env: Any | None = None,
) -> dict[str, Any]:
    """Attach Langfuse prompt label metadata to span input/output dicts."""
    out = dict(payload)
    if role_play_prompt_labels:
        for key, val in role_play_prompt_labels.items():
            if isinstance(val, str) and val.strip():
                out[key] = val.strip()
        if prompt_label and prompt_label.strip():
            out["prompt_label"] = prompt_label.strip()
        return enrich_io_dict(out, env=env)
    if prompt_label:
        out["prompt_label"] = prompt_label
    if tool_usage_label:
        out["tool_usage_label"] = tool_usage_label
    if acknowledgement_instructions_label:
        out["acknowledgement_instructions_label"] = acknowledgement_instructions_label
    if connector_instructions_label:
        out["connector_instructions_label"] = connector_instructions_label
    return enrich_io_dict(out, env=env)


def set_role_play_prompt_labels_on_env(env: Any, labels: dict[str, str] | None) -> None:
    """Store role_play segment / retry-instruction labels for agent_turn and intro traces."""
    if not labels:
        _del_env(env, _ENV_KEY_ROLE_PLAY_PROMPT_LABELS)
        return
    cleaned = {k: v.strip() for k, v in labels.items() if isinstance(k, str) and isinstance(v, str) and v.strip()}
    if cleaned:
        _set_env(env, _ENV_KEY_ROLE_PLAY_PROMPT_LABELS, cleaned)
    else:
        _del_env(env, _ENV_KEY_ROLE_PLAY_PROMPT_LABELS)


def _role_play_prompt_labels_from_env(env: Any) -> dict[str, str] | None:
    raw = _get(env, _ENV_KEY_ROLE_PLAY_PROMPT_LABELS)
    if not isinstance(raw, dict):
        return None
    out = {k: v.strip() for k, v in raw.items() if isinstance(k, str) and isinstance(v, str) and v.strip()}
    return out or None


def _resolve_prompt_labels_for_span(
    env: Any,
    *,
    prompt_label: str | None = None,
    tool_usage_label: str | None = None,
    acknowledgement_instructions_label: str | None = None,
    connector_instructions_label: str | None = None,
) -> tuple[str | None, str | None, str | None, str | None, dict[str, str] | None]:
    """Env-stored labels with optional overrides. Role-play extras replace generic module labels."""
    pl, tul, ail, cil = _agent_prompt_labels_from_env(env)
    rp = _role_play_prompt_labels_from_env(env)
    if prompt_label:
        pl = prompt_label
    if tool_usage_label:
        tul = tool_usage_label
    if acknowledgement_instructions_label:
        ail = acknowledgement_instructions_label
    if connector_instructions_label:
        cil = connector_instructions_label
    if rp:
        return None, None, None, None, rp
    return pl, tul, ail, cil, None


def set_agent_prompt_labels_on_env(
    env: Any,
    *,
    prompt_label: str | None = None,
    tool_usage_label: str | None = None,
    acknowledgement_instructions_label: str | None = None,
    connector_instructions_label: str | None = None,
) -> None:
    """Store main-agent prompt labels on env for :func:`start_agent_turn_span` / :func:`finish_agent_turn_trace`."""
    if prompt_label:
        _set_env(env, _ENV_KEY_AGENT_PROMPT_LABEL, prompt_label)
    if tool_usage_label:
        _set_env(env, _ENV_KEY_TOOL_USAGE_LABEL, tool_usage_label)
    if acknowledgement_instructions_label:
        _set_env(env, _ENV_KEY_ACK_INSTRUCTIONS_LABEL, acknowledgement_instructions_label)
    if connector_instructions_label:
        _set_env(env, _ENV_KEY_CONNECTOR_INSTRUCTIONS_LABEL, connector_instructions_label)


def _agent_prompt_labels_from_env(
    env: Any,
) -> tuple[str | None, str | None, str | None, str | None]:
    pl = _get(env, _ENV_KEY_AGENT_PROMPT_LABEL)
    tul = _get(env, _ENV_KEY_TOOL_USAGE_LABEL)
    ail = _get(env, _ENV_KEY_ACK_INSTRUCTIONS_LABEL)
    cil = _get(env, _ENV_KEY_CONNECTOR_INSTRUCTIONS_LABEL)
    return (
        pl if isinstance(pl, str) and pl.strip() else None,
        tul if isinstance(tul, str) and tul.strip() else None,
        ail if isinstance(ail, str) and ail.strip() else None,
        cil if isinstance(cil, str) and cil.strip() else None,
    )


def clear_agent_prompt_labels_on_env(env: Any) -> None:
    for key in (
        _ENV_KEY_AGENT_PROMPT_LABEL,
        _ENV_KEY_TOOL_USAGE_LABEL,
        _ENV_KEY_ACK_INSTRUCTIONS_LABEL,
        _ENV_KEY_CONNECTOR_INSTRUCTIONS_LABEL,
        _ENV_KEY_ROLE_PLAY_PROMPT_LABELS,
        _ENV_KEY_INPUT_GUARD_PROMPT_LABEL,
    ):
        _del_env(env, key)


def _ensure_bt_env_vars() -> None:
    """Normalize Langfuse env var names (SDK reads ``LANGFUSE_HOST``, we also accept ``LANGFUSE_BASE_URL``)."""
    if not (os.getenv("LANGFUSE_HOST") or "").strip():
        base = (os.getenv("LANGFUSE_BASE_URL") or "").strip()
        if base:
            os.environ["LANGFUSE_HOST"] = base.rstrip("/")


def _get(env: Any, key: str) -> Any:
    if hasattr(env, "get") and callable(env.get):
        return env.get(key)
    return getattr(env, key, None)


def _set_env(env: Any, key: str, value: Any) -> None:
    try:
        if hasattr(env, "__setitem__"):
            env[key] = value
        else:
            setattr(env, key, value)
    except Exception:
        pass


def _del_env(env: Any, key: str) -> None:
    if hasattr(env, "__delitem__"):
        try:
            del env[key]
        except KeyError:
            pass
    else:
        try:
            delattr(env, key)
        except AttributeError:
            pass


def _compute_turn_latency_ms(env: Any) -> float | None:
    """Milliseconds from user stop speaking to first agent speech (UserTurnEnded → first AgentSendText)."""
    u = _get(env, _ENV_KEY_USER_TURN_ENDED_TS)
    a = _get(env, _ENV_KEY_AGENT_TURN_STARTED_TS)
    if u is None or a is None:
        return None
    try:
        ms = (float(a) - float(u)) * 1000.0
        return ms if ms >= 0 else None
    except (TypeError, ValueError):
        return None


def _end_time_ns_from_start_and_duration_ms(start_ns: int | None, duration_ms: float | None) -> int | None:
    """Nanosecond epoch end time so span latency (end - start) matches measured ``duration_ms``."""
    if start_ns is None or duration_ms is None:
        return None
    try:
        return int(start_ns + round(float(duration_ms) * 1e6))
    except (TypeError, ValueError):
        return None


def _pending_end_ns_for_call_turn(env: Any, turn_ms: float | None) -> int | None:
    """
    ``end_time`` for a deferred ``call_turn`` ``.end()`` so Braintrust span duration
    matches user-perceived latency (``duration_ms`` when set).

    When the user spoke but the agent never yielded ``AgentSendText``, pin ``end_time``
    to the trace ``start_time`` so the UI does not show full turn wall time as perceived latency.
    """
    turn_trace_start_ns = _get(env, _ENV_KEY_TURN_TRACE_START_NS)
    if turn_trace_start_ns is None:
        return None
    if turn_ms is not None:
        return _end_time_ns_from_start_and_duration_ms(turn_trace_start_ns, turn_ms)
    return int(turn_trace_start_ns)


def _duration_ms_from_usage(llm_usage: LLMUsageDict | None) -> float | None:
    if not llm_usage:
        return None
    v = llm_usage.get("duration_ms")
    if v is None:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _tool_loopback_duration_ms(env: Any, tool_call_id: str, llm_usage: LLMUsageDict | None) -> float | None:
    """``duration_ms`` for a tool span: prefer ``@loopback_tool`` body time on env, else usage dict."""
    m = _get(env, _ENV_KEY_TOOL_LOOPBACK_MS)
    if isinstance(m, dict) and tool_call_id:
        v = m.get(tool_call_id)
        if v is not None:
            try:
                return float(v)
            except (TypeError, ValueError):
                pass
    return _duration_ms_from_usage(llm_usage)


def _get_session_id(env: Any) -> str | None:
    sid = _get(env, _ENV_KEY_SESSION_ID)
    if sid is None or not isinstance(sid, str):
        return None
    return (sid or "").strip()[:200] or None


def _get_call_metadata(env: Any) -> dict | None:
    """Return Cartesia call metadata dict stored on env, or None."""
    meta = _get(env, _ENV_KEY_CALL_METADATA)
    return meta if isinstance(meta, dict) else None


def _trace_metadata_from_env(env: Any) -> dict[str, Any] | None:
    """Langfuse trace metadata: Cartesia ``call_metadata`` plus ``user_id_project_id`` when set on env."""
    merged: dict[str, Any] = {}
    call_meta = _get_call_metadata(env)
    if call_meta:
        merged.update(call_meta)
    upid = _get(env, "user_id_project_id")
    if isinstance(upid, str) and (upid or "").strip():
        merged["user_id_project_id"] = (upid or "").strip()[:500]
    return merged if merged else None


def _trace_tags_from_env() -> list[str] | None:
    """Allowed env tags applied to all traces (only ``DEV`` / ``PROD``)."""
    raw = (os.getenv("TRACE_TAG") or "").strip()
    if not raw:
        return None
    upper = raw.upper()
    if upper in {"DEV", "PROD"}:
        return [upper]
    return None


def _apply_trace_correlating_attributes(
    observation: Any,
    env: Any,
    *,
    trace_name: str | None = None,
    extra_tags: list[str] | None = None,
    session_id: str | None = None,
    metadata: dict[str, Any] | None = None,
    tags: list[str] | None = None,
) -> None:
    """Attach session metadata and TRACE_TAG to the span."""
    if observation is None:
        return
    meta: dict[str, Any] = dict(_trace_metadata_from_env(env) or {})
    sid = session_id or _get_session_id(env)
    if sid:
        meta["session_id"] = sid
    if trace_name:
        meta["trace_name"] = trace_name[:200]
    if metadata:
        meta.update(metadata)
    bt_tags = list(_trace_tags_from_env() or [])
    if extra_tags:
        bt_tags.extend(extra_tags)
    if tags:
        bt_tags.extend(tags)
    bt_tags = list(dict.fromkeys(bt_tags)) or None
    _obs_update(observation, metadata=meta or None, tags=bt_tags, env=env)


def _usage_to_langfuse_details(llm_usage: LLMUsageDict | None) -> tuple[dict[str, int] | None, dict[str, float] | None]:
    """Map tool LLM usage to Langfuse ``usage_details`` / ``cost_details`` (generation spans).
    Supports token counts and/or cost when LiteLLM only returns one of them.
    """
    if not llm_usage or not isinstance(llm_usage, dict):
        return None, None
    inp = llm_usage.get("input_tokens") or llm_usage.get("prompt_tokens")
    out = llm_usage.get("output_tokens") or llm_usage.get("completion_tokens")
    usage_details: dict[str, int] = {}
    if inp is not None:
        try:
            usage_details["input"] = int(inp)
        except (TypeError, ValueError):
            pass
    if out is not None:
        try:
            usage_details["output"] = int(out)
        except (TypeError, ValueError):
            pass
    cost_val = llm_usage.get("cost")
    cost_details: dict[str, float] | None = None
    if cost_val is not None:
        try:
            cost_details = {"total": float(cost_val)}
        except (TypeError, ValueError):
            pass
    ud = usage_details if usage_details else None
    if ud is None and cost_details is None:
        return None, None
    return ud, cost_details


def _snapshot_call_turn_fields_from_output(output: dict[str, Any]) -> dict[str, Any]:
    return snapshot_call_turn_fields_from_output(
        output, normalize_agent_name=_normalize_trace_agent_name
    )


def _merge_call_turn_output_for_langfuse(
    stored: dict[str, Any] | None,
    fields: dict[str, Any] | None,
    *,
    response: str,
    streamed: str,
    truncated: bool,
) -> dict[str, Any]:
    return merge_call_turn_output(
        stored,
        fields,
        response=response,
        streamed=streamed,
        truncated=truncated,
        normalize_agent_name=_normalize_trace_agent_name,
    )


def begin_open_agent_intro_trace(env: Any, agent_name: str | None = None) -> None:
    """
    Start a ``call_turn`` root span and keep it on ``env`` so nested observations
    (e.g. ``question_delivery_generation``) attach before :func:`log_intro_trace` finalizes it.

    Used for the first interview question when intro paraphrase runs after the connector
    speaks but before ``log_intro_trace`` would otherwise create the trace.
    """
    logger = _get_logger()
    if not logger or env is None:
        return
    if _get(env, _ENV_KEY_AGENT_INTRO_OPEN_ROOT) is not None:
        return
    session_id = _get_session_id(env)
    if not session_id:
        return
    # Defensive: close any prior speech-bearing trace awaiting reconciliation.
    end_pending_trace_safely(env)
    try:
        start_ns = time.time_ns()
        root = _open_call_turn_shell(
            env,
            agent_name or "",
            user_message="",
            intro_open=True,
        )
        if root is not None:
            _set_env(env, _ENV_KEY_AGENT_INTRO_START_NS, start_ns)
    except Exception:
        pass


def abandon_open_agent_intro_trace(env: Any) -> None:
    """End and discard an open connector-intro ``call_turn`` root without the normal ``log_intro_trace`` children."""
    root = _get(env, _ENV_KEY_AGENT_INTRO_OPEN_ROOT)
    if root is None:
        return
    try:
        _del_env(env, _ENV_KEY_AGENT_INTRO_OPEN_ROOT)
        _del_env(env, _ENV_KEY_AGENT_INTRO_START_NS)
        _obs_update(root, output={"response": "", "agent_name": "", "abandoned": True})
        _obs_end(root)
    except Exception:
        pass


def _resolve_trace_root(env: Any, trace_root: Any | None = None) -> Any | None:
    """``call_turn`` root for nested spans: explicit ``trace_root`` or env ``_ENV_KEY_CURRENT_TRACE``."""
    if trace_root is not None:
        return trace_root
    return _get(env, _ENV_KEY_CURRENT_TRACE)


def log_intro_trace(
    env: Any,
    intro_text: str,
    agent_name: str | None = None,
    system_prompt: str | None = None,
    llm_usage: LLMUsageDict | None = None,
    *,
    prompt_label: str | None = None,
    tool_usage_label: str | None = None,
    acknowledgement_instructions_label: str | None = None,
    connector_instructions_label: str | None = None,
    conversation_history: str | None = None,
    global_memory: dict[str, Any] | None = None,
    module_memory: dict[str, Any] | None = None,
    role_play_prompt_labels: dict[str, str] | None = None,
) -> None:
    """
    Log a ``call_turn`` trace for the agent's opening intro (CallStarted path).
    No user input; output = the intro text the agent speaks first.
    Includes a system_prompt child span when provided. When llm_usage is provided,
    adds ``connector_intro_generation`` (tokens/cost). Always records ``agent_turn`` via the
    same :func:`start_agent_turn_span` / :func:`finish_agent_turn_trace` path as user
    ``call_turn`` traces (``llm_usage=None`` — no runtime ``_llm.chat()`` for ``introduction``).
    Attaches Cartesia call metadata (from env) to the trace when available.

    When :func:`begin_open_agent_intro_trace` was used, reuses that root (already has
    trace correlating attributes) so nested spans stay under the same trace.
    """
    logger = _get_logger()
    if not logger:
        return
    session_id = _get_session_id(env)
    if not session_id:
        return
    if role_play_prompt_labels:
        set_role_play_prompt_labels_on_env(env, role_play_prompt_labels)
    pl, tul, ail, cil, rp = _resolve_prompt_labels_for_span(
        env,
        prompt_label=prompt_label,
        tool_usage_label=tool_usage_label,
        acknowledgement_instructions_label=acknowledgement_instructions_label,
        connector_instructions_label=connector_instructions_label,
    )
    if role_play_prompt_labels:
        rp = role_play_prompt_labels
    try:
        open_root = _get(env, _ENV_KEY_AGENT_INTRO_OPEN_ROOT)
        if open_root is not None:
            _del_env(env, _ENV_KEY_AGENT_INTRO_OPEN_ROOT)
            root = open_root
            intro_start_ns = _get(env, _ENV_KEY_AGENT_INTRO_START_NS)
            _del_env(env, _ENV_KEY_AGENT_INTRO_START_NS)
        else:
            # Defensive: close any prior speech-bearing trace awaiting reconciliation.
            end_pending_trace_safely(env)
            # Capture start_ns just before start_observation so end_time = start_ns
            # gives a 0-ms user-perceived latency (no user spoke for the intro turn).
            intro_start_ns = time.time_ns()
            root = _start_root_call_turn(
                logger,
                env,
                name="call_turn",
                input=_call_turn_input_payload("", agent_name or "", env=env),
                as_type="task",
            )
            if root is None:
                return
            _apply_trace_correlating_attributes(root, env, trace_name="call_turn")
        if llm_usage:
            usage_details, cost_details = _usage_to_langfuse_details(llm_usage)
            if usage_details is not None or cost_details is not None:
                try:
                    gen = _obs_start(root, 
                        name="connector_intro_generation",
                        input=_with_prompt_labels(
                            {"agent_name": agent_name or "", "prompt": system_prompt or ""},
                            prompt_label=pl,
                            tool_usage_label=tul,
                            acknowledgement_instructions_label=ail,
                            connector_instructions_label=cil,
                            role_play_prompt_labels=rp,
                        ),
                        as_type="generation",
                        model=llm_usage.get("model") if isinstance(llm_usage.get("model"), str) else None,
                    )
                    _obs_update(
                        gen,
                        output=intro_text or "",
                        usage_details=usage_details,
                        cost_details=cost_details,
                    )
                    dm = _duration_ms_from_usage(llm_usage)
                    if dm is not None:
                        try:
                            _obs_update(gen, metadata={"duration_ms": float(dm)})
                        except (TypeError, ValueError):
                            pass
                    _obs_end(gen)
                except Exception:
                    pass
        if system_prompt:
            prompt_span = _obs_start(root, 
                name="system_prompt",
                input=_with_prompt_labels(
                    {"agent_name": agent_name or ""},
                    prompt_label=pl,
                    tool_usage_label=tul,
                    acknowledgement_instructions_label=ail,
                    connector_instructions_label=cil,
                    role_play_prompt_labels=rp,
                ),
                as_type="span",
            )
            labeled_output = _with_prompt_labels(
                {"prompt": system_prompt},
                prompt_label=pl,
                tool_usage_label=tul,
                acknowledgement_instructions_label=ail,
                connector_instructions_label=cil,
                role_play_prompt_labels=rp,
            )
            _obs_update(prompt_span, 
                output=labeled_output
                if (
                    pl
                    or tul
                    or ail
                    or cil
                    or rp
                )
                else system_prompt
            )
            _obs_end(prompt_span)
        # Same agent_turn lifecycle as UserTurnEnded call_turn (no LLM chat on intro).
        _prev_current_trace = _get(env, _ENV_KEY_CURRENT_TRACE)
        _set_env(env, _ENV_KEY_CURRENT_TRACE, root)
        if pl or tul or ail or cil:
            set_agent_prompt_labels_on_env(
                env,
                prompt_label=pl,
                tool_usage_label=tul,
                acknowledgement_instructions_label=ail,
                connector_instructions_label=cil,
            )
        if role_play_prompt_labels:
            set_role_play_prompt_labels_on_env(env, role_play_prompt_labels)
        try:
            start_agent_turn_span(
                env,
                agent_name=agent_name or "",
                prompt=system_prompt or "",
                prompt_label=pl,
                tool_usage_label=tul,
                acknowledgement_instructions_label=ail,
                connector_instructions_label=cil,
                trace_root=root,
                gen_start_ns=intro_start_ns if isinstance(intro_start_ns, int) else None,
            )
            finish_agent_turn_trace(
                env,
                agent_name or "",
                system_prompt or "",
                intro_text or "",
                None,
                prompt_label=pl,
                tool_usage_label=tul,
                acknowledgement_instructions_label=ail,
                connector_instructions_label=cil,
            )
        finally:
            if _prev_current_trace is None:
                _del_env(env, _ENV_KEY_CURRENT_TRACE)
            else:
                _set_env(env, _ENV_KEY_CURRENT_TRACE, _prev_current_trace)
        # ``duration_ms`` on a ``call_turn`` always represents user-perceived latency
        # (UserTurnEnded → first AgentSendText). The intro path has no preceding user
        # turn, so user-perceived latency is 0 ms by definition.
        trace_meta: dict[str, Any] = {"duration_ms": 0.0}
        intro_out = _call_turn_output_payload(
            intro_text,
            agent_name or "",
            env=env,
            global_memory=global_memory,
            module_memory=module_memory,
            duration_ms=0.0,
            conversation_history=_resolve_conversation_history_for_trace(
                env,
                conversation_history,
                response_fallback=intro_text,
            ),
        )
        if intro_out.get("conversation_history"):
            _set_env(env, _ENV_KEY_LATEST_CONVERSATION_HISTORY, intro_out["conversation_history"])
        input_agent = _normalize_trace_agent_name(agent_name)
        input_dict = _call_turn_input_payload("", input_agent, env=env)
        eval_meta = _apply_eval_context_to_call_turn(
            env,
            intro_out,
            input_dict=input_dict,
            user_input="",
            input_agent_name=input_agent,
            output_agent_name=input_agent,
        )
        trace_meta = _merge_eval_meta_into_trace_meta(trace_meta, eval_meta)
        _stage_call_turn_for_tts(
            env,
            root,
            output=intro_out,
            input_dict=input_dict,
            trace_meta=trace_meta,
            turn_ms=0.0,
            end_time_ns=intro_start_ns,
        )
        # Defer _obs_end(root) until AgentTurnEnded reconciliation (see
        # _ENV_KEY_LAST_TRACE_PENDING_END_NS). Pinning end_time to start_ns → 0 ms latency.
        _set_env(env, _ENV_KEY_LAST_TRACE_REF, root)
        _set_env(env, _ENV_KEY_LAST_TRACE_OUTPUT, dict(intro_out))
        _set_env(env, _ENV_KEY_LAST_TRACE_FIELDS, _snapshot_call_turn_fields_from_output(intro_out))
        _set_env(env, _ENV_KEY_CURRENT_AGENT_NAME, agent_name or "")
    except Exception:
        pass


def has_current_turn_trace(env: Any) -> bool:
    """Return True if a turn trace has already been started on this env (e.g. by connector when forwarding)."""
    return _get(env, _ENV_KEY_CURRENT_TRACE) is not None


def is_silence_timeout_trace_input(user_input: str | None) -> bool:
    """True when the open ``call_turn`` was started for a server silence nudge, not real user speech."""
    return (user_input or "").strip() == SILENCE_TIMEOUT_TRACE_INPUT


def _current_turn_trace_input(env: Any) -> str:
    return (_get(env, _ENV_KEY_TURN_USER_INPUT) or "").strip()


def _clear_current_turn_trace_state(env: Any) -> None:
    """Drop in-flight ``call_turn`` keys without promoting the trace to last-trace reconciliation."""
    for key in (
        _ENV_KEY_CURRENT_TRACE,
        _ENV_KEY_USER_TURN_ENDED_TS,
        _ENV_KEY_AGENT_TURN_STARTED_TS,
        _ENV_KEY_TURN_TRACE_START_NS,
        _ENV_KEY_TURN_USER_INPUT,
        _ENV_KEY_TURN_RECEIVING_AGENT_NAME,
        "agent_llm_stream_duration_ms",
        _ENV_KEY_AGENT_ACCUMULATED_USAGE,
        _ENV_KEY_AGENT_CHAT_INVOKED_THIS_TURN,
        _ENV_KEY_INPUT_GUARD_SPAN,
        _ENV_KEY_INPUT_GUARD_GEN_SPAN,
        _ENV_KEY_INPUT_GUARD_PROMPT_LABEL,
        _ENV_KEY_AGENT_TURN_GEN,
        _ENV_KEY_AGENT_TURN_ENDED_IN_STREAM,
    ):
        _del_env(env, key)


def _end_open_turn_child_spans_on_abandon(env: Any) -> None:
    """Best-effort close of nested spans when abandoning a preempted silence ``call_turn``."""
    gen = _get(env, _ENV_KEY_AGENT_TURN_GEN)
    if gen is not None:
        try:
            _obs_update(gen, output="[abandoned]")
            _obs_end(gen)
        except Exception:
            pass
    ig_gen = _get(env, _ENV_KEY_INPUT_GUARD_GEN_SPAN)
    if ig_gen is not None:
        try:
            _obs_update(ig_gen, output={"abandoned": True})
            _obs_end(ig_gen)
        except Exception:
            pass
    ig_span = _get(env, _ENV_KEY_INPUT_GUARD_SPAN)
    if ig_span is not None:
        try:
            _obs_update(ig_span, output={"abandoned": True})
            _obs_end(ig_span)
        except Exception:
            pass


def has_agent_started_speaking_for_current_turn(env: Any) -> bool:
    """True after the first ``AgentSendText`` for the open ``call_turn`` (agent delivery started)."""
    return _get(env, _ENV_KEY_AGENT_TURN_STARTED_TS) is not None


def _merge_consecutive_user_turn_text(stored: str, new: str) -> str:
    """Combine user text from back-to-back ``UserTurnEnded`` events before agent delivery."""
    stored = (stored or "").strip()
    new = (new or "").strip()
    if not stored:
        return new
    if not new:
        return stored
    if new == stored:
        return new
    stored_norm = _normalize_speech_text(stored)
    new_norm = _normalize_speech_text(new)
    if new_norm.startswith(stored_norm) or stored_norm in new_norm:
        return new
    if stored_norm.startswith(new_norm) or new_norm in stored_norm:
        return stored
    return f"{stored}\n\n{new}"


def merge_user_input_into_current_turn_trace(
    env: Any,
    additional_user_input: str,
    *,
    agent_name: str | None = None,
) -> bool:
    """
    Fold another ``UserTurnEnded`` into the open ``call_turn`` when the agent has not spoken yet.

    Cartesia may emit multiple user turns before the agent yields; evals should see one turn.
    """
    root = _get(env, _ENV_KEY_CURRENT_TRACE)
    if root is None:
        return False
    merged = _merge_consecutive_user_turn_text(
        _current_turn_trace_input(env),
        additional_user_input,
    )
    _set_env(env, _ENV_KEY_TURN_USER_INPUT, merged)
    _set_env(env, _ENV_KEY_USER_TURN_ENDED_TS, time.perf_counter())
    _del_env(env, _ENV_KEY_AGENT_TURN_STARTED_TS)
    name = (agent_name or _get(env, _ENV_KEY_TURN_RECEIVING_AGENT_NAME) or "").strip()
    if name:
        _set_env(env, _ENV_KEY_TURN_RECEIVING_AGENT_NAME, name)
    if agent_name:
        _set_env(env, _ENV_KEY_CURRENT_AGENT_NAME, agent_name)
    _sync_open_call_turn_input(env)
    _end_open_turn_child_spans_on_abandon(env)
    return True


def _discard_preempted_last_trace(env: Any) -> None:
    """
    Best-effort cleanup when an empty preempted trace was committed before merge logic ran.

    Ends the span quietly (no abandoned output) so evals do not show a second call_turn.
    """
    root = _get(env, _ENV_KEY_LAST_TRACE_REF)
    if root is None:
        return
    last_output = _get(env, _ENV_KEY_LAST_TRACE_OUTPUT)
    if isinstance(last_output, dict) and (last_output.get("response") or "").strip():
        return
    try:
        pending_end_ns = _get(env, _ENV_KEY_LAST_TRACE_PENDING_END_NS)
        _finalize_call_turn_span(root, pending_end_ns)
    except Exception:
        pass
    for key in (
        _ENV_KEY_LAST_TRACE_REF,
        _ENV_KEY_LAST_TRACE_OUTPUT,
        _ENV_KEY_LAST_TRACE_FIELDS,
        _ENV_KEY_LAST_TRACE_PENDING_END_NS,
    ):
        _del_env(env, key)


def _finalize_or_discard_pending_trace_before_new_turn(env: Any) -> None:
    """Close the prior deferred trace, or discard it when it was an empty preempted user turn."""
    last_output = _get(env, _ENV_KEY_LAST_TRACE_OUTPUT)
    if isinstance(last_output, dict) and not (last_output.get("response") or "").strip():
        _discard_preempted_last_trace(env)
        return
    end_pending_trace_safely(env)


def abandon_current_turn_trace(
    env: Any,
    *,
    reason: str = "preempted_by_user_turn",
) -> bool:
    """
    End the in-flight ``call_turn`` on env without TTS reconciliation.

    Used when a server silence nudge opened a trace but a real ``UserTurnEnded`` arrives
    before that synthetic turn finishes, so the next trace can record actual user text.
    """
    root = _get(env, _ENV_KEY_CURRENT_TRACE)
    if root is None:
        return False
    stored_input = _current_turn_trace_input(env)
    agent_name = (_get(env, _ENV_KEY_CURRENT_AGENT_NAME) or "").strip()
    _end_open_turn_child_spans_on_abandon(env)
    try:
        _apply_trace_correlating_attributes(
            root,
            env,
            trace_name="call_turn",
            metadata={"abandon_reason": reason, "trace_input": stored_input},
        )
        _obs_update(root, 
            output={
                "response": "",
                "agent_name": agent_name,
                "abandoned": True,
                "abandon_reason": reason,
                "trace_input": stored_input,
            },
        )
        _obs_end(root)
    except Exception:
        pass
    _clear_current_turn_trace_state(env)
    return True


def ensure_turn_trace_for_user_input(
    env: Any,
    user_input: str,
    agent_name: str | None = None,
) -> None:
    """
    Start a ``call_turn`` for a real user turn, or keep an existing non-silence trace.

    When a silence nudge already opened a trace with :data:`SILENCE_TIMEOUT_TRACE_INPUT`
    but the candidate spoke before that synthetic turn finished, abandon the silence trace
    and start a new one with the actual user message.
    """
    if has_current_turn_trace(env) and is_silence_timeout_trace_input(_current_turn_trace_input(env)):
        abandon_current_turn_trace(env, reason="preempted_by_user_turn")
    elif has_current_turn_trace(env):
        if not has_agent_started_speaking_for_current_turn(env) and (user_input or "").strip():
            merge_user_input_into_current_turn_trace(env, user_input, agent_name=agent_name)
        return
    start_turn_trace(env, user_input, agent_name=agent_name)


def has_committed_call_turn(env: Any) -> bool:
    """Return True if at least one call_turn trace has been fully committed (end_turn_trace called)."""
    return bool(_get(env, _ENV_KEY_HAS_COMMITTED_CALL_TURN))


def _normalize_speech_text(text: str) -> str:
    """Collapse whitespace for comparing TTS-confirmed text vs streamed ``AgentSendText``."""
    return "".join(ch for ch in (text or "") if not ch.isspace())


def _agent_text_parts_since_last_turn_started(history: Any) -> list[str]:
    """``AgentTextSent`` chunks for the latest agent turn from processed ``event.history``."""
    try:
        from line.events import AgentTextSent, AgentTurnEnded, AgentTurnStarted
    except ImportError:
        return []
    if not history:
        return []
    start_idx = -1
    for idx in range(len(history) - 1, -1, -1):
        if isinstance(history[idx], AgentTurnStarted):
            start_idx = idx
            break
    if start_idx < 0:
        return []
    parts: list[str] = []
    for ev in history[start_idx + 1 :]:
        if isinstance(ev, AgentTurnEnded):
            break
        if isinstance(ev, AgentTextSent):
            txt = getattr(ev, "content", "") or ""
            if txt:
                parts.append(txt)
    return parts


def _agent_text_parts_since_last_user_turn_ended(history: Any) -> list[str]:
    """``AgentTextSent`` chunks after the most recent ``UserTurnEnded`` (fallback when no ``AgentTurnStarted`` yet)."""
    try:
        from line.events import AgentTextSent, UserTurnEnded
    except ImportError:
        return []
    if not history:
        return []
    start_idx = -1
    for idx in range(len(history) - 1, -1, -1):
        if isinstance(history[idx], UserTurnEnded):
            start_idx = idx
            break
    if start_idx < 0:
        return []
    parts: list[str] = []
    for ev in history[start_idx + 1 :]:
        if isinstance(ev, AgentTextSent):
            txt = getattr(ev, "content", "") or ""
            if txt:
                parts.append(txt)
    return parts


def _agent_text_from_event_history(event: Any) -> str:
    """Concatenate TTS-confirmed agent text from a harness event's ``history``."""
    history = getattr(event, "history", None) or []
    parts = _agent_text_parts_since_last_turn_started(history)
    if not parts:
        parts = _agent_text_parts_since_last_user_turn_ended(history)
    return join_speech_chunks(parts) if parts else ""


def _best_effort_agent_response_on_call_end(env: Any, event: Any | None) -> str:
    """
    Infer agent response text when the call ends with an in-flight ``call_turn``.

    Prefers TTS-confirmed ``AgentTextSent`` from ``CallEnded.history``, then any
    partial output on the open ``agent_turn`` generation span.
    """
    if event is not None:
        from_history = _agent_text_from_event_history(event)
        if from_history:
            return from_history
    gen = _get(env, _ENV_KEY_AGENT_TURN_GEN)
    if gen is not None:
        for attr in ("output", "_output"):
            val = getattr(gen, attr, None)
            if isinstance(val, str) and val.strip():
                return val.strip()
    return ""


def _end_open_turn_child_spans_on_call_end(env: Any, response_text: str) -> None:
    """Close nested spans on an in-flight turn when the call ends abruptly."""
    gen = _get(env, _ENV_KEY_AGENT_TURN_GEN)
    if gen is not None:
        try:
            out = _call_turn_response_for_langfuse(response_text, use_call_ended_sentinel=True)
            _obs_update(gen, output=out)
            _obs_end(gen)
        except Exception:
            pass
        _del_env(env, _ENV_KEY_AGENT_TURN_GEN)
    ig_gen = _get(env, _ENV_KEY_INPUT_GUARD_GEN_SPAN)
    if ig_gen is not None:
        try:
            _obs_end(ig_gen)
        except Exception:
            pass
        _del_env(env, _ENV_KEY_INPUT_GUARD_GEN_SPAN)
    ig_span = _get(env, _ENV_KEY_INPUT_GUARD_SPAN)
    if ig_span is not None:
        try:
            _obs_end(ig_span)
        except Exception:
            pass
        _del_env(env, _ENV_KEY_INPUT_GUARD_SPAN)


def commit_inflight_turn_trace_on_call_end(env: Any, event: Any | None = None) -> bool:
    """
    Commit an open ``call_turn`` (``end_turn_trace`` never ran) when the call ends.

    Typical when the user manually hangs up while the agent is still streaming or
    after speech started but before ``AgentTurnEnded`` reconciliation.
    """
    if not has_current_turn_trace(env):
        return False
    response = _best_effort_agent_response_on_call_end(env, event)
    use_sentinel = bool(_get(env, _ENV_KEY_END_CALL_THIS_TURN)) or not (response or "").strip()
    response = _call_turn_response_for_langfuse(response, use_call_ended_sentinel=use_sentinel)
    agent_name = (_get(env, _ENV_KEY_CURRENT_AGENT_NAME) or "").strip() or None
    _end_open_turn_child_spans_on_call_end(env, response)
    agent_started = _get(env, _ENV_KEY_AGENT_TURN_STARTED_TS) is not None
    interrupted = agent_started or bool((response or "").strip())
    end_turn_trace(
        env,
        response=response,
        agent_name=agent_name,
        interrupted=interrupted,
        conversation_history=conversation_history_from_agent(event, None) if event is not None else None,
    )
    return True


def _extract_tts_delivered_raw(event: Any) -> str:
    """Compact TTS-confirmed text from ``AgentTurnEnded.content`` (whitespace often stripped)."""
    try:
        from line.events import AgentTextSent, AgentTurnEnded
    except ImportError:
        return ""
    if not isinstance(event, AgentTurnEnded):
        return ""
    parts: list[str] = []
    for c in getattr(event, "content", None) or []:
        if isinstance(c, AgentTextSent):
            txt = getattr(c, "content", "") or ""
            if txt:
                parts.append(txt)
    return join_speech_chunks(parts)


def _finalize_call_turn_span(root: Any, pending_end_ns: int | float | None) -> None:
    """End a ``call_turn`` using the stashed perceived-latency ``end_time_ns`` (Langfuse parity)."""
    if root is None:
        return
    try:
        if pending_end_ns is not None:
            end_sec = _pending_end_sec_from_ns(pending_end_ns)
            if end_sec is not None:
                _obs_end(root, end_time=end_sec)
            else:
                _obs_end(root, end_time=float(pending_end_ns))
        else:
            _obs_end(root)
    except Exception:
        pass


def _stage_call_turn_for_tts(
    env: Any,
    root: Any,
    *,
    output: dict[str, Any],
    input_dict: dict[str, Any] | None = None,
    trace_meta: dict[str, Any] | None = None,
    turn_ms: float | None = None,
    end_time_ns: int | None = None,
    extra_tags: list[str] | None = None,
) -> None:
    """Write ``call_turn`` I/O and defer ``.end()`` until TTS reconciliation (Langfuse pattern)."""
    if trace_meta:
        _obs_update(root, metadata=trace_meta, env=env)
    if extra_tags:
        _apply_trace_correlating_attributes(
            root,
            env,
            trace_name="call_turn",
            extra_tags=extra_tags,
        )
    metrics: dict[str, float] | None = None
    if turn_ms is not None:
        metrics = {"duration": float(turn_ms) / 1000.0}
    # Do not roll LLM token/cost onto ``call_turn`` (Langfuse keeps usage on generation children only).
    # Summing ``estimated_cost`` across the trace tree otherwise ~doubles vs Langfuse.
    if input_dict is not None:
        _obs_update(
            root,
            input=input_dict,
            output=output,
            metadata=trace_meta,
            metrics=metrics or None,
            env=env,
        )
    else:
        _obs_update(root, output=output, metadata=trace_meta, metrics=metrics or None, env=env)
    _set_env(env, _ENV_KEY_LAST_TRACE_PENDING_END_NS, end_time_ns)


def end_pending_trace_safely(
    env: Any,
    *,
    delivered_text: str | None = None,
    on_call_end: bool = False,
) -> None:
    """Finalize the last ``call_turn`` when TTS reconciliation or call teardown was missed.

    Used as a fallback by :func:`start_turn_trace` (next turn started without an
    ``AgentTurnEnded`` arriving) and the ``CallEnded`` path (call torn down mid-turn).

    When *delivered_text* is provided (e.g. from ``CallEnded.history``), runs the same
    reconciliation as :func:`reconcile_last_trace_with_tts_delivery` so ``response``
    reflects TTS-confirmed audio rather than an empty or stale streamed value.

    When *on_call_end* is true and no TTS was confirmed for the turn, drops LLM-only
    ``response`` text (never reached audio) and uses :data:`CALL_ENDED_RESPONSE` when empty.

    Idempotent via the ``_tts_finalized`` flag on ``_ENV_KEY_LAST_TRACE_OUTPUT``.
    """
    root = _get(env, _ENV_KEY_LAST_TRACE_REF)
    last_output = _get(env, _ENV_KEY_LAST_TRACE_OUTPUT)
    if root is None:
        return
    if isinstance(last_output, dict) and last_output.get("_tts_finalized"):
        return
    delivered = (delivered_text or "").strip()
    if delivered:
        reconcile_last_trace_with_tts_delivery(env, delivered)
        return
    pending_end_ns = _get(env, _ENV_KEY_LAST_TRACE_PENDING_END_NS)
    fields = _get(env, _ENV_KEY_LAST_TRACE_FIELDS)
    fields_dict = fields if isinstance(fields, dict) else {}
    merged: dict[str, Any] | None = None
    try:
        _apply_trace_correlating_attributes(root, env, trace_name="call_turn")
        if isinstance(last_output, dict):
            streamed = (last_output.get("response") or "").strip()
            if on_call_end and streamed:
                # Call ended before AgentTurnEnded: LLM may have streamed text that TTS never played.
                final_response = ""
                truncated = True
            else:
                final_response = streamed
                truncated = bool(last_output.get("interrupted"))
            if on_call_end:
                final_response = _call_turn_response_for_langfuse(
                    final_response,
                    use_call_ended_sentinel=True,
                )
            merged = _merge_call_turn_output_for_langfuse(
                last_output,
                fields_dict,
                response=final_response,
                streamed=streamed,
                truncated=truncated,
            )
            _refresh_eval_context_after_output_merge(merged, final_response)
            _obs_update(root, output=merged)
        _finalize_call_turn_span(root, pending_end_ns)
    except Exception:
        pass
    if isinstance(last_output, dict):
        stored = dict(merged) if isinstance(merged, dict) else dict(last_output)
        stored["_tts_finalized"] = True
        _set_env(env, _ENV_KEY_LAST_TRACE_OUTPUT, stored)
    _del_env(env, _ENV_KEY_LAST_TRACE_PENDING_END_NS)


def _apply_call_ended_sentinel_to_last_trace(env: Any) -> None:
    """If the last committed ``call_turn`` has no agent response, set ``<call_ended>``."""
    root = _get(env, _ENV_KEY_LAST_TRACE_REF)
    last_output = _get(env, _ENV_KEY_LAST_TRACE_OUTPUT)
    if root is None or not isinstance(last_output, dict):
        return
    resp = (last_output.get("response") or "").strip()
    if resp:
        return
    merged = dict(last_output)
    merged["response"] = CALL_ENDED_RESPONSE
    try:
        _obs_update(root, output=merged)
    except Exception:
        return
    _set_env(env, _ENV_KEY_LAST_TRACE_OUTPUT, merged)


def finalize_traces_on_call_end(env: Any, event: Any | None = None) -> None:
    """
    Close all Langfuse observations when a call ends (manual hangup, remote disconnect).

    1. Commit any in-flight ``call_turn`` still on ``_ENV_KEY_CURRENT_TRACE``.
    2. Reconcile the last committed turn with TTS text from ``CallEnded.history`` when present.
    3. End any trace still awaiting ``AgentTurnEnded`` (deferred ``_obs_end(root)``).
    4. Discard a dangling connector-intro root if paraphrase never finished.
    """
    commit_inflight_turn_trace_on_call_end(env, event)
    delivered = extract_agent_text_from_call_end_history(event) if event is not None else None
    end_pending_trace_safely(env, delivered_text=delivered, on_call_end=True)
    _apply_call_ended_sentinel_to_last_trace(env)
    _del_env(env, _ENV_KEY_END_CALL_THIS_TURN)
    if _get(env, _ENV_KEY_AGENT_INTRO_OPEN_ROOT) is not None:
        abandon_open_agent_intro_trace(env)


def reconcile_last_trace_with_tts_delivery(
    env: Any,
    delivered_text: str,
) -> bool:
    """
    Align the most recent speech-bearing trace's ``response`` field with what TTS
    actually delivered (Cartesia's ``AgentTurnEnded.content``) and finalize it.

    The Line SDK exposes two distinct text streams: ``AgentSendText`` (output the
    agent yields → goes to TTS queue) and ``AgentTextSent`` (history confirmation
    that the audio reached the user). When the user barges in, the LLM may already
    have streamed all chunks (so the agent's output stream finished cleanly) while
    TTS only played a subset. The trace is initially committed with the full LLM
    stream by :func:`end_turn_trace` (or one of the speech-bearing ``log_*_trace``
    helpers), but its underlying span's ``.end()`` is **deferred** (same as Langfuse:
    post-end attribute updates must not drop the TTS-delivered response). This function
    rewrites ``output.response`` to match what the user heard, then ends the span using
    the originally-computed ``end_time_ns`` so latency still matches user-perceived delay
    (UserTurnEnded → first AgentSendText).

    Idempotent (``_tts_finalized`` flag prevents double-end). No-op when:

    * no last-trace ref is on env (``_ENV_KEY_LAST_TRACE_REF`` empty);
    * the trace was already finalized.

    On truncation (``len(delivered) < len(streamed)``) marks the trace as
    interrupted in both ``output`` and ``metadata`` and adds the ``interrupted``
    + ``tts_truncated`` tags so evals can filter on what the user actually heard.
    The original LLM-streamed text is preserved as ``llm_streamed_response`` for
    forensic comparison (intent vs. delivery). When the trace was already marked
    ``interrupted=True`` upstream (e.g. by the ``CancelledError`` path), that flag
    is preserved even if delivery happens to equal the streamed text.

    Returns True if the trace's response was updated.
    """
    root = _get(env, _ENV_KEY_LAST_TRACE_REF)
    last_output = _get(env, _ENV_KEY_LAST_TRACE_OUTPUT)
    if root is None or not isinstance(last_output, dict):
        return False
    if last_output.get("_tts_finalized"):
        return False
    delivered = (delivered_text or "").strip()
    streamed = (last_output.get("response") or "").strip()
    if delivered and streamed:
        delivered = align_delivered_spacing(delivered, streamed)
    truncated = bool(streamed) and len(delivered) < len(streamed)
    response_changed = delivered != streamed
    fields = _get(env, _ENV_KEY_LAST_TRACE_FIELDS)
    fields_dict = fields if isinstance(fields, dict) else {}
    new_output = _merge_call_turn_output_for_langfuse(
        last_output,
        fields_dict,
        response=delivered,
        streamed=streamed,
        truncated=truncated,
    )
    _refresh_eval_context_after_output_merge(new_output, delivered)
    meta: dict[str, Any] = {
        "tts_delivered_chars": len(delivered),
        "llm_streamed_chars": len(streamed),
    }
    if truncated:
        meta["interrupted"] = True
        meta["tts_truncated"] = True
    try:
        _apply_trace_correlating_attributes(root, env, trace_name="call_turn")
        _obs_update(root, output=new_output, metadata=meta)
        pending_end_ns = _get(env, _ENV_KEY_LAST_TRACE_PENDING_END_NS)
        _finalize_call_turn_span(root, pending_end_ns)
    except Exception:
        return False
    new_output["_tts_finalized"] = True
    _set_env(env, _ENV_KEY_LAST_TRACE_OUTPUT, new_output)
    _del_env(env, _ENV_KEY_LAST_TRACE_PENDING_END_NS)
    return response_changed


def append_text_to_last_trace(env: Any, additional_text: str, *, separator: str = "\n\n") -> bool:
    """Append *additional_text* to the ``response`` field of the last committed call_turn trace.

    Used when a nested connector fires a separate ``CallStarted`` event (e.g. role-play opener)
    whose text should belong to the preceding call_turn rather than creating a new empty-input trace.

    Returns True if the update was applied, False if no last trace was found.
    """
    root = _get(env, _ENV_KEY_LAST_TRACE_REF)
    last_output = _get(env, _ENV_KEY_LAST_TRACE_OUTPUT)
    if root is None or last_output is None:
        return False
    try:
        new_response = (last_output.get("response") or "").rstrip() + separator + (additional_text or "").strip()
        new_output = {**last_output, "response": new_response}
        _obs_update(root, output=new_output)
        _set_env(env, _ENV_KEY_LAST_TRACE_OUTPUT, new_output)
        return True
    except Exception:
        return False


def start_turn_trace(env: Any, user_input: str, agent_name: str | None = None) -> None:
    """
    Start a new trace for this user turn (one trace per turn).
    Records UserTurnEnded timestamp for trace-level latency (time until AgentTurnStarted).
    Trace input = user message + agent_name. Session is taken from env['session_id'].
    Attaches Cartesia call metadata (from env) to the trace when available.

    If a previous turn produced no agent response (interrupted before speaking), its user
    input is stored as ``_ENV_KEY_PENDING_USER_INPUT`` and prepended here so consecutive
    user turns are surfaced as a single combined input.
    """
    logger = _get_logger()
    if not logger:
        return
    session_id = _get_session_id(env)
    if not session_id:
        return
    # Intro / prior agent speech sets this; must reset so preempted user turns merge.
    _del_env(env, _ENV_KEY_AGENT_TURN_STARTED_TS)
    _del_env(env, _ENV_KEY_END_CALL_THIS_TURN)
    _del_env(env, _ENV_KEY_AGENT_ACCUMULATED_USAGE)
    _del_env(env, _ENV_KEY_AGENT_CHAT_INVOKED_THIS_TURN)
    _del_env(env, "agent_llm_stream_duration_ms")
    _del_env(env, _ENV_KEY_AGENT_TURN_GEN)
    _del_env(env, _ENV_KEY_AGENT_TURN_ENDED_IN_STREAM)
    # Defensive: if the previous turn's trace is still awaiting AgentTurnEnded
    # reconciliation when a new turn begins, finalize it first so it doesn't
    # leak open across turns. Empty preempted traces are discarded instead.
    _finalize_or_discard_pending_trace_before_new_turn(env)
    try:
        # Prepend any accumulated user input from zero-response interrupted turns.
        pending = _get(env, _ENV_KEY_PENDING_USER_INPUT)
        if pending:
            user_input = f"{pending}\n{user_input}"
            _del_env(env, _ENV_KEY_PENDING_USER_INPUT)
        stash_conversation_history_before_for_turn(
            env, _conversation_history_for_trace_output(env) or ""
        )
        # Store for retrieval by end_turn_trace when deciding to carry forward.
        _set_env(env, _ENV_KEY_TURN_USER_INPUT, user_input)
        normalized_agent_name = _normalize_trace_agent_name(agent_name)
        receiving = normalized_agent_name
        if receiving:
            _set_env(env, _ENV_KEY_TURN_RECEIVING_AGENT_NAME, receiving)

        user_turn_ended_ts = time.perf_counter()
        turn_trace_start_ns = time.time_ns()
        root = _start_root_call_turn(
            logger,
            env,
            name="call_turn",
            input=_call_turn_input_payload(user_input, normalized_agent_name, env=env),
            as_type="task",
        )
        if root is None:
            return
        _apply_trace_correlating_attributes(root, env, trace_name="call_turn")
        if hasattr(env, "__setitem__"):
            env[_ENV_KEY_CURRENT_TRACE] = root
            env[_ENV_KEY_USER_TURN_ENDED_TS] = user_turn_ended_ts
            env[_ENV_KEY_TURN_TRACE_START_NS] = turn_trace_start_ns
        else:
            setattr(env, _ENV_KEY_CURRENT_TRACE, root)
            setattr(env, _ENV_KEY_USER_TURN_ENDED_TS, user_turn_ended_ts)
            setattr(env, _ENV_KEY_TURN_TRACE_START_NS, turn_trace_start_ns)
    except Exception:
        pass


def record_agent_turn_started(env: Any) -> bool:
    """
    Record the AgentTurnStarted timestamp (first agent output yielded).
    Call once when yielding the first agent speech chunk (e.g. first AgentSendText).
    Used with _ENV_KEY_USER_TURN_ENDED_TS to compute trace-level latency at end_turn_trace.

    Returns True if this call newly set the timestamp (first agent speech for this env state).
    Only applies while a ``call_turn`` is open (ignores stale timestamps from intro / prior turns).
    """
    if _get(env, _ENV_KEY_CURRENT_TRACE) is None:
        return False
    if _get(env, _ENV_KEY_AGENT_TURN_STARTED_TS) is not None:
        return False
    try:
        ts = time.perf_counter()
        if hasattr(env, "__setitem__"):
            env[_ENV_KEY_AGENT_TURN_STARTED_TS] = ts
        else:
            setattr(env, _ENV_KEY_AGENT_TURN_STARTED_TS, ts)
        return True
    except Exception:
        return False


def start_input_guard_span(
    env: Any,
    user_text: str = "",
    agent_name: str = "",
    *,
    prompt_label: str | None = None,
) -> None:
    """Start input_guard and input_guard_generation spans before the LLM call.
    Call this before classify_candidate_input_llm so the generation span's start time
    is recorded; then call end_input_guard_span after the call. This ensures the
    dashboard shows the correct Latency at the top (from span duration), not only in metadata.
    """
    root = _get(env, _ENV_KEY_CURRENT_TRACE)
    if root is None:
        return
    try:
        input_guard_span = _obs_start_under_call_turn(
            env,
            root,
            name="input_guard",
            input={
                "user_text": (user_text or "")[:500],
                "agent_name": agent_name or "",
            },
            as_type="span",
        )
        if input_guard_span is None:
            return
        if prompt_label:
            _set_env(env, _ENV_KEY_INPUT_GUARD_PROMPT_LABEL, prompt_label)
        gen = _obs_start_under_call_turn(
            env,
            input_guard_span,
            name="input_guard_generation",
            input=_with_prompt_labels({"prompt": ""}, prompt_label=prompt_label),
            as_type="generation",
        )
        if hasattr(env, "__setitem__"):
            env[_ENV_KEY_INPUT_GUARD_SPAN] = input_guard_span
            env[_ENV_KEY_INPUT_GUARD_GEN_SPAN] = gen
        else:
            setattr(env, _ENV_KEY_INPUT_GUARD_SPAN, input_guard_span)
            setattr(env, _ENV_KEY_INPUT_GUARD_GEN_SPAN, gen)
    except Exception:
        pass


def end_input_guard_span(
    env: Any,
    prompt_text: str,
    classification_result: dict[str, Any],
    user_text: str = "",
    agent_name: str = "",
    llm_usage: LLMUsageDict | None = None,
    *,
    prompt_label: str | None = None,
) -> None:
    """End the input_guard and input_guard_generation spans started by start_input_guard_span.
    Updates the generation span with output, usage, and cost; then ends both spans.
    The generation span was started before the LLM call, so its duration (and thus the
    dashboard Latency at the top) reflects the actual call latency.
    """
    input_guard_span = _get(env, _ENV_KEY_INPUT_GUARD_SPAN)
    gen = _get(env, _ENV_KEY_INPUT_GUARD_GEN_SPAN)
    if not input_guard_span or not gen:
        return
    ig_label = prompt_label
    if not ig_label:
        stored = _get(env, _ENV_KEY_INPUT_GUARD_PROMPT_LABEL)
        ig_label = stored if isinstance(stored, str) and stored.strip() else None
    try:
        md = _get(env, _ENV_KEY_GUARD_PROMPT_MD)
        if isinstance(md, str) and md.strip():
            try:
                _obs_update(gen, 
                    input=_with_prompt_labels({"prompt": md.strip()}, prompt_label=ig_label)
                )
            except Exception:
                pass
        elif prompt_text and isinstance(prompt_text, str) and prompt_text.strip():
            try:
                _obs_update(gen, 
                    input=_with_prompt_labels(
                        {"prompt": prompt_text.strip()},
                        prompt_label=ig_label,
                    )
                )
            except Exception:
                pass
        try:
            pop = getattr(env, "pop", None)
            if callable(pop):
                pop(_ENV_KEY_GUARD_PROMPT_MD, None)
            elif hasattr(env, _ENV_KEY_GUARD_PROMPT_MD):
                delattr(env, _ENV_KEY_GUARD_PROMPT_MD)
        except Exception:
            pass
        usage_details, cost_details = _usage_to_langfuse_details(llm_usage) if llm_usage else (None, None)
        _obs_update(gen, 
            output=classification_result,
            model=llm_usage.get("model") if llm_usage and isinstance(llm_usage.get("model"), str) else None,
            usage_details=usage_details,
            cost_details=cost_details,
        )
        dm = _duration_ms_from_usage(llm_usage)
        if dm is not None:
            try:
                _obs_update(gen, metadata={"duration_ms": float(dm)})
            except (TypeError, ValueError):
                pass
        _obs_end(gen)
        out = dict(classification_result) if isinstance(classification_result, dict) else {"classification_result": classification_result}
        if prompt_text and isinstance(prompt_text, str) and prompt_text.strip():
            out["prompt"] = prompt_text.strip()
        if ig_label:
            out["prompt_label"] = ig_label
        ig_meta: dict[str, Any] = {}
        if dm is not None:
            try:
                ig_meta["duration_ms"] = round(float(dm), 2)
            except (TypeError, ValueError):
                pass
        if ig_meta:
            _obs_update(input_guard_span, output=out, metadata=ig_meta)
        else:
            _obs_update(input_guard_span, output=out)
        _obs_end(input_guard_span)
        for key in (
            _ENV_KEY_INPUT_GUARD_GEN_SPAN,
            _ENV_KEY_INPUT_GUARD_SPAN,
            _ENV_KEY_INPUT_GUARD_PROMPT_LABEL,
        ):
            if hasattr(env, "__delitem__"):
                try:
                    del env[key]
                except KeyError:
                    pass
            else:
                try:
                    delattr(env, key)
                except AttributeError:
                    pass
    except Exception:
        pass


def mark_agent_chat_invoked_this_turn(env: Any) -> None:
    """Record that Line ``_llm.chat()`` ran for the current ``call_turn`` (stream wrapper enter)."""
    if env is None:
        return
    try:
        _set_env(env, _ENV_KEY_AGENT_CHAT_INVOKED_THIS_TURN, True)
    except Exception:
        pass


def is_agent_chat_invoked_this_turn(env: Any) -> bool:
    """True when a patched chat stream started on env during the open ``call_turn``."""
    return _get(env, _ENV_KEY_AGENT_CHAT_INVOKED_THIS_TURN) is True


def sanitize_agent_turn_llm_usage(
    env: Any, llm_usage: LLMUsageDict | None
) -> LLMUsageDict | None:
    """Drop usage/cost for turns with no runtime agent ``chat()`` (static speech, stale state)."""
    if not llm_usage or not isinstance(llm_usage, dict):
        return None
    if not is_agent_chat_invoked_this_turn(env):
        return None
    has_usage = (
        llm_usage.get("input_tokens") is not None
        or llm_usage.get("output_tokens") is not None
        or llm_usage.get("cost") is not None
    )
    if not has_usage:
        return None
    return llm_usage


def has_agent_turn_span(env: Any) -> bool:
    """Return True if start_agent_turn_span was called and the span has not been ended yet."""
    return _get(env, _ENV_KEY_AGENT_TURN_GEN) is not None


def start_agent_turn_span(
    env: Any,
    agent_name: str = "",
    prompt: str = "",
    *,
    prompt_label: str | None = None,
    tool_usage_label: str | None = None,
    acknowledgement_instructions_label: str | None = None,
    connector_instructions_label: str | None = None,
    trace_root: Any | None = None,
    gen_start_ns: int | None = None,
) -> None:
    """Start the agent_turn generation span before the LLM stream runs.
    Call from the stream wrapper __aenter__ so the span duration = actual LLM latency.
    Then call end_agent_turn_span after the turn (with output and llm_usage).

    Idempotent: when ``_UsageCaptureStreamWrapper.__aenter__`` re-enters during the
    same turn (e.g. loopback tool flow where the agent calls ``_llm.chat()`` again
    after a tool result), keep the first span open so its duration covers the full
    turn (chat #1 + tool dispatch + chat #2). Creating a new span here would orphan
    the first one and the replacement would end with near-zero duration when the
    final chat completes quickly, hiding both latency and token usage in Langfuse.

    ``trace_root`` / ``gen_start_ns`` support intro ``call_turn`` logging where the root
    is not stored on ``_ENV_KEY_CURRENT_TRACE`` until reconciliation.
    """
    if has_agent_turn_span(env):
        return
    root = _resolve_trace_root(env, trace_root)
    if not root:
        return
    pl, tul, ail, cil, rp = _resolve_prompt_labels_for_span(
        env,
        prompt_label=prompt_label,
        tool_usage_label=tool_usage_label,
        acknowledgement_instructions_label=acknowledgement_instructions_label,
        connector_instructions_label=connector_instructions_label,
    )
    if pl or tul or ail or cil:
        set_agent_prompt_labels_on_env(
            env,
            prompt_label=pl,
            tool_usage_label=tul,
            acknowledgement_instructions_label=ail,
            connector_instructions_label=cil,
        )
    user_message = (_get(env, _ENV_KEY_TURN_USER_INPUT) or "").strip()
    try:
        gen = _obs_start_under_call_turn(
            env,
            root,
            name="agent_turn",
            input=_with_prompt_labels(
                {
                    "agent_name": agent_name or "",
                    "system_prompt": (prompt or "")[:120000],
                    "prompt": (prompt or "")[:120000],
                },
                prompt_label=pl,
                tool_usage_label=tul,
                acknowledgement_instructions_label=ail,
                connector_instructions_label=cil,
                role_play_prompt_labels=rp,
                env=env,
            ),
            as_type="generation",
        )
        if gen is None:
            return
        try:
            setattr(
                gen,
                _BT_AGENT_GEN_START_NS_ATTR,
                gen_start_ns if isinstance(gen_start_ns, int) else time.time_ns(),
            )
        except Exception:
            pass
        if hasattr(env, "__setitem__"):
            env[_ENV_KEY_AGENT_TURN_GEN] = gen
        else:
            setattr(env, _ENV_KEY_AGENT_TURN_GEN, gen)
    except Exception:
        pass


def end_agent_turn_span(
    env: Any,
    agent_name: str,
    prompt_text: str,
    output_text: str,
    llm_usage: LLMUsageDict | None = None,
) -> None:
    """End the agent_turn generation span started by start_agent_turn_span.
    ``duration_ms`` in metadata is the main LLM stream duration (``agent_llm_stream_duration_ms`` on env), else from ``llm_usage``.
    """
    gen = _get(env, _ENV_KEY_AGENT_TURN_GEN)
    if not gen:
        return
    try:
        usage_details, cost_details = _usage_to_langfuse_details(llm_usage) if llm_usage else (None, None)
        try:
            from src.llm_usage_capture import get_agent_llm_stream_duration_ms as _stream_ms

            stream_ms = _stream_ms(env)
        except Exception:
            stream_ms = None
        dm = stream_ms if stream_ms is not None else _duration_ms_from_usage(llm_usage)
        if dm is None and not is_agent_chat_invoked_this_turn(env):
            dm = 0.0
        llm_metrics = _usage_to_metrics(usage_details, cost_details, llm_duration_ms=dm)
        _obs_update(
            gen,
            output={"agent_response": (output_text or ""), "text": (output_text or "")},
            model=llm_usage.get("model") if llm_usage and isinstance(llm_usage.get("model"), str) else None,
            usage_details=usage_details,
            cost_details=cost_details,
            metrics=llm_metrics,
            metadata={"duration_ms": float(dm)} if dm is not None else None,
        )
        gen_start = getattr(gen, _BT_AGENT_GEN_START_NS_ATTR, None)
        end_sec = _end_time_sec_from_start_and_duration_ms(
            gen_start if isinstance(gen_start, int) else None, dm
        )
        if end_sec is not None:
            _obs_end(gen, end_time=end_sec)
        else:
            _obs_end(gen)
        for key in (_ENV_KEY_AGENT_TURN_GEN,):
            if hasattr(env, "__delitem__"):
                try:
                    del env[key]
                except KeyError:
                    pass
            else:
                try:
                    delattr(env, key)
                except AttributeError:
                    pass
    except Exception:
        pass


def mark_agent_turn_ended_in_stream(env: Any) -> None:
    """Mark that the stream wrapper ended the agent_turn span so guarded_agent skips add_agent_generation_span."""
    try:
        if hasattr(env, "__setitem__"):
            env[_ENV_KEY_AGENT_TURN_ENDED_IN_STREAM] = True
        else:
            setattr(env, _ENV_KEY_AGENT_TURN_ENDED_IN_STREAM, True)
    except Exception:
        pass


def pop_agent_turn_ended_in_stream(env: Any) -> bool:
    """Return True if the stream wrapper ended the span, and clear the flag."""
    try:
        val = _get(env, _ENV_KEY_AGENT_TURN_ENDED_IN_STREAM)
        for key in (_ENV_KEY_AGENT_TURN_ENDED_IN_STREAM,):
            if hasattr(env, "__delitem__"):
                try:
                    del env[key]
                except KeyError:
                    pass
            else:
                try:
                    delattr(env, key)
                except AttributeError:
                    pass
        return val is True
    except Exception:
        return False


def clear_langfuse_env_from_agent(agent: Any) -> None:
    """No-op for Braintrust (drop-in compat with :mod:`langfuse_tracing`)."""
    _ = agent
    return


def finish_agent_turn_trace(
    env: Any,
    agent_name: str,
    prompt_text: str,
    output_text: str,
    llm_usage: LLMUsageDict | None,
    *,
    prompt_label: str | None = None,
    tool_usage_label: str | None = None,
    acknowledgement_instructions_label: str | None = None,
    connector_instructions_label: str | None = None,
) -> None:
    """End the agent_turn span if the stream wrapper started it; otherwise add a single generation span.
    When the stream already ended the span (correct duration), skip add_agent_generation_span to avoid duplicates.
    """
    pl, tul, ail, cil, rp = _resolve_prompt_labels_for_span(
        env,
        prompt_label=prompt_label,
        tool_usage_label=tool_usage_label,
        acknowledgement_instructions_label=acknowledgement_instructions_label,
        connector_instructions_label=connector_instructions_label,
    )
    had_span = has_agent_turn_span(env)
    try:
        from src.llm_usage_capture import _usage_debug_log

        _usage_debug_log(
            "finish_agent_turn_trace",
            had_span=had_span,
            llm_usage=llm_usage,
            agent_name=agent_name or "",
        )
    except Exception:
        pass
    llm_usage = sanitize_agent_turn_llm_usage(env, llm_usage)
    end_agent_turn_span(
        env,
        agent_name=agent_name,
        prompt_text=prompt_text,
        output_text=output_text,
        llm_usage=llm_usage,
    )
    ended_in_stream = pop_agent_turn_ended_in_stream(env)
    if not had_span and not ended_in_stream:
        add_agent_generation_span(
            env,
            agent_name=agent_name,
            prompt_text=prompt_text,
            output_text=output_text,
            llm_usage=llm_usage,
            prompt_label=pl,
            tool_usage_label=tul,
            acknowledgement_instructions_label=ail,
            connector_instructions_label=cil,
        )
    clear_agent_prompt_labels_on_env(env)


def add_input_guard_span(
    env: Any,
    prompt_text: str,
    classification_result: dict[str, Any],
    user_text: str = "",
    agent_name: str = "",
    llm_usage: LLMUsageDict | None = None,
    *,
    prompt_label: str | None = None,
) -> None:
    """Add a span for the input guard (classifier) under the current turn trace.
    If start_input_guard_span was called before the LLM call, delegates to end_input_guard_span
    so latency is shown at the top. Otherwise creates spans after the fact (latency will be in metadata only).
    """
    if _get(env, _ENV_KEY_INPUT_GUARD_GEN_SPAN) is not None:
        end_input_guard_span(
            env,
            prompt_text,
            classification_result,
            user_text,
            agent_name,
            llm_usage,
            prompt_label=prompt_label,
        )
        return
    root = _get(env, _ENV_KEY_CURRENT_TRACE)
    if not root:
        return
    try:
        input_guard_span = _obs_start(root, 
            name="input_guard",
            input={
                "user_text": (user_text or "")[:500],
                "agent_name": agent_name or "",
            },
            as_type="span",
        )
        if llm_usage:
            usage_details, cost_details = _usage_to_langfuse_details(llm_usage)
            if usage_details is not None or cost_details is not None:
                try:
                    gen = _obs_start(input_guard_span, 
                        name="input_guard_generation",
                        input=_with_prompt_labels(
                            {
                                "prompt": (prompt_text or "")[:200000]
                                if isinstance(prompt_text, str)
                                else ""
                            },
                            prompt_label=prompt_label,
                        ),
                        as_type="generation",
                        model=llm_usage.get("model") if isinstance(llm_usage.get("model"), str) else None,
                    )
                    _obs_update(
                        gen,
                        output=classification_result,
                        usage_details=usage_details,
                        cost_details=cost_details,
                    )
                    dm = _duration_ms_from_usage(llm_usage)
                    if dm is not None:
                        try:
                            _obs_update(gen, metadata={"duration_ms": float(dm)})
                        except (TypeError, ValueError):
                            pass
                    _obs_end(gen)
                except Exception:
                    pass
        out = dict(classification_result) if isinstance(classification_result, dict) else {"classification_result": classification_result}
        if prompt_text and isinstance(prompt_text, str) and prompt_text.strip():
            out["prompt"] = prompt_text.strip()
        if prompt_label:
            out["prompt_label"] = prompt_label
        ig_meta2: dict[str, Any] = {}
        dm2 = _duration_ms_from_usage(llm_usage)
        if dm2 is not None:
            try:
                ig_meta2["duration_ms"] = round(float(dm2), 2)
            except (TypeError, ValueError):
                pass
        if ig_meta2:
            _obs_update(input_guard_span, output=out, metadata=ig_meta2)
        else:
            _obs_update(input_guard_span, output=out)
        _obs_end(input_guard_span)
    except Exception:
        pass


def _inner_llm_duration_ms(llm_usage: LLMUsageDict | None) -> float | None:
    """Prefer ``llm_duration_ms`` (inner tool LLM) for nested generation spans."""
    if not llm_usage:
        return None
    for key in ("llm_duration_ms", "duration_ms"):
        v = llm_usage.get(key)
        if v is not None:
            try:
                return float(v)
            except (TypeError, ValueError):
                pass
    return None


def _normalize_tool_name_for_langfuse(name: str) -> str:
    """Lowercase and strip common ``functions.<name>`` prefixes so pending matches ctx."""
    n = (name or "").strip().lower()
    if n.startswith("functions."):
        n = n[10:].strip()
    return n


def _tool_names_match(pending_name: str, tool_name: str) -> bool:
    return _normalize_tool_name_for_langfuse(pending_name) == _normalize_tool_name_for_langfuse(
        tool_name
    )


# Loopback tools that call an LLM inside the tool body: nested ``{name}_generation`` spans attach under the tool span.
TOOLS_WITH_LLM_CHILD_GENERATION: frozenset[str] = frozenset(
    {"ask_followup", "ask_retry"}
)


def _tool_has_llm_child_generation(tool_name: str) -> bool:
    """True for follow-up and retry tools (nested generation span for the inner LLM)."""
    return _normalize_tool_name_for_langfuse(tool_name) in TOOLS_WITH_LLM_CHILD_GENERATION


def _allocate_tool_span_storage_key(env: Any, tool_call_id: str) -> str:
    """Stable key for ``_ENV_KEY_TOOL_SPANS``. When the SDK omits ``tool_call_id`` (common for
    loopback tools), many calls would otherwise map to ``\"\"`` and overwrite each other — only
    handoff tools like ``next_section`` would remain visible. Allocate a unique synthetic key.
    """
    tid = (tool_call_id or "").strip()
    if tid:
        return tid
    seq = _get(env, _ENV_KEY_TOOL_ANON_SEQ)
    if not isinstance(seq, int):
        seq = 0
    seq += 1
    try:
        if hasattr(env, "__setitem__"):
            env[_ENV_KEY_TOOL_ANON_SEQ] = seq
        else:
            setattr(env, _ENV_KEY_TOOL_ANON_SEQ, seq)
    except Exception:
        pass
    return f"_bt_tool_{seq}"


def _start_normal_tool_observation(root: Any, tool_name: str, tool_args: dict[str, Any]) -> Any:
    """Create the Langfuse observation for non-LLM tools: ``as_type=\"tool\"`` (visible as tool)."""
    display = _normalize_tool_name_for_langfuse(tool_name) or (tool_name or "").strip() or "tool"
    return _obs_start(root, 
        name=display,
        input=tool_args,
        as_type="tool",
    )


def _start_llm_tool_observation(root: Any, tool_name: str, tool_args: dict[str, Any]) -> Any:
    """Create the outer observation for follow-up / retry: ``as_type=\"generation\"`` (tokens/cost on end)."""
    display = _normalize_tool_name_for_langfuse(tool_name) or (tool_name or "").strip() or "tool"
    return _obs_start(root, 
        name=display,
        input=tool_args,
        as_type="generation",
    )


def _finalize_normal_tool_observation(
    tool_span: Any,
    *,
    span_output: dict[str, Any],
    tool_meta: dict[str, Any],
    tool_start: Any,
    td: float | None,
) -> None:
    """Update and end a non-LLM tool observation (duration metadata + optional ``end_time``)."""
    upd: dict[str, Any] = {"output": span_output}
    if tool_meta:
        upd["metadata"] = tool_meta
    _obs_update(tool_span, **upd)
    start_ns = tool_start if isinstance(tool_start, int) else None
    end_time_sec = _end_time_sec_from_start_and_duration_ms(start_ns, td)
    if end_time_sec is not None:
        _obs_end(tool_span, end_time=end_time_sec)
    else:
        _obs_end(tool_span)


def _finalize_llm_tool_observation(
    tool_span: Any,
    *,
    span_output: dict[str, Any],
    tool_meta: dict[str, Any],
    tool_start: Any,
    td: float | None,
    llm_usage: LLMUsageDict | None,
) -> None:
    """Update and end an LLM tool outer observation: usage, cost, model, duration."""
    upd: dict[str, Any] = {"output": span_output}
    if tool_meta:
        upd["metadata"] = tool_meta
    usage_details, cost_details = (
        _usage_to_langfuse_details(llm_usage) if llm_usage else (None, None)
    )
    model = (
        llm_usage.get("model")
        if llm_usage and isinstance(llm_usage.get("model"), str)
        else None
    )
    if usage_details is not None:
        upd["usage_details"] = usage_details
    if cost_details is not None:
        upd["cost_details"] = cost_details
    if model is not None:
        upd["model"] = model
    _obs_update(tool_span, **upd)
    start_ns = tool_start if isinstance(tool_start, int) else None
    end_time_sec = _end_time_sec_from_start_and_duration_ms(start_ns, td)
    if end_time_sec is not None:
        _obs_end(tool_span, end_time=end_time_sec)
    else:
        _obs_end(tool_span)


def resolve_tool_call_id_for_langfuse(env: Any, tool_name: str, ctx_tool_call_id: str) -> str:
    """Map ``ctx.tool_call_id`` to the storage key used in ``start_tool_span`` / ``_ENV_KEY_TOOL_SPANS``.

    AgentToolCalled registers a span under :func:`_allocate_tool_span_storage_key`; the tool body may
    expose a different or empty id. Pending list matches by ``tool_name`` so nested generations and
    loopback duration env keys align with the open observation.
    """
    spans_map = _get(env, _ENV_KEY_TOOL_SPANS)
    if not isinstance(spans_map, dict):
        return (ctx_tool_call_id or "").strip()
    tid = (ctx_tool_call_id or "").strip()
    if tid and tid in spans_map:
        return tid
    if not tool_name:
        return tid
    pending = _get(env, _ENV_KEY_TOOL_SPANS_PENDING)
    if isinstance(pending, list):
        for p_tid, p_name in reversed(pending):
            if _tool_names_match(p_name, tool_name) and p_tid:
                ps = str(p_tid).strip()
                if ps in spans_map:
                    return ps
    return tid


def ensure_tool_span_for_loopback_tool(
    env: Any,
    tool_call_id: str,
    tool_name: str,
    tool_args: dict[str, Any],
) -> None:
    """Ensure ``_bt_tool_spans`` has an entry for ``tool_call_id`` (after resolve).

    The agent registers on ``AgentToolCalled``; the loopback ctx id sometimes still does not match
    the map key after :func:`resolve_tool_call_id_for_langfuse`. Alias the open span from pending
    (same Langfuse observation) so nested ``{tool}_generation`` can attach. If nothing matches,
    open a span here (same idea as fcce03c registering from inside the tool body).
    """
    if not env or not tool_call_id:
        return
    spans_map = _get(env, _ENV_KEY_TOOL_SPANS)
    if not isinstance(spans_map, dict):
        return
    if spans_map.get(tool_call_id):
        return
    pending = _get(env, _ENV_KEY_TOOL_SPANS_PENDING)
    if isinstance(pending, list):
        for p_tid, p_name in reversed(pending):
            if not _tool_names_match(p_name, tool_name):
                continue
            ps = str(p_tid).strip()
            if not ps:
                continue
            open_span = spans_map.get(ps)
            if open_span is not None:
                spans_map[tool_call_id] = open_span
                if hasattr(env, "__setitem__"):
                    env[_ENV_KEY_TOOL_SPANS] = spans_map
                else:
                    setattr(env, _ENV_KEY_TOOL_SPANS, spans_map)
                return
    start_tool_span(env, tool_call_id=tool_call_id, tool_name=tool_name, tool_args=tool_args)


def start_tool_llm_generation_span(
    env: Any,
    tool_call_id: str,
    tool_name: str,
    system_prompt: str,
    *,
    tool_args: dict[str, Any] | None = None,
    prompt_label: str | None = None,
) -> None:
    """Start a generation child under the tool span: system prompt in ``input``, tokens/cost on :func:`end_tool_llm_generation_span`.

    Only used for tools in :data:`TOOLS_WITH_LLM_CHILD_GENERATION` (inner LLM for follow-up / retry).

    When ``tool_args`` is set, aliases the open tool span to ``tool_call_id`` if needed (same map as
    :func:`start_tool_span`) so the generation attaches under the correct tool observation.
    """
    if not _tool_has_llm_child_generation(tool_name):
        return
    if tool_args is not None:
        ensure_tool_span_for_loopback_tool(env, tool_call_id, tool_name, tool_args)
    resolved = resolve_tool_call_id_for_langfuse(env, tool_name, tool_call_id)
    if not resolved:
        return
    spans_map = _get(env, _ENV_KEY_TOOL_SPANS)
    if not isinstance(spans_map, dict):
        return
    tool_span = spans_map.get(resolved)
    if not tool_span:
        _logger.debug(
            "Langfuse: no tool span for %s_generation (raw_id=%r resolved=%r)",
            tool_name,
            tool_call_id,
            resolved,
        )
        return
    try:
        gen = _obs_start(tool_span, 
            name=f"{_normalize_tool_name_for_langfuse(tool_name) or tool_name}_generation",
            input=_with_prompt_labels(
                {"system_prompt": (system_prompt or "")[:200000]},
                prompt_label=prompt_label,
            ),
            as_type="generation",
        )
        try:
            setattr(gen, _BT_GEN_START_NS_ATTR, time.time_ns())
        except Exception:
            pass
        gmap = _get(env, _ENV_KEY_TOOL_GEN_SPANS)
        if not isinstance(gmap, dict):
            gmap = {}
        gmap[resolved] = gen
        if hasattr(env, "__setitem__"):
            env[_ENV_KEY_TOOL_GEN_SPANS] = gmap
        else:
            setattr(env, _ENV_KEY_TOOL_GEN_SPANS, gmap)
    except Exception:
        _logger.debug("Langfuse: start_tool_llm_generation_span failed", exc_info=True)


def end_tool_llm_generation_span(
    env: Any,
    tool_call_id: str,
    output_text: str,
    llm_usage: LLMUsageDict | None,
    *,
    tool_name: str = "",
) -> None:
    """End the nested generation span started by :func:`start_tool_llm_generation_span`."""
    resolved = resolve_tool_call_id_for_langfuse(env, tool_name, tool_call_id)
    if not resolved:
        return
    gmap = _get(env, _ENV_KEY_TOOL_GEN_SPANS)
    if not isinstance(gmap, dict):
        return
    gen = gmap.pop(resolved, None)
    if not gen:
        return
    try:
        usage_details, cost_details = _usage_to_langfuse_details(llm_usage) if llm_usage else (None, None)
        _obs_update(gen, 
            output=output_text or "",
            model=llm_usage.get("model") if llm_usage and isinstance(llm_usage.get("model"), str) else None,
            usage_details=usage_details,
            cost_details=cost_details,
        )
        dm = _inner_llm_duration_ms(llm_usage)
        if dm is not None:
            try:
                _obs_update(gen, metadata={"duration_ms": float(dm)})
            except (TypeError, ValueError):
                pass
        gen_start = getattr(gen, _BT_GEN_START_NS_ATTR, None)
        end_sec = _end_time_sec_from_start_and_duration_ms(
            gen_start if isinstance(gen_start, int) else None, dm
        )
        if end_sec is not None:
            _obs_end(gen, end_time=end_sec)
        else:
            _obs_end(gen)
        if hasattr(env, "__setitem__"):
            env[_ENV_KEY_TOOL_GEN_SPANS] = gmap
        else:
            setattr(env, _ENV_KEY_TOOL_GEN_SPANS, gmap)
    except Exception:
        _logger.debug("Langfuse: end_tool_llm_generation_span failed", exc_info=True)


def _end_orphan_tool_generation(env: Any, tool_call_id: str) -> None:
    """If a tool generation span was left open, end it (no-op otherwise)."""
    gmap = _get(env, _ENV_KEY_TOOL_GEN_SPANS)
    if not isinstance(gmap, dict):
        return
    gen = gmap.pop(tool_call_id, None)
    if not gen:
        return
    try:
        _obs_end(gen)
        if hasattr(env, "__setitem__"):
            env[_ENV_KEY_TOOL_GEN_SPANS] = gmap
        else:
            setattr(env, _ENV_KEY_TOOL_GEN_SPANS, gmap)
    except Exception:
        pass


def start_tool_span(
    env: Any,
    tool_call_id: str,
    tool_name: str,
    tool_args: dict[str, Any],
) -> None:
    """Start a Langfuse observation on AgentToolCalled; end with :func:`end_tool_span`.

    Dispatches to :func:`_start_llm_tool_observation` or :func:`_start_normal_tool_observation`.
    Storage keys use :func:`_allocate_tool_span_storage_key` so empty ``tool_call_id`` does not
    collapse multiple spans.
    """
    root = _get(env, _ENV_KEY_CURRENT_TRACE)
    if not root:
        return
    try:
        storage_key = _allocate_tool_span_storage_key(env, tool_call_id)
        if _tool_has_llm_child_generation(tool_name):
            tool_span = _start_llm_tool_observation(root, tool_name, tool_args)
        else:
            tool_span = _start_normal_tool_observation(root, tool_name, tool_args)
        try:
            setattr(tool_span, _BT_SPAN_START_NS_ATTR, time.time_ns())
        except Exception:
            pass
        spans_map = _get(env, _ENV_KEY_TOOL_SPANS)
        if not isinstance(spans_map, dict):
            spans_map = {}
        spans_map[storage_key] = tool_span
        if hasattr(env, "__setitem__"):
            env[_ENV_KEY_TOOL_SPANS] = spans_map
        else:
            setattr(env, _ENV_KEY_TOOL_SPANS, spans_map)
        pending = _get(env, _ENV_KEY_TOOL_SPANS_PENDING)
        if not isinstance(pending, list):
            pending = []
        pending.append((storage_key, tool_name))
        if hasattr(env, "__setitem__"):
            env[_ENV_KEY_TOOL_SPANS_PENDING] = pending
        else:
            setattr(env, _ENV_KEY_TOOL_SPANS_PENDING, pending)
    except Exception:
        pass


def _pop_pending_tool(env: Any, tool_name: str) -> str | None:
    """Remove and return tool_call_id for the most recent pending tool with this tool_name."""
    pending = _get(env, _ENV_KEY_TOOL_SPANS_PENDING)
    if not isinstance(pending, list) or not pending:
        return None
    for i in range(len(pending) - 1, -1, -1):
        tid, tname = pending[i]
        if _tool_names_match(tname, tool_name):
            pending.pop(i)
            if hasattr(env, "__setitem__"):
                env[_ENV_KEY_TOOL_SPANS_PENDING] = pending
            else:
                setattr(env, _ENV_KEY_TOOL_SPANS_PENDING, pending)
            return tid
    return None


def end_tool_span(
    env: Any,
    tool_call_id: str,
    tool_name: str,
    tool_args: dict[str, Any],
    result: Any,
    tool_prompt: dict[str, Any] | None = None,
    output_extra: dict[str, Any] | None = None,
    llm_usage: LLMUsageDict | None = None,
) -> None:
    """End the observation started by :func:`start_tool_span`. Metadata ``duration_ms`` = ``@loopback_tool`` body time."""
    spans_map = _get(env, _ENV_KEY_TOOL_SPANS)
    if not isinstance(spans_map, dict):
        return
    resolved = resolve_tool_call_id_for_langfuse(env, tool_name, (tool_call_id or "").strip())
    tool_span = spans_map.pop(resolved, None)
    if not tool_span:
        return
    # Drop alias keys that pointed at the same span object (see ensure_tool_span_for_loopback_tool).
    for k in list(spans_map.keys()):
        if spans_map.get(k) is tool_span:
            spans_map.pop(k, None)
    _end_orphan_tool_generation(env, resolved)
    pending = _get(env, _ENV_KEY_TOOL_SPANS_PENDING)
    if isinstance(pending, list):
        pending[:] = [p for p in pending if p[0] != resolved]
        if hasattr(env, "__setitem__"):
            env[_ENV_KEY_TOOL_SPANS_PENDING] = pending
        else:
            setattr(env, _ENV_KEY_TOOL_SPANS_PENDING, pending)
    try:
        span_output: dict[str, Any] = {"result": result}
        if output_extra:
            _obs_update(span_output, output_extra)
        if tool_prompt and isinstance(tool_prompt, dict):
            system_prompt = (
                tool_prompt.get("system_prompt")
                or tool_prompt.get("prompt_text")
                or ""
            )
            if isinstance(system_prompt, str) and system_prompt.strip():
                span_output["system_prompt"] = system_prompt.strip()
            tpl = tool_prompt.get("prompt_label")
            if isinstance(tpl, str) and tpl.strip():
                span_output["prompt_label"] = tpl.strip()
        tool_meta: dict[str, Any] = {}
        td = _tool_loopback_duration_ms(env, resolved, llm_usage)
        if td is not None:
            try:
                tool_meta["duration_ms"] = round(float(td), 2)
            except (TypeError, ValueError):
                pass
        tool_start = getattr(tool_span, _BT_SPAN_START_NS_ATTR, None)
        if _tool_has_llm_child_generation(tool_name):
            _finalize_llm_tool_observation(
                tool_span,
                span_output=span_output,
                tool_meta=tool_meta,
                tool_start=tool_start,
                td=td,
                llm_usage=llm_usage,
            )
        else:
            _finalize_normal_tool_observation(
                tool_span,
                span_output=span_output,
                tool_meta=tool_meta,
                tool_start=tool_start,
                td=td,
            )
        if (tool_name or "").strip() == "end_call":
            mark_end_call_on_turn(env)
        if hasattr(env, "__setitem__"):
            env[_ENV_KEY_TOOL_SPANS] = spans_map
        else:
            setattr(env, _ENV_KEY_TOOL_SPANS, spans_map)
    except Exception:
        pass


def mongodb_span_begin(
    env: Any | None,
    name: str,
    input_meta: dict[str, Any],
) -> tuple[Any, int | None]:
    """Start a child span under the current turn trace for a MongoDB operation.
    Returns ``(span, start_time_ns)``; if there is no active trace on ``env``, returns ``(None, None)``.
    """
    if not env:
        return None, None
    root = _get(env, _ENV_KEY_CURRENT_TRACE)
    if not root:
        return None, None
    try:
        span = _obs_start(root, 
            name=name,
            input=input_meta,
            as_type="span",
        )
        return span, time.time_ns()
    except Exception:
        return None, None


def mongodb_span_end(
    span: Any,
    env: Any | None,
    start_ns: int | None,
    *,
    output: dict[str, Any] | None = None,
    error: BaseException | None = None,
) -> None:
    """End a MongoDB span started by :func:`mongodb_span_begin`. Records wall-clock ``duration_ms``."""
    if not span:
        return
    try:
        meta: dict[str, Any] = {}
        if start_ns is not None:
            meta["duration_ms"] = round((time.time_ns() - start_ns) / 1e6, 2)
        if error is not None:
            meta["ok"] = False
            _obs_update(span, 
                output=enrich_io_dict({"error": str(error)[:800]}, env=env),
                metadata=meta,
            )
        else:
            meta["ok"] = True
            out = dict(output) if output else {}
            _obs_update(span, output=enrich_io_dict(out, env=env), metadata=meta)
        _obs_end(span)
    except Exception:
        pass


def add_tool_span(
    env: Any,
    tool_name: str,
    tool_args: dict[str, Any],
    result: Any,
    tool_prompt: dict[str, Any] | None = None,
    output_extra: dict[str, Any] | None = None,
    llm_usage: LLMUsageDict | None = None,
    tool_call_id: str | None = None,
) -> None:
    """Add a span for one tool call under the current turn trace.
    If start_tool_span was called on AgentToolCalled, delegates to end_tool_span so
    latency is shown at the top. Otherwise creates spans after the fact (latency in metadata only).
    When tool_call_id is missing or not in spans_map, tries to match by tool_name using pending list.
    """
    spans_map = _get(env, _ENV_KEY_TOOL_SPANS)
    if not isinstance(spans_map, dict):
        spans_map = {}
    resolved_id = resolve_tool_call_id_for_langfuse(env, tool_name, (tool_call_id or "").strip())
    if not resolved_id or resolved_id not in spans_map:
        resolved_id = _pop_pending_tool(env, tool_name)
    if resolved_id is not None and resolved_id in spans_map:
        end_tool_span(
            env,
            tool_call_id=resolved_id,
            tool_name=tool_name,
            tool_args=tool_args,
            result=result,
            tool_prompt=tool_prompt,
            output_extra=output_extra,
            llm_usage=llm_usage,
        )
        return
    root = _get(env, _ENV_KEY_CURRENT_TRACE)
    if not root:
        return
    try:
        span_output: dict[str, Any] = {"result": result}
        if tool_prompt and isinstance(tool_prompt, dict):
            system_prompt = (
                tool_prompt.get("system_prompt")
                or tool_prompt.get("prompt_text")
                or ""
            )
            if isinstance(system_prompt, str) and system_prompt.strip():
                span_output["system_prompt"] = system_prompt.strip()
            tpl = tool_prompt.get("prompt_label")
            if isinstance(tpl, str) and tpl.strip():
                span_output["prompt_label"] = tpl.strip()
        if output_extra:
            _obs_update(span_output, output_extra)
        tool_start_ns = time.time_ns()
        if _tool_has_llm_child_generation(tool_name):
            tool_span = _start_llm_tool_observation(root, tool_name, tool_args)
        else:
            tool_span = _start_normal_tool_observation(root, tool_name, tool_args)
        try:
            setattr(tool_span, _BT_SPAN_START_NS_ATTR, tool_start_ns)
        except Exception:
            pass
        td = _duration_ms_from_usage(llm_usage) if llm_usage else None
        meta_dm = round(float(td), 2) if td is not None else round(
            (time.time_ns() - tool_start_ns) / 1e6, 2
        )
        if _tool_has_llm_child_generation(tool_name):
            _finalize_llm_tool_observation(
                tool_span,
                span_output=span_output,
                tool_meta={"duration_ms": meta_dm},
                tool_start=tool_start_ns,
                td=float(meta_dm),
                llm_usage=llm_usage,
            )
        else:
            _finalize_normal_tool_observation(
                tool_span,
                span_output=span_output,
                tool_meta={"duration_ms": meta_dm},
                tool_start=tool_start_ns,
                td=float(meta_dm),
            )
    except Exception:
        pass


def add_prompt_span(
    env: Any,
    agent_name: str,
    prompt_text: str,
    *,
    prompt_label: str | None = None,
    tool_usage_label: str | None = None,
    acknowledgement_instructions_label: str | None = None,
    connector_instructions_label: str | None = None,
) -> None:
    """Add a new span showing the system prompt of the responding agent (markdown formatted)."""
    root = _get(env, _ENV_KEY_CURRENT_TRACE)
    if not root or not prompt_text:
        return
    pl, tul, ail, cil, rp = _resolve_prompt_labels_for_span(
        env,
        prompt_label=prompt_label,
        tool_usage_label=tool_usage_label,
        acknowledgement_instructions_label=acknowledgement_instructions_label,
        connector_instructions_label=connector_instructions_label,
    )
    try:
        span = _obs_start(root, 
            name="system_prompt",
            input=_with_prompt_labels(
                {"agent_name": agent_name},
                prompt_label=pl,
                tool_usage_label=tul,
                acknowledgement_instructions_label=ail,
                connector_instructions_label=cil,
                role_play_prompt_labels=rp,
            ),
            as_type="span",
        )
        labeled_output = _with_prompt_labels(
            {"prompt": prompt_text},
            prompt_label=pl,
            tool_usage_label=tul,
            acknowledgement_instructions_label=ail,
            connector_instructions_label=cil,
            role_play_prompt_labels=rp,
        )
        _obs_update(span, 
            output=labeled_output
            if (pl or tul or ail or cil or rp)
            else prompt_text
        )
        _obs_end(span)
    except Exception:
        pass


def add_agent_generation_span(
    env: Any,
    agent_name: str,
    prompt_text: str,
    output_text: str,
    llm_usage: LLMUsageDict | None = None,
    *,
    prompt_label: str | None = None,
    tool_usage_label: str | None = None,
    acknowledgement_instructions_label: str | None = None,
    connector_instructions_label: str | None = None,
    trace_root: Any | None = None,
) -> None:
    """Add a generation span for the agent turn so token usage, model cost, and latency
    are visible in the Langfuse dashboard. Use this instead of (or in addition to) add_prompt_span
    when usage is available (from ``get_accumulated_agent_llm_usage`` on env). If llm_usage is None,
    still creates a generation span with input/output for consistency (usage/cost/latency will be empty).
    """
    root = _resolve_trace_root(env, trace_root)
    if not root:
        return
    pl, tul, ail, cil, rp = _resolve_prompt_labels_for_span(
        env,
        prompt_label=prompt_label,
        tool_usage_label=tool_usage_label,
        acknowledgement_instructions_label=acknowledgement_instructions_label,
        connector_instructions_label=connector_instructions_label,
    )
    try:
        usage_details, cost_details = _usage_to_langfuse_details(llm_usage) if llm_usage else (None, None)
        gen_start_ns = time.time_ns()
        gen = _obs_start(
            root,
            name="agent_turn",
            input=_with_prompt_labels(
                {
                    "agent_name": agent_name,
                    "system_prompt": (prompt_text or "")[:120000],
                    "prompt": (prompt_text or "")[:120000],
                },
                prompt_label=pl,
                tool_usage_label=tul,
                acknowledgement_instructions_label=ail,
                connector_instructions_label=cil,
                role_play_prompt_labels=rp,
                env=env,
            ),
            as_type="generation",
            model=llm_usage.get("model") if llm_usage and isinstance(llm_usage.get("model"), str) else None,
            env=env,
        )
        try:
            setattr(gen, _BT_AGENT_GEN_START_NS_ATTR, gen_start_ns)
        except Exception:
            pass
        try:
            from src.llm_usage_capture import get_agent_llm_stream_duration_ms as _stream_ms

            stream_ms = _stream_ms(env)
        except Exception:
            stream_ms = None
        dm = stream_ms if stream_ms is not None else _duration_ms_from_usage(llm_usage)
        _obs_update(
            gen,
            output={"agent_response": (output_text or ""), "text": (output_text or "")},
            usage_details=usage_details,
            cost_details=cost_details,
            metrics=_usage_to_metrics(usage_details, cost_details, llm_duration_ms=dm),
            metadata={"duration_ms": float(dm)} if dm is not None else None,
        )
        end_sec = _end_time_sec_from_start_and_duration_ms(gen_start_ns, dm)
        if end_sec is not None:
            _obs_end(gen, end_time=end_sec)
        else:
            _obs_end(gen)
    except Exception:
        pass


def add_tool_prompt_span(
    env: Any,
    agent_id: str,
    tool_name: str,
    prompt_text: str,
    *,
    prompt_label: str | None = None,
) -> None:
    """Add a new span showing the prompt used by a tool call (e.g. generative/selective followup).
    Same pattern as add_prompt_span: creates a standalone span under the current turn trace.
    For ask_followup, prefer passing tool_prompt into add_tool_span so tool_prompt is a child of the tool span.
    """
    root = _get(env, _ENV_KEY_CURRENT_TRACE)
    if not root or not prompt_text:
        return
    try:
        span = _obs_start(root, 
            name="tool_prompt",
            input=_with_prompt_labels(
                {"agent_id": agent_id, "tool_name": tool_name},
                prompt_label=prompt_label,
            ),
            as_type="span",
        )
        _obs_update(span, 
            output=_with_prompt_labels({"prompt": prompt_text}, prompt_label=prompt_label)
            if prompt_label
            else prompt_text
        )
        _obs_end(span)
    except Exception:
        pass


def end_turn_trace(
    env: Any,
    *,
    response: str,
    agent_name: str | None = None,
    classification: str | None = None,
    classification_reason: str | None = None,
    global_memory: dict[str, Any] | None = None,
    module_memory: dict[str, Any] | None = None,
    interrupted: bool = False,
    conversation_history: str | None = None,
) -> None:
    """
    End the current turn trace and set its output.

    Trace ``duration_ms`` is user-perceived delay: user stop speaking to first agent speech
    (UserTurnEnded → first AgentSendText). When timestamps exist, ``end_time`` is set so the root
    span duration matches that interval in the Braintrust UI.

    ``interrupted=True`` tags the trace when the user or the platform cancelled the agent turn
    mid-stream (partial response). The partial text is stored as ``response``; the tag is surfaced
    in Langfuse metadata and as an ``interrupted`` tag for easy filtering in evals.

    ``agent_name`` is the agent that **spoke** (``output.agent_name``). Trace **input**
    ``agent_name`` is the agent that **received** the user message (set at
    :func:`start_turn_trace`), so handoffs keep input on the role-play agent while output
    reflects the post-handoff responder (e.g. closing connector).
    """
    root = _get(env, _ENV_KEY_CURRENT_TRACE)
    if not root:
        return
    # Consecutive user turns before agent delivery: keep the open call_turn for merge.
    if (
        interrupted
        and not (response or "").strip()
        and not has_agent_started_speaking_for_current_turn(env)
    ):
        _end_open_turn_child_spans_on_abandon(env)
        return
    try:
        normalized_agent_name = _normalize_trace_agent_name(agent_name)
        turn_ms = _compute_turn_latency_ms(env)
        end_time_ns = _pending_end_ns_for_call_turn(env, turn_ms)
        output = _call_turn_output_payload(
            response,
            normalized_agent_name,
            env=env,
            global_memory=global_memory,
            module_memory=module_memory,
            classification=classification,
            classification_reason=classification_reason,
            interrupted=interrupted,
            duration_ms=round(turn_ms, 2) if turn_ms is not None else None,
        )
        _attach_conversation_history_to_output(output, env, conversation_history)
        output = enrich_io_dict(output, env=env, agent_name=normalized_agent_name)
        stored_input = (_get(env, _ENV_KEY_TURN_USER_INPUT) or "").strip()
        input_agent_name = (
            (_get(env, _ENV_KEY_TURN_RECEIVING_AGENT_NAME) or "").strip()
            or normalized_agent_name
            or (_get(env, _ENV_KEY_CURRENT_AGENT_NAME) or "").strip()
        )
        input_dict = _call_turn_input_payload(stored_input, input_agent_name, env=env)
        eval_meta = _apply_eval_context_to_call_turn(
            env,
            output,
            input_dict=input_dict,
            user_input=stored_input,
            input_agent_name=input_agent_name,
            output_agent_name=normalized_agent_name,
        )
        trace_meta: dict[str, Any] = {}
        if interrupted:
            trace_meta["interrupted"] = True
        if turn_ms is not None:
            trace_meta["duration_ms"] = float(turn_ms)
        trace_meta = _merge_eval_meta_into_trace_meta(trace_meta, eval_meta)
        if interrupted:
            _apply_trace_correlating_attributes(root, env, trace_name="call_turn")
        _stage_call_turn_for_tts(
            env,
            root,
            output=output,
            input_dict=input_dict,
            trace_meta=trace_meta or None,
            turn_ms=turn_ms,
            end_time_ns=end_time_ns,
        )
        # NOTE: _obs_end(root) is deferred until reconcile_last_trace_with_tts_delivery
        # runs on AgentTurnEnded (same as Langfuse). end_time_ns (≈ first agent speech)
        # is stashed so the eventual end() preserves user-perceived latency.

        # When the agent was fully interrupted before speaking (response=""), carry the user
        # input forward so the next turn can merge it, avoiding standalone empty-response traces.
        if interrupted and not (response or "").strip():
            stored_input = _get(env, _ENV_KEY_TURN_USER_INPUT)
            if stored_input:
                _set_env(env, _ENV_KEY_PENDING_USER_INPUT, stored_input)

        # Store reference and output for nested connectors that may need to append their text.
        _set_env(env, _ENV_KEY_LAST_TRACE_REF, root)
        _set_env(env, _ENV_KEY_LAST_TRACE_OUTPUT, dict(output))
        _set_env(env, _ENV_KEY_LAST_TRACE_FIELDS, _snapshot_call_turn_fields_from_output(output))
        _set_env(env, _ENV_KEY_CURRENT_AGENT_NAME, normalized_agent_name)

        # Mark that at least one call_turn was committed; used to detect duplicate question traces.
        _set_env(env, _ENV_KEY_HAS_COMMITTED_CALL_TURN, True)

        for key in (
            _ENV_KEY_CURRENT_TRACE,
            _ENV_KEY_USER_TURN_ENDED_TS,
            _ENV_KEY_AGENT_TURN_STARTED_TS,
            _ENV_KEY_TURN_TRACE_START_NS,
            _ENV_KEY_TURN_USER_INPUT,
            _ENV_KEY_TURN_RECEIVING_AGENT_NAME,
            "agent_llm_stream_duration_ms",
        ):
            _del_env(env, key)
    except Exception:
        pass


def start_question_delivery_generation_span(
    env: Any | None,
    *,
    agent_name: str,
    system_prompt: str,
    model: str | None,
    prompt_label: str | None = None,
) -> Any | None:
    """Open ``question_delivery_generation`` **before** the LiteLLM call (same idea as
    :func:`start_input_guard_span` and :func:`start_tool_llm_generation_span`).

    If the observation is created only after the call returns, Langfuse sets span start ≈ end
    and latency stays empty even when ``duration_ms`` is in metadata. Starting here fixes the
    latency dashboard.
    """
    logger = _get_logger()
    if not logger:
        return None
    try:
        root = _get_active_call_turn_root(env) if env is not None else None
        if root is None and env is not None:
            root = _open_call_turn_shell(env, agent_name or "", intro_open=True)
        inp: dict[str, Any] = _with_prompt_labels(
            {
                "agent_name": agent_name or "",
                "system_prompt": (system_prompt or "")[:120000],
            },
            prompt_label=prompt_label,
        )
        model_name = model if isinstance(model, str) and model.strip() else None
        gen = _obs_start_under_call_turn(
            env,
            root,
            name="question_delivery_generation",
            input=inp,
            as_type="generation",
            model=model_name,
        )
        if gen is None:
            return None
        try:
            setattr(gen, _BT_GEN_START_NS_ATTR, time.time_ns())
        except Exception:
            pass
        if env is not None:
            _set_env(env, _ENV_KEY_QUESTION_DELIVERY_GEN, gen)
        return gen
    except Exception:
        return None


def end_question_delivery_generation_span(
    gen: Any | None,
    *,
    agent_name: str,
    system_prompt: str,
    raw_output: str,
    llm_usage: LLMUsageDict | None,
    error: str | None = None,
    llm_duration_ms: float | None = None,
    prompt_label: str | None = None,
    env: Any | None = None,
) -> None:
    """Close the span from :func:`start_question_delivery_generation_span`.

    Uses the same ``end_time`` pattern as :func:`end_tool_llm_generation_span` when
    ``duration_ms`` is known so Langfuse latency matches measured wall time.

    When dual-tracing with Langfuse, *gen* may be a Langfuse observation; pass *env*
    or rely on ``_ENV_KEY_QUESTION_DELIVERY_GEN`` stashed at start time.
    """
    if gen is None and env is not None:
        gen = _get(env, _ENV_KEY_QUESTION_DELIVERY_GEN)
    if gen is None:
        return
    try:
        model_name = (
            llm_usage.get("model")
            if llm_usage and isinstance(llm_usage.get("model"), str)
            else None
        )
        if error:
            _obs_update(gen, 
                input=_with_prompt_labels(
                    {
                        "agent_name": agent_name or "",
                        "system_prompt": (system_prompt or "")[:120000],
                        "error": error[:2000],
                    },
                    prompt_label=prompt_label,
                )
            )
        usage_details, cost_details = (
            _usage_to_langfuse_details(llm_usage) if llm_usage else (None, None)
        )
        dm = _inner_llm_duration_ms(llm_usage)
        if dm is None and llm_duration_ms is not None:
            try:
                dm = float(llm_duration_ms)
            except (TypeError, ValueError):
                dm = None
        meta: dict[str, Any] = {}
        if dm is not None:
            try:
                meta["duration_ms"] = float(dm)
            except (TypeError, ValueError):
                pass
        llm_metrics = _usage_to_metrics(usage_details, cost_details, llm_duration_ms=dm)
        _obs_update(
            gen,
            output={"agent_response": (raw_output or "")[:120000], "text": (raw_output or "")[:120000]},
            model=model_name,
            usage_details=usage_details,
            cost_details=cost_details,
            metrics=llm_metrics,
            metadata=meta or None,
        )
        gen_start = getattr(gen, _BT_GEN_START_NS_ATTR, None)
        end_sec = _end_time_sec_from_start_and_duration_ms(
            gen_start if isinstance(gen_start, int) else None,
            dm,
        )
        if end_sec is not None:
            _obs_end(gen, end_time=end_sec)
        else:
            _obs_end(gen)
        if env is not None:
            _del_env(env, _ENV_KEY_QUESTION_DELIVERY_GEN)
    except Exception:
        pass


def _attach_build_time_llm_generation_span(
    root: Any,
    env: Any,
    *,
    span_name: str,
    llm_usage: LLMUsageDict,
    system_prompt: str,
    output_text: str,
    agent_name: str = "",
    prompt_label: str | None = None,
    tool_usage_label: str | None = None,
    acknowledgement_instructions_label: str | None = None,
    connector_instructions_label: str | None = None,
    role_play_prompt_labels: dict[str, str] | None = None,
) -> None:
    """
    Record a build-time LiteLLM call on a ``call_turn`` root.

    The generation ran before the call (agent build); ``duration_ms`` on the span reflects
    measured wall time for that call. The parent ``call_turn`` keeps user-perceived latency 0 ms.
    """
    usage_details, cost_details = _usage_to_langfuse_details(llm_usage)
    dm = _duration_ms_from_usage(llm_usage)
    if usage_details is None and cost_details is None and dm is None:
        return
    pl, tul, ail, cil, rp = _resolve_prompt_labels_for_span(
        env,
        prompt_label=prompt_label,
        tool_usage_label=tool_usage_label,
        acknowledgement_instructions_label=acknowledgement_instructions_label,
        connector_instructions_label=connector_instructions_label,
    )
    if role_play_prompt_labels:
        rp = role_play_prompt_labels
    try:
        gen_start_ns = time.time_ns()
        gen = _obs_start(
            root,
            name=span_name,
            input=_with_prompt_labels(
                {
                    "agent_name": agent_name or "",
                    "prompt": (system_prompt or "")[:120000],
                    "build_time": True,
                },
                prompt_label=pl,
                tool_usage_label=tul,
                acknowledgement_instructions_label=ail,
                connector_instructions_label=cil,
                role_play_prompt_labels=rp,
            ),
            as_type="generation",
            model=llm_usage.get("model") if isinstance(llm_usage.get("model"), str) else None,
            env=env,
        )
        if gen is None:
            return
        meta: dict[str, Any] = {"build_time": True}
        if dm is not None:
            try:
                meta["duration_ms"] = float(dm)
            except (TypeError, ValueError):
                pass
        llm_metrics = _usage_to_metrics(usage_details, cost_details, llm_duration_ms=dm)
        _obs_update(
            gen,
            output={"agent_response": (output_text or "")[:120000], "text": (output_text or "")[:120000]},
            usage_details=usage_details,
            cost_details=cost_details,
            metrics=llm_metrics,
            metadata=meta or None,
        )
        end_sec = _end_time_sec_from_start_and_duration_ms(gen_start_ns, dm)
        if end_sec is not None:
            _obs_end(gen, end_time=end_sec)
        else:
            _obs_end(gen)
    except Exception:
        pass


def stash_role_play_opening_trace_for_wait_flag(
    env: Any,
    *,
    intro_text: str,
    agent_name: str = "",
    llm_usage: LLMUsageDict | None = None,
    system_prompt: str | None = None,
    role_play_prompt_labels: dict[str, str] | None = None,
    prompt_label: str | None = None,
) -> None:
    """
    Hold build-time opener metadata until :func:`log_wait_flag_trace` (pre ``flag_wait`` role-play).

    Avoids a separate ``call_turn`` on ``CallStarted``; spans are attached under the ``wait_flag`` trace.
    """
    text = (intro_text or "").strip()
    if not text or env is None:
        return
    if role_play_prompt_labels:
        set_role_play_prompt_labels_on_env(env, role_play_prompt_labels)
    _set_env(
        env,
        _ENV_KEY_ROLE_PLAY_OPENING_PENDING,
        {
            "intro_text": text,
            "agent_name": (agent_name or "").strip(),
            "llm_usage": dict(llm_usage) if llm_usage else None,
            "system_prompt": (system_prompt or "").strip(),
            "prompt_label": (prompt_label or "").strip() or None,
            "role_play_prompt_labels": (
                dict(role_play_prompt_labels) if role_play_prompt_labels else None
            ),
        },
    )


def _pop_role_play_opening_pending(env: Any) -> dict[str, Any] | None:
    raw = _get(env, _ENV_KEY_ROLE_PLAY_OPENING_PENDING)
    _del_env(env, _ENV_KEY_ROLE_PLAY_OPENING_PENDING)
    return raw if isinstance(raw, dict) else None


def _attach_role_play_opening_spans_to_root(
    root: Any,
    env: Any,
    *,
    spoken_text: str,
    pending: dict[str, Any],
    agent_name: str,
) -> None:
    """Nest ``role_play_opening_generation`` and ``question_delivery`` under an existing trace root."""
    text = (spoken_text or pending.get("intro_text") or "").strip()
    if not text:
        return
    llm_usage = pending.get("llm_usage")
    if isinstance(llm_usage, dict) and llm_usage:
        _attach_build_time_llm_generation_span(
            root,
            env,
            span_name="role_play_opening_generation",
            llm_usage=llm_usage,
            system_prompt=str(pending.get("system_prompt") or ""),
            output_text=text,
            agent_name=agent_name,
            prompt_label=pending.get("prompt_label"),
            role_play_prompt_labels=pending.get("role_play_prompt_labels"),
        )
    try:
        qd_span = _obs_start_under_call_turn(
            env,
            root,
            name="question_delivery",
            input={"agent_name": agent_name},
            as_type="span",
        )
        if qd_span is not None:
            _obs_update(qd_span, output={"text": text})
            _obs_end(qd_span)
    except Exception:
        pass


def log_question_delivery_trace(
    env: Any,
    question_text: str,
    *,
    agent_name: str = "",
    conversation_history: str | None = None,
) -> None:
    """Log a call_turn trace for a question delivered with no preceding user turn.

    This helper exists for rare cases where an agent delivers a question without a user turn
    immediately preceding it, so there is no active ``call_turn`` trace on env. It creates a
    ``call_turn`` trace with ``input.input = ""`` (no user spoke) and records the question.

    The spoken question text is recorded as a child ``question_delivery`` **span** (not the
    root) and also as ``output.response`` on the trace — matching the standard call_turn
    output shape so evals can read it via the same ``.response`` field.

    Covers in particular the **role-play section**, where the question agent uses a static
    ``introduction`` field and produces no ``question_delivery_generation`` span.
    """
    logger = _get_logger()
    if not logger:
        return
    session_id = _get_session_id(env)
    if not session_id:
        return
    text = (question_text or "").strip()
    if not text:
        return
    # Defensive: close any prior speech-bearing trace awaiting reconciliation.
    end_pending_trace_safely(env)
    try:
        start_ns = time.time_ns()
        normalized_agent_name = _normalize_trace_agent_name(agent_name)
        open_root = _take_intro_open_call_turn(env)
        if open_root is not None:
            root = open_root
        else:
            root = _start_root_call_turn(
                logger,
                env,
                name="call_turn",
                input=_call_turn_input_payload("", normalized_agent_name, env=env),
                as_type="task",
            )
            if root is None:
                return
            _apply_trace_correlating_attributes(
                root,
                env,
                trace_name="call_turn",
            )

        # question_delivery is a child SPAN under the call_turn root — not the root itself.
        qd_span = _obs_start_under_call_turn(
            env,
            root,
            name="question_delivery",
            input={"agent_name": normalized_agent_name},
            as_type="span",
        )
        _obs_update(qd_span, output={"text": text})
        _obs_end(qd_span)

        qd_out = _call_turn_output_payload(
            text,
            normalized_agent_name,
            env=env,
            duration_ms=0.0,
        )
        _attach_conversation_history_to_output(qd_out, env, conversation_history)
        input_dict = _call_turn_input_payload("", normalized_agent_name, env=env)
        eval_meta = _apply_eval_context_to_call_turn(
            env,
            qd_out,
            input_dict=input_dict,
            user_input="",
            input_agent_name=normalized_agent_name,
            output_agent_name=normalized_agent_name,
        )
        qd_trace_meta = _merge_eval_meta_into_trace_meta({"duration_ms": 0.0}, eval_meta)
        _stage_call_turn_for_tts(
            env,
            root,
            output=qd_out,
            input_dict=input_dict,
            trace_meta=qd_trace_meta,
            turn_ms=0.0,
            end_time_ns=start_ns,
        )
        # Defer _obs_end(root) until AgentTurnEnded reconciliation.
        _set_env(env, _ENV_KEY_LAST_TRACE_REF, root)
        _set_env(env, _ENV_KEY_LAST_TRACE_OUTPUT, dict(qd_out))
        _set_env(env, _ENV_KEY_LAST_TRACE_FIELDS, _snapshot_call_turn_fields_from_output(qd_out))
    except Exception:
        pass


def log_silence_nudge_trace(
    env: Any,
    nudge_text: str,
    *,
    nudge_count: int = 1,
    timeout_seconds: float = 0.0,
    agent_name: str = "",
    conversation_history: str | None = None,
) -> None:
    """Log a ``call_turn`` trace for a silence nudge (fired after the agent spoke and the user stayed silent).

    Since the nudge fires after ``AgentTurnEnded`` (no active ``call_turn`` trace on env), this
    creates a standalone ``call_turn`` root under the same session, tagged ``silence_nudge`` for filtering.

    ``input.input = ""`` signals that no user spoke (consistent with other no-user-input traces).
    ``nudge_count`` and ``timeout_seconds`` are preserved in output and trace metadata so evals
    can still filter/aggregate on them.

    ``nudge_count`` is the ordinal nudge within the current silence streak (1-based).
    ``timeout_seconds`` is the silence window that elapsed before the nudge fired.
    """
    logger = _get_logger()
    if not logger:
        return
    session_id = _get_session_id(env)
    if not session_id:
        return
    # Defensive: close any prior speech-bearing trace awaiting reconciliation.
    end_pending_trace_safely(env)
    try:
        # No user spoke for a silence nudge → user-perceived latency is 0 ms.
        start_ns = time.time_ns()
        normalized_agent_name = _normalize_trace_agent_name(agent_name)
        root = _start_root_call_turn(
            logger,
            env,
            name="call_turn",
            input=_call_turn_input_payload("", normalized_agent_name, env=env),
            as_type="task",
        )
        if root is None:
            return
        # Merge call metadata with nudge-specific fields so they are queryable in Langfuse.
        trace_meta: dict[str, Any] = dict(_trace_metadata_from_env(env) or {})
        trace_meta["nudge_count"] = nudge_count
        trace_meta["timeout_seconds"] = float(timeout_seconds)
        trace_meta["duration_ms"] = 0.0
        _apply_trace_correlating_attributes(
            root,
            env,
            trace_name="call_turn",
            metadata=trace_meta,
        )
        nudge_out = _call_turn_output_payload(
            (nudge_text or "").strip(),
            normalized_agent_name,
            env=env,
            duration_ms=0.0,
            nudge_count=nudge_count,
            timeout_seconds=float(timeout_seconds),
        )
        _attach_conversation_history_to_output(nudge_out, env, conversation_history)
        input_dict = _call_turn_input_payload("", normalized_agent_name, env=env)
        eval_meta = _apply_eval_context_to_call_turn(
            env,
            nudge_out,
            input_dict=input_dict,
            user_input="",
            input_agent_name=normalized_agent_name,
            output_agent_name=normalized_agent_name,
            tags=["silence_nudge"],
        )
        trace_meta = _merge_eval_meta_into_trace_meta(trace_meta, eval_meta)
        _stage_call_turn_for_tts(
            env,
            root,
            output=nudge_out,
            input_dict=_call_turn_input_payload("", normalized_agent_name, env=env),
            trace_meta=trace_meta,
            turn_ms=0.0,
            end_time_ns=start_ns,
            extra_tags=["silence_nudge"],
        )
        # Defer _obs_end(root) until AgentTurnEnded reconciliation.
        _set_env(env, _ENV_KEY_LAST_TRACE_REF, root)
        _set_env(env, _ENV_KEY_LAST_TRACE_OUTPUT, dict(nudge_out))
        _set_env(env, _ENV_KEY_LAST_TRACE_FIELDS, _snapshot_call_turn_fields_from_output(nudge_out))
        _set_env(env, _ENV_KEY_CURRENT_AGENT_NAME, normalized_agent_name)
    except Exception:
        pass


def log_wait_flag_trace(
    env: Any,
    response_text: str,
    *,
    agent_name: str = "",
    global_memory: dict[str, Any] | None = None,
    module_memory: dict[str, Any] | None = None,
    conversation_history: str | None = None,
) -> None:
    """Log a standalone trace for the first role-play message delivered after the user presses
    the 'Take' button (flag_wait=True / PreSpeakGateAgent).

    This fires during ``UserCustomSent`` (TakeButtonAcknowledgementAck), so there is no active
    ``call_turn`` trace on env and no user speech to record.  This is logged as ``call_turn`` with
    a ``wait_flag`` tag, matching normal turn traces while remaining filterable as a gate-release event.

    ``input.input = ""`` signals that no user spoke.  ``agent_name`` is the role-play question
    agent that generated the first question.
    """
    logger = _get_logger()
    if not logger:
        return
    session_id = _get_session_id(env)
    if not session_id:
        return
    text = (response_text or "").strip()
    if not text:
        return
    # Defensive: close any prior speech-bearing trace awaiting reconciliation.
    end_pending_trace_safely(env)
    try:
        # No user spoke for a wait-flag (Take button) trace → user-perceived latency is 0 ms.
        start_ns = time.time_ns()
        normalized_agent_name = _normalize_trace_agent_name(agent_name)
        root = _start_root_call_turn(
            logger,
            env,
            name="call_turn",
            input=_call_turn_input_payload("", normalized_agent_name, env=env),
            as_type="task",
        )
        if root is None:
            return
        _apply_trace_correlating_attributes(
            root,
            env,
            trace_name="call_turn",
            extra_tags=["wait_flag"],
        )
        pending_opening = _pop_role_play_opening_pending(env)
        if pending_opening:
            _attach_role_play_opening_spans_to_root(
                root,
                env,
                spoken_text=text,
                pending=pending_opening,
                agent_name=normalized_agent_name,
            )
        wait_out = _call_turn_output_payload(
            text,
            normalized_agent_name,
            env=env,
            global_memory=global_memory if isinstance(global_memory, dict) else {},
            module_memory=module_memory if isinstance(module_memory, dict) else {},
            duration_ms=0.0,
        )
        _attach_conversation_history_to_output(wait_out, env, conversation_history)
        input_dict = _call_turn_input_payload("", normalized_agent_name, env=env)
        eval_meta = _apply_eval_context_to_call_turn(
            env,
            wait_out,
            input_dict=input_dict,
            user_input="",
            input_agent_name=normalized_agent_name,
            output_agent_name=normalized_agent_name,
            tags=["wait_flag"],
        )
        wait_trace_meta = _merge_eval_meta_into_trace_meta({"duration_ms": 0.0}, eval_meta)
        _stage_call_turn_for_tts(
            env,
            root,
            output=wait_out,
            input_dict=input_dict,
            trace_meta=wait_trace_meta,
            turn_ms=0.0,
            end_time_ns=start_ns,
            extra_tags=["wait_flag"],
        )
        # Defer _obs_end(root) until AgentTurnEnded reconciliation.
        _set_env(env, _ENV_KEY_LAST_TRACE_REF, root)
        _set_env(env, _ENV_KEY_LAST_TRACE_OUTPUT, dict(wait_out))
        _set_env(env, _ENV_KEY_LAST_TRACE_FIELDS, _snapshot_call_turn_fields_from_output(wait_out))
        _set_env(env, _ENV_KEY_CURRENT_AGENT_NAME, normalized_agent_name)
    except Exception:
        pass


def flush() -> None:
    """Flush the Braintrust logger. Call on CallEnded."""
    logger = _get_logger()
    if logger:
        try:
            logger.flush()
        except Exception:
            pass

