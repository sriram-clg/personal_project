"""
Langfuse tracing for voice call sessions.

Aligns with Cartesia observability (https://docs.cartesia.ai/line/infrastructure/observability):
- One session per call (session_id = call_<uuid>).
- One trace per user turn (call_turn): input = what the user said, output = agent response plus
  Consecutive ``UserTurnEnded`` events before the agent speaks are merged into a single
  ``call_turn`` (concatenated input, one turn count).
  classification (from input_guard), global_memory, module_memory, and ``conversation_history``
  (running user/agent transcript from merged SDK + LlmAgent local history).
  Trace-level metadata merges Cartesia ``call_metadata`` and ``user_id_project_id`` from env when set.
- **ask_followup** / **ask_retry** (see ``TOOLS_WITH_LLM_CHILD_GENERATION``): built via :func:`_start_llm_tool_observation` / :func:`_finalize_llm_tool_observation` — outer ``as_type="generation"``, tokens/cost, nested ``*_generation``. **Other tools**: :func:`_start_normal_tool_observation` / :func:`_finalize_normal_tool_observation` — ``as_type="tool"``. Empty ``tool_call_id`` from the SDK is replaced by a unique storage key so spans are not overwritten. **question_delivery_generation**: :func:`start_question_delivery_generation_span` before the LiteLLM call, :func:`end_question_delivery_generation_span` after (same timing pattern as input_guard / tool nested generation); nests under ``call_turn`` when set, else under an open ``call_turn`` root from :func:`begin_open_agent_intro_trace` for the first-question merged-connector path. **role_play_opening_generation**: build-time opener LiteLLM logged on the role-play agent's first ``call_turn`` via :func:`log_question_delivery_trace` (tokens, cost, measured ``duration_ms`` on the generation span; trace latency 0 ms). Other spans: MongoDB, input_guard, agent_turn.

``duration_ms`` semantics (milliseconds, consistent across spans and trace metadata):

- **call_turn** (trace): user-perceived latency — user stop speaking → first agent speech
  (UserTurnEnded → first ``AgentSendText`` / Cartesia). For ``call_turn`` traces without
  a preceding user turn (intro / connector start, ``question_delivery``, ``silence_nudge``,
  ``wait_flag``) user-perceived latency is 0 ms by definition; the trace's ``end_time`` is
  pinned to its ``start_time`` so the Langfuse UI Latency renders as 0 ms.
- **input_guard**: time to obtain the guard classification for the user message.
- **tool**: wall-clock time inside each ``@loopback_tool`` body (also on env by ``tool_call_id``).
- **agent_turn** (generation): total Line ``_llm.chat()`` stream duration for the turn,
  summed across multiple invocations when a loopback tool triggers a follow-up completion.
  ``start_agent_turn_span`` is idempotent so the span covers the full turn even when
  ``_UsageCaptureStreamWrapper.__aenter__`` re-enters for the post-tool completion.

Set LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY to enable; otherwise no-op.

Optional ``TRACE_TAG`` (e.g. ``DEV`` or ``PROD``): added to every Langfuse trace as a tag.
"""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Any

try:
    from langfuse import propagate_attributes
except ImportError:
    propagate_attributes = None  # type: ignore[misc, assignment]

try:
    from opentelemetry import trace as otel_trace_api
except ImportError:
    otel_trace_api = None  # type: ignore[misc, assignment]

from src.logging.tracing_call_turn_io import call_turn_input_payload, call_turn_output_payload
from src.logging.tracing_node_type import enrich_io_dict
from src.logging.tracing_flags import langfuse_tracing_enabled
from src.speech_text import join_speech_chunks
from src.tts_speed_ssml import strip_tts_speed_ssml_prefix

_logger = logging.getLogger(__name__)

# Shape for LLM usage passed from LiteLLM or Line LlmAgent
LLMUsageDict = dict[str, Any]  # input_tokens, output_tokens, cost, duration_ms, model (optional)

_ENV_KEY_CURRENT_TRACE = "_langfuse_current_trace"
_ENV_KEY_SESSION_ID = "session_id"
_ENV_KEY_CALL_METADATA = "call_metadata"
_ENV_KEY_INPUT_GUARD_SPAN = "_langfuse_input_guard_span"
_ENV_KEY_INPUT_GUARD_GEN_SPAN = "_langfuse_input_guard_generation_span"
_ENV_KEY_TOOL_SPANS = "_langfuse_tool_spans"  # storage key (see _allocate_tool_span_storage_key) -> observation
_ENV_KEY_TOOL_ANON_SEQ = "_langfuse_tool_anon_seq"  # int counter for synthetic keys when tool_call_id is empty
_ENV_KEY_TOOL_GEN_SPANS = "_langfuse_tool_gen_spans"  # tool_call_id -> open generation span (inner LLM)
# Set on Langfuse observation wrappers in-process so end() can pass end_time (latency in UI matches duration_ms).
_LF_TOOL_START_NS_ATTR = "_lf_tool_start_ns"
_LF_TOOL_GEN_START_NS_ATTR = "_lf_gen_start_ns"
_LF_AGENT_GEN_START_NS_ATTR = "_lf_agent_gen_start_ns"
_ENV_KEY_AGENT_ACCUMULATED_USAGE = "_langfuse_agent_accumulated_llm_usage"
# Set when ``_UsageCaptureStreamWrapper`` opens a Line ``_llm.chat()`` stream this ``call_turn``.
_ENV_KEY_AGENT_CHAT_INVOKED_THIS_TURN = "_langfuse_agent_chat_invoked_this_turn"
_ENV_KEY_TOOL_LOOPBACK_MS = "_langfuse_tool_loopback_duration_ms"  # tool_call_id -> loopback body duration (ms)
# Same key as agents.input_guard._LANGFUSE_GUARD_PROMPT_MD (generation input markdown).
_ENV_KEY_GUARD_PROMPT_MD = "_langfuse_guard_prompt_md"
_ENV_KEY_TOOL_SPANS_PENDING = "_langfuse_tool_spans_pending"  # list of (tool_call_id, tool_name) for matching on return
_ENV_KEY_AGENT_TURN_GEN = "_langfuse_agent_turn_gen"  # generation span for agent LLM turn (started when stream starts, ended when stream ends)
_ENV_KEY_AGENT_TURN_ENDED_IN_STREAM = "_langfuse_agent_turn_ended_in_stream"  # set by stream wrapper when it ends the span so we don't add_agent_generation_span
_ENV_KEY_USER_TURN_ENDED_TS = "_langfuse_user_turn_ended_ts"  # perf_counter() when UserTurnEnded is received (trace start)
_ENV_KEY_AGENT_TURN_STARTED_TS = "_langfuse_agent_turn_started_ts"  # perf_counter() when first agent output is yielded (AgentTurnStarted)
_ENV_KEY_TURN_TRACE_START_NS = "_langfuse_turn_trace_start_ns"  # time_ns() when trace started, for end_time on trace span
_ENV_KEY_HAS_COMMITTED_CALL_TURN = "_langfuse_has_committed_call_turn"  # set after end_turn_trace; never cleared
_ENV_KEY_LAST_TRACE_REF = "_langfuse_last_trace_ref"    # observation ref from the last committed call_turn
_ENV_KEY_LAST_TRACE_OUTPUT = "_langfuse_last_trace_output"  # output dict of the last committed call_turn
# Snapshot of eval fields (memory, classification) at ``end_turn_trace`` time so TTS
# reconciliation on ``AgentTurnEnded`` cannot drop them when rewriting ``response``.
_ENV_KEY_LAST_TRACE_FIELDS = "_langfuse_last_trace_fields"
# end_time_ns to use when finalizing the trace deferred for AgentTurnEnded
# reconciliation. Langfuse v4 spans stop accepting attribute updates once
# .end() is called (see langfuse._client.span.LangfuseObservationWrapper.update),
# so we keep the span open until reconciliation aligns response with TTS audio.
_ENV_KEY_LAST_TRACE_PENDING_END_NS = "_langfuse_last_trace_pending_end_ns"
_ENV_KEY_TURN_USER_INPUT = "_langfuse_turn_user_input"  # user_input stored at start_turn_trace for retrieval
# Agent that received the user turn (set at start_turn_trace); input.agent_name stays this even on handoff.
_ENV_KEY_TURN_RECEIVING_AGENT_NAME = "_langfuse_turn_receiving_agent_name"
_ENV_KEY_PENDING_USER_INPUT = "_langfuse_pending_user_input"  # accumulated input from zero-response turns
_ENV_KEY_CURRENT_AGENT_NAME = "_langfuse_current_agent_name"  # plain string updated on every agent change; used by silence_nudge
# Open ``call_turn`` root started before first-question intro paraphrase LiteLLM so
# ``question_delivery_generation`` can nest under the same trace as :func:`log_intro_trace` finalizes.
_ENV_KEY_AGENT_INTRO_OPEN_ROOT = "_langfuse_agent_intro_open_root"
# time.time_ns() captured right before the intro / no-user-speech ``call_turn`` root span is started.
# Used to set ``end_time`` so the trace's user-perceived latency renders as 0 ms in Langfuse
# (no user spoke, so there is no UserTurnEnded -> first AgentSendText interval to measure).
_ENV_KEY_AGENT_INTRO_START_NS = "_langfuse_agent_intro_start_ns"
_ENV_KEY_AGENT_PROMPT_LABEL = "_langfuse_agent_prompt_label"
_ENV_KEY_TOOL_USAGE_LABEL = "_langfuse_tool_usage_label"
_ENV_KEY_ACK_INSTRUCTIONS_LABEL = "_langfuse_ack_instructions_label"
_ENV_KEY_CONNECTOR_INSTRUCTIONS_LABEL = "_langfuse_connector_instructions_label"
_ENV_KEY_ROLE_PLAY_PROMPT_LABELS = "_langfuse_role_play_prompt_labels"
_ENV_KEY_INPUT_GUARD_PROMPT_LABEL = "_langfuse_input_guard_prompt_label"
# Latest merged SDK+local transcript; used when a trace commits without an explicit history arg.
_ENV_KEY_LATEST_CONVERSATION_HISTORY = "_langfuse_latest_conversation_history"

# Langfuse ``call_turn`` input when ``GuardedLlmAgent`` handles a server silence nudge
# (synthetic ``UserTurnEnded``). Must match ``wrappers/guarded_llm_agent`` silence path.
SILENCE_TIMEOUT_TRACE_INPUT = "(silence timeout)"

# Recorded on ``call_turn`` output when the call ends (e.g. ``end_call``) before the agent
# delivered any speech for that turn — distinct from a mid-call empty/interrupted turn.
CALL_ENDED_RESPONSE = "<call_ended>"

_ENV_KEY_END_CALL_THIS_TURN = "_langfuse_end_call_this_turn"
# Role-play opener (build-time LLM) stashed on CallStarted when pre ``flag_wait`` defers tracing
# until :func:`log_wait_flag_trace` so ``role_play_opening_generation`` nests under ``wait_flag``.
_ENV_KEY_ROLE_PLAY_OPENING_PENDING = "_langfuse_role_play_opening_pending"

_client: Any = None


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


def conversation_history_from_agent(event: Any, inner_llm_agent: Any | None = None) -> str:
    """
    Build a running user/agent transcript from merged ``event.history`` and the inner
    LlmAgent's local history (same merge as MongoDB ``conv_history`` / interview transcript).
    """
    from src.memory import merged_event_to_interview_transcript

    return merged_event_to_interview_transcript(event, inner_llm_agent)


def refresh_conversation_history_on_env(
    env: Any, event: Any, inner_llm_agent: Any | None = None
) -> str:
    """Recompute and stash the latest conversation history on *env* for trace output."""
    hist = conversation_history_from_agent(event, inner_llm_agent)
    _set_env(env, _ENV_KEY_LATEST_CONVERSATION_HISTORY, hist)
    return hist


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


def _call_turn_input_payload(user_message: str, agent_name: str, *, env: Any | None = None) -> dict[str, Any]:
    return call_turn_input_payload(user_message, agent_name, env=env, include_user_message=True)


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


def _lf_io(value: Any, env: Any | None, agent_name: str | None = None) -> Any:
    return enrich_io_dict(value, env=env, agent_name=agent_name)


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


def _ensure_langfuse_env_vars() -> None:
    """Normalize Langfuse env var names (SDK reads ``LANGFUSE_HOST``, we also accept ``LANGFUSE_BASE_URL``)."""
    if not (os.getenv("LANGFUSE_HOST") or "").strip():
        base = (os.getenv("LANGFUSE_BASE_URL") or "").strip()
        if base:
            os.environ["LANGFUSE_HOST"] = base.rstrip("/")


def _get_client():
    """Lazy Langfuse client. Returns None if env is not configured."""
    global _client
    if not langfuse_tracing_enabled():
        return None
    if _client is None:
        _ensure_langfuse_env_vars()
        try:
            from langfuse import get_client as _gc
            c = _gc()
            if c is None:
                _client = False
            else:
                _client = c
        except Exception:
            _client = False
    return _client if _client is not False else None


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


def compute_turn_latency_ms(env: Any) -> float | None:
    """Milliseconds from user stop speaking to first agent speech (UserTurnEnded → first AgentSendText), when both timestamps exist on env."""
    u = _get(env, _ENV_KEY_USER_TURN_ENDED_TS)
    a = _get(env, _ENV_KEY_AGENT_TURN_STARTED_TS)
    if u is None or a is None:
        return None
    try:
        ms = (float(a) - float(u)) * 1000.0
        return ms if ms >= 0 else None
    except (TypeError, ValueError):
        return None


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


def _end_time_ns_from_start_and_duration_ms(start_ns: int | None, duration_ms: float | None) -> int | None:
    """Nanosecond epoch end time so Langfuse latency (end - start) matches measured ``duration_ms``."""
    if start_ns is None or duration_ms is None:
        return None
    try:
        return int(start_ns + round(float(duration_ms) * 1e6))
    except (TypeError, ValueError):
        return None


def _pending_end_ns_for_call_turn(env: Any, turn_ms: float | None) -> int | None:
    """
    ``end_time`` for a deferred ``call_turn`` root ``.end()`` so Langfuse span latency
    matches user-perceived latency (``duration_ms`` when set).

    When the user spoke but the agent never yielded ``AgentSendText``, there is no
    UserTurnEnded→first-speech interval; pin ``end_time`` to the trace ``start_time`` so
    the UI does not show full turn wall time (LLM/TTS/retry) as perceived latency.
    """
    turn_trace_start_ns = _get(env, _ENV_KEY_TURN_TRACE_START_NS)
    if turn_trace_start_ns is None:
        return None
    if turn_ms is not None:
        return _end_time_ns_from_start_and_duration_ms(turn_trace_start_ns, turn_ms)
    return int(turn_trace_start_ns)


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


def _coerce_propagated_metadata(metadata: dict[str, Any] | None) -> dict[str, str] | None:
    """Langfuse v4 ``propagate_attributes(metadata=...)`` requires ``dict[str, str]`` (≤200 chars/value)."""
    if not metadata:
        return None
    out: dict[str, str] = {}
    for key, value in metadata.items():
        k = str(key).strip()[:200]
        if not k:
            continue
        if value is None:
            continue
        if isinstance(value, (dict, list)):
            s = json.dumps(value, default=str)
        else:
            s = str(value)
        s = s.strip()
        if not s:
            continue
        if len(s) > 200:
            s = s[:200]
        out[k] = s
    return out or None


def _propagate_kwargs_from_env(
    env: Any,
    *,
    trace_name: str | None = None,
    extra_tags: list[str] | None = None,
) -> dict[str, Any]:
    """Build kwargs for :func:`propagate_attributes` from env (session, metadata, tags)."""
    kwargs: dict[str, Any] = {}
    _ = extra_tags  # Deliberately ignored: only env TRACE_TAG (DEV/PROD) is allowed.
    session_id = _get_session_id(env)
    if session_id:
        kwargs["session_id"] = session_id
    trace_meta = _coerce_propagated_metadata(_trace_metadata_from_env(env))
    if trace_meta:
        kwargs["metadata"] = trace_meta
    tags: list[str] = list(_trace_tags_from_env() or [])
    if tags:
        kwargs["tags"] = tags
    if trace_name:
        kwargs["trace_name"] = trace_name[:200]
    return kwargs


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
    """Apply trace correlating attributes (Langfuse SDK v4 ``propagate_attributes``)."""
    if observation is None or propagate_attributes is None or otel_trace_api is None:
        return
    kwargs = _propagate_kwargs_from_env(env, trace_name=trace_name, extra_tags=extra_tags)
    _ = tags  # Deliberately ignored: runtime tag injection is disabled.
    if session_id:
        kwargs["session_id"] = session_id
    if metadata is not None:
        coerced = _coerce_propagated_metadata(metadata)
        if coerced:
            kwargs["metadata"] = coerced
    # Runtime trace tags are intentionally ignored; only TRACE_TAG=DEV/PROD is allowed.
    if not kwargs:
        return
    try:
        # Belt-and-suspenders: set trace-level session/tags on the root observation
        # while it is still recording (required for Langfuse Sessions UI grouping).
        if hasattr(observation, "update_trace"):
            ut_kwargs: dict[str, Any] = {}
            sid = kwargs.get("session_id") or _get_session_id(env)
            if sid:
                ut_kwargs["session_id"] = sid
            if kwargs.get("trace_name"):
                ut_kwargs["name"] = kwargs["trace_name"]
            if kwargs.get("metadata"):
                ut_kwargs["metadata"] = kwargs["metadata"]
            if kwargs.get("tags"):
                ut_kwargs["tags"] = kwargs["tags"]
            if ut_kwargs:
                observation.update_trace(**ut_kwargs)
        otel_span = getattr(observation, "_otel_span", None)
        if otel_span is None:
            return
        with otel_trace_api.use_span(otel_span):
            with propagate_attributes(**kwargs):
                pass
    except Exception:
        pass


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


def begin_open_agent_intro_trace(env: Any, agent_name: str | None = None) -> None:
    """
    Start a ``call_turn`` root span and keep it on ``env`` so nested observations
    (e.g. ``question_delivery_generation``) attach before :func:`log_intro_trace` finalizes it.

    Used for the first interview question when intro paraphrase runs after the connector
    speaks but before ``log_intro_trace`` would otherwise create the trace.
    """
    client = _get_client()
    if not client or env is None:
        return
    if _get(env, _ENV_KEY_AGENT_INTRO_OPEN_ROOT) is not None:
        return
    session_id = _get_session_id(env)
    if not session_id:
        return
    # Defensive: close any prior speech-bearing trace awaiting reconciliation.
    end_pending_trace_safely(env)
    try:
        # Capture start_ns immediately before start_observation so the SDK-recorded
        # span start_time aligns with this ns; later used to set end_time = start_ns
        # so the user-perceived latency for this no-user-speech trace renders as 0 ms.
        start_ns = time.time_ns()
        root = client.start_observation(
            name="call_turn",
            input=_call_turn_input_payload("", agent_name or "", env=env),
            as_type="span",
        )
        _apply_trace_correlating_attributes(root, env, trace_name="call_turn")
        _set_env(env, _ENV_KEY_AGENT_INTRO_OPEN_ROOT, root)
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
        root.update(output={"response": "", "agent_name": "", "abandoned": True})
        root.end()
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
    client = _get_client()
    if not client:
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
            root = client.start_observation(
                name="call_turn",
                input=_call_turn_input_payload("", agent_name or "", env=env),
                as_type="span",
            )
            _apply_trace_correlating_attributes(root, env, trace_name="call_turn")
        if llm_usage:
            usage_details, cost_details = _usage_to_langfuse_details(llm_usage)
            if usage_details is not None or cost_details is not None:
                try:
                    gen = root.start_observation(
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
                        usage_details=usage_details,
                        cost_details=cost_details,
                    )
                    gen.update(output=intro_text or "")
                    dm = _duration_ms_from_usage(llm_usage)
                    if dm is not None:
                        try:
                            gen.update(metadata={"duration_ms": float(dm)})
                        except (TypeError, ValueError):
                            pass
                    gen.end()
                except Exception:
                    pass
        if system_prompt:
            prompt_span = root.start_observation(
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
            prompt_span.update(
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
            prompt_span.end()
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
            intro_text or "",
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
        if intro_out["conversation_history"]:
            _set_env(env, _ENV_KEY_LATEST_CONVERSATION_HISTORY, intro_out["conversation_history"])
        root.update(output=intro_out, metadata=trace_meta)
        # Defer root.end() until AgentTurnEnded reconciliation (see
        # _ENV_KEY_LAST_TRACE_PENDING_END_NS doc above). Pinning end_time to the
        # captured start_ns forces the Langfuse UI Latency to render as 0 ms so it
        # matches the user-perceived latency contract for ``call_turn`` traces.
        _set_env(env, _ENV_KEY_LAST_TRACE_REF, root)
        _set_env(env, _ENV_KEY_LAST_TRACE_OUTPUT, dict(intro_out))
        _set_env(env, _ENV_KEY_LAST_TRACE_FIELDS, _snapshot_call_turn_fields_from_output(intro_out))
        _set_env(env, _ENV_KEY_LAST_TRACE_PENDING_END_NS, intro_start_ns)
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
            gen.update(output="[abandoned]")
            gen.end()
        except Exception:
            pass
    ig_gen = _get(env, _ENV_KEY_INPUT_GUARD_GEN_SPAN)
    if ig_gen is not None:
        try:
            ig_gen.update(output={"abandoned": True})
            ig_gen.end()
        except Exception:
            pass
    ig_span = _get(env, _ENV_KEY_INPUT_GUARD_SPAN)
    if ig_span is not None:
        try:
            ig_span.update(output={"abandoned": True})
            ig_span.end()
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
    # Input is written once at :func:`end_turn_trace` so Langfuse shows a single value.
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
        if pending_end_ns is not None:
            root.end(end_time=int(pending_end_ns))
        else:
            root.end()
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
        root.update(
            output={
                "response": "",
                "agent_name": agent_name,
                "abandoned": True,
                "abandon_reason": reason,
                "trace_input": stored_input,
            },
        )
        root.end()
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
    joined = join_speech_chunks(parts) if parts else ""
    return strip_tts_speed_ssml_prefix(joined) if joined else ""


def extract_agent_text_from_call_end_history(event: Any) -> str | None:
    """
    Return agent speech confirmed in ``CallEnded.history``, if any.

    Used when the user hangs up before ``AgentTurnEnded`` arrives so the last
    ``call_turn`` can still record what TTS delivered.
    """
    try:
        from line.events import CallEnded
    except ImportError:
        return None
    if not isinstance(event, CallEnded):
        return None
    text = _agent_text_from_event_history(event)
    return text if text else None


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
            gen.update(output=out)
            gen.end()
        except Exception:
            pass
        _del_env(env, _ENV_KEY_AGENT_TURN_GEN)
    ig_gen = _get(env, _ENV_KEY_INPUT_GUARD_GEN_SPAN)
    if ig_gen is not None:
        try:
            ig_gen.end()
        except Exception:
            pass
        _del_env(env, _ENV_KEY_INPUT_GUARD_GEN_SPAN)
    ig_span = _get(env, _ENV_KEY_INPUT_GUARD_SPAN)
    if ig_span is not None:
        try:
            ig_span.end()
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


def align_delivered_spacing(delivered: str, reference: str) -> str:
    """
    Restore spaces and punctuation on TTS-delivered text using the streamed reference.

    Cartesia's harness strips whitespace from ``AgentTextSent`` confirmations; the Line
    SDK reinterpolates spacing into ``event.history`` from buffered ``AgentSendText``.
    When only compact text is available, align character-for-character against the
    reference (full or prefix on interrupt) so Langfuse ``response`` reads naturally.
    """
    delivered = (delivered or "").strip()
    reference = (reference or "").strip()
    if not delivered or not reference:
        return delivered
    d_norm = _normalize_speech_text(delivered)
    r_norm = _normalize_speech_text(reference)
    if not d_norm:
        return delivered
    if delivered == reference:
        return delivered
    # Already spaced enough (heuristic: has interior space and normalizes to reference prefix).
    if " " in delivered and r_norm.startswith(d_norm):
        return delivered
    if not r_norm.startswith(d_norm):
        return delivered
    count = 0
    out: list[str] = []
    for ch in reference:
        out.append(ch)
        if not ch.isspace():
            count += 1
            if count >= len(d_norm):
                break
    return "".join(out).rstrip()


def extract_tts_delivered_text(event: Any) -> str | None:
    """
    Return the text TTS actually delivered to the user during the agent turn.

    Cartesia emits ``AgentTurnEnded(content=[AgentTextSent...])`` where ``content``
    is collected from history since the most recent ``AgentTurnStarted`` (one entry
    per chunk the harness confirmed went out as audio). On barge-in only delivered
    chunks appear; interrupted chunks are absent.

    Prefer ``event.history`` (Line SDK whitespace restoration) over raw ``content``.
    Returns ``None`` if the event is not an ``AgentTurnEnded`` or ``line.events`` is
    unavailable.

    See https://docs.cartesia.ai/line/sdk/events for the event semantics.
    """
    try:
        from line.events import AgentTurnEnded
    except ImportError:
        return None
    if not isinstance(event, AgentTurnEnded):
        return None
    history_parts = _agent_text_parts_since_last_turn_started(
        getattr(event, "history", None) or []
    )
    if history_parts:
        return strip_tts_speed_ssml_prefix(join_speech_chunks(history_parts))
    raw = _extract_tts_delivered_raw(event)
    return strip_tts_speed_ssml_prefix(raw) if raw else None


def _strip_internal_trace_output_keys(output: dict[str, Any]) -> dict[str, Any]:
    """Remove in-process keys (e.g. ``_tts_finalized``) before sending output to Langfuse."""
    return {k: v for k, v in output.items() if not str(k).startswith("_")}


def _snapshot_call_turn_fields_from_output(output: dict[str, Any]) -> dict[str, Any]:
    """Persist turn metadata so reconciliation can restore the full ``call_turn`` output shape."""
    fields: dict[str, Any] = {
        "agent_name": _normalize_trace_agent_name(output.get("agent_name")),
        "global_memory": (
            dict(output["global_memory"])
            if isinstance(output.get("global_memory"), dict)
            else {}
        ),
        "module_memory": (
            dict(output["module_memory"])
            if isinstance(output.get("module_memory"), dict)
            else {}
        ),
    }
    if output.get("classification") is not None:
        fields["classification"] = output["classification"]
    if output.get("classification_reason") is not None:
        fields["classification_reason"] = output["classification_reason"]
    if output.get("duration_ms") is not None:
        fields["duration_ms"] = output["duration_ms"]
    if "conversation_history" in output:
        fields["conversation_history"] = output.get("conversation_history") or ""
    return fields


def _merge_call_turn_output_for_langfuse(
    stored: dict[str, Any] | None,
    fields: dict[str, Any] | None,
    *,
    response: str,
    streamed: str,
    truncated: bool,
) -> dict[str, Any]:
    """
    Build the standard ``call_turn`` Langfuse output dict.

    Merges the last committed output with the field snapshot from :func:`end_turn_trace`
    so TTS reconciliation preserves ``global_memory``, ``module_memory``, and
    ``classification`` on interrupted turns.
    """
    base = _strip_internal_trace_output_keys(dict(stored or {}))
    ctx = dict(fields or {})
    base_agent = _normalize_trace_agent_name(base.get("agent_name"))
    ctx_agent = _normalize_trace_agent_name(ctx.get("agent_name"))
    # Prefer agent_name on the committed trace output; ``fields`` can be stale after
    # ``end_pending_trace_safely`` (e.g. connector intro) when a new empty-input trace
    # (``wait_flag``, silence nudge) did not refresh ``_ENV_KEY_LAST_TRACE_FIELDS``.
    out: dict[str, Any] = {
        "response": response,
        "agent_name": _normalize_trace_agent_name(base_agent or ctx_agent),
        "global_memory": (
            dict(ctx["global_memory"])
            if isinstance(ctx.get("global_memory"), dict)
            else dict(base["global_memory"])
            if isinstance(base.get("global_memory"), dict)
            else {}
        ),
        "module_memory": (
            dict(ctx["module_memory"])
            if isinstance(ctx.get("module_memory"), dict)
            else dict(base["module_memory"])
            if isinstance(base.get("module_memory"), dict)
            else {}
        ),
    }
    for key in ("classification", "classification_reason", "duration_ms", "conversation_history"):
        val = ctx[key] if key in ctx else base.get(key)
        if val is not None:
            out[key] = val
    if truncated or base.get("interrupted"):
        out["interrupted"] = True
    if truncated and streamed and response != streamed:
        out["llm_streamed_response"] = streamed
    return out


def end_pending_trace_safely(
    env: Any,
    *,
    delivered_text: str | None = None,
    on_call_end: bool = False,
) -> None:
    """End any speech-bearing trace whose ``.end()`` was deferred pending TTS reconciliation.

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
            root.update(output=merged)
            try:
                root.update_trace(output=merged)
            except Exception:
                pass
        if pending_end_ns is not None:
            root.end(end_time=int(pending_end_ns))
        else:
            root.end()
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
        root.update(output=merged)
        try:
            root.update_trace(output=merged)
        except Exception:
            pass
    except Exception:
        return
    _set_env(env, _ENV_KEY_LAST_TRACE_OUTPUT, merged)


def finalize_traces_on_call_end(env: Any, event: Any | None = None) -> None:
    """
    Close all Langfuse observations when a call ends (manual hangup, remote disconnect).

    1. Commit any in-flight ``call_turn`` still on ``_ENV_KEY_CURRENT_TRACE``.
    2. Reconcile the last committed turn with TTS text from ``CallEnded.history`` when present.
    3. End any trace still awaiting ``AgentTurnEnded`` (deferred ``root.end()``).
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
    helpers), but its underlying span's ``.end()`` is **deferred** because Langfuse
    v4 silently drops ``update()`` calls after ``end()`` (see
    ``langfuse._client.span.LangfuseObservationWrapper.update`` lines 628-629).
    This function rewrites ``output.response`` to match what the user heard, then
    actually ends the span using the originally-computed ``end_time_ns`` so the
    Langfuse latency display still matches "perceived response latency"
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
    delivered = strip_tts_speed_ssml_prefix((delivered_text or "").strip())
    streamed = strip_tts_speed_ssml_prefix((last_output.get("response") or "").strip())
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
    meta: dict[str, Any] = {
        "tts_delivered_chars": len(delivered),
        "llm_streamed_chars": len(streamed),
    }
    if truncated:
        meta["interrupted"] = True
        meta["tts_truncated"] = True
    try:
        _apply_trace_correlating_attributes(root, env, trace_name="call_turn")
        # Always push the merged output so interrupted turns keep memory/classification.
        root.update(output=new_output, metadata=meta)
        try:
            root.update_trace(output=new_output, metadata=meta)
        except Exception:
            pass
        pending_end_ns = _get(env, _ENV_KEY_LAST_TRACE_PENDING_END_NS)
        if pending_end_ns is not None:
            root.end(end_time=int(pending_end_ns))
        else:
            root.end()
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
        root.update(output=new_output)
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
    client = _get_client()
    if not client:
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
        # Store for retrieval by end_turn_trace when deciding to carry forward.
        _set_env(env, _ENV_KEY_TURN_USER_INPUT, user_input)
        normalized_agent_name = _normalize_trace_agent_name(agent_name)
        receiving = normalized_agent_name
        if receiving:
            _set_env(env, _ENV_KEY_TURN_RECEIVING_AGENT_NAME, receiving)

        user_turn_ended_ts = time.perf_counter()
        turn_trace_start_ns = time.time_ns()
        # Defer trace input until :func:`end_turn_trace` so merged consecutive user
        # turns appear as one string, not multiple Langfuse input revisions.
        root = client.start_observation(
            name="call_turn",
            input=_call_turn_input_payload("", normalized_agent_name, env=env),
            as_type="span",
        )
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
    if not root:
        return
    try:
        input_guard_span = root.start_observation(
            name="input_guard",
            input=_lf_io(
                {
                    "user_text": (user_text or "")[:500],
                    "agent_name": agent_name or "",
                },
                env,
                agent_name=agent_name,
            ),
            as_type="span",
        )
        if prompt_label:
            _set_env(env, _ENV_KEY_INPUT_GUARD_PROMPT_LABEL, prompt_label)
        gen = input_guard_span.start_observation(
            name="input_guard_generation",
            input=_with_prompt_labels({"prompt": ""}, prompt_label=prompt_label, env=env),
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
                gen.update(
                    input=_with_prompt_labels({"prompt": md.strip()}, prompt_label=ig_label)
                )
            except Exception:
                pass
        elif prompt_text and isinstance(prompt_text, str) and prompt_text.strip():
            try:
                gen.update(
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
        gen.update(
            output=classification_result,
            model=llm_usage.get("model") if llm_usage and isinstance(llm_usage.get("model"), str) else None,
            usage_details=usage_details,
            cost_details=cost_details,
        )
        dm = _duration_ms_from_usage(llm_usage)
        if dm is not None:
            try:
                gen.update(metadata={"duration_ms": float(dm)})
            except (TypeError, ValueError):
                pass
        gen.end()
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
            input_guard_span.update(output=out, metadata=ig_meta)
        else:
            input_guard_span.update(output=out)
        input_guard_span.end()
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
        try:
            from src.logging.tracing_eval_context import record_input_guard_for_eval

            record_input_guard_for_eval(env, classification_result, prompt_text)
        except Exception:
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
    try:
        gen = root.start_observation(
            name="agent_turn",
            input=_with_prompt_labels(
                {"agent_name": agent_name or "", "prompt": prompt or ""},
                prompt_label=pl,
                tool_usage_label=tul,
                acknowledgement_instructions_label=ail,
                connector_instructions_label=cil,
                role_play_prompt_labels=rp,
                env=env,
            ),
            as_type="generation",
        )
        try:
            setattr(
                gen,
                _LF_AGENT_GEN_START_NS_ATTR,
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
        end_upd: dict[str, Any] = {"output": output_text or ""}
        model_name = (
            llm_usage.get("model") if llm_usage and isinstance(llm_usage.get("model"), str) else None
        )
        if model_name:
            end_upd["model"] = model_name
        if usage_details is not None:
            end_upd["usage_details"] = usage_details
        if cost_details is not None:
            end_upd["cost_details"] = cost_details
        gen.update(**end_upd)
        try:
            from src.llm_usage_capture import get_agent_llm_stream_duration_ms as _stream_ms

            stream_ms = _stream_ms(env)
        except Exception:
            stream_ms = None
        dm = stream_ms if stream_ms is not None else _duration_ms_from_usage(llm_usage)
        if dm is None and not is_agent_chat_invoked_this_turn(env):
            dm = 0.0
        if dm is not None:
            try:
                gen.update(metadata={"duration_ms": float(dm)})
            except (TypeError, ValueError):
                pass
        gen_start = getattr(gen, _LF_AGENT_GEN_START_NS_ATTR, None)
        end_ns = _end_time_ns_from_start_and_duration_ms(
            gen_start if isinstance(gen_start, int) else None, dm
        )
        if end_ns is not None:
            gen.end(end_time=end_ns)
        else:
            gen.end()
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
    """Clear Langfuse attrs from the Line LlmAgent and any wrapper chain (see ``bind_langfuse_to_llm_agent``)."""
    try:
        from src.llm_usage_capture import clear_langfuse_llm_agent_attrs

        clear_langfuse_llm_agent_attrs(agent)
    except Exception:
        pass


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
    try:
        from src.logging.tracing_eval_context import record_turn_system_prompt

        record_turn_system_prompt(env, prompt_text)
    except Exception:
        pass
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
        input_guard_span = root.start_observation(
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
                    gen = input_guard_span.start_observation(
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
                        usage_details=usage_details,
                        cost_details=cost_details,
                    )
                    gen.update(output=classification_result)
                    dm = _duration_ms_from_usage(llm_usage)
                    if dm is not None:
                        try:
                            gen.update(metadata={"duration_ms": float(dm)})
                        except (TypeError, ValueError):
                            pass
                    gen.end()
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
            input_guard_span.update(output=out, metadata=ig_meta2)
        else:
            input_guard_span.update(output=out)
        input_guard_span.end()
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
    return f"_langfuse_tool_{seq}"


def _start_normal_tool_observation(root: Any, tool_name: str, tool_args: dict[str, Any]) -> Any:
    """Create the Langfuse observation for non-LLM tools: ``as_type=\"tool\"`` (visible as tool)."""
    display = _normalize_tool_name_for_langfuse(tool_name) or (tool_name or "").strip() or "tool"
    return root.start_observation(
        name=display,
        input=tool_args,
        as_type="tool",
    )


def _start_llm_tool_observation(root: Any, tool_name: str, tool_args: dict[str, Any]) -> Any:
    """Create the outer observation for follow-up / retry: ``as_type=\"generation\"`` (tokens/cost on end)."""
    display = _normalize_tool_name_for_langfuse(tool_name) or (tool_name or "").strip() or "tool"
    return root.start_observation(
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
    tool_span.update(**upd)
    start_ns = tool_start if isinstance(tool_start, int) else None
    end_time_ns = _end_time_ns_from_start_and_duration_ms(start_ns, td)
    if end_time_ns is not None:
        tool_span.end(end_time=end_time_ns)
    else:
        tool_span.end()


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
    tool_span.update(**upd)
    start_ns = tool_start if isinstance(tool_start, int) else None
    end_time_ns = _end_time_ns_from_start_and_duration_ms(start_ns, td)
    if end_time_ns is not None:
        tool_span.end(end_time=end_time_ns)
    else:
        tool_span.end()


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
    """Ensure ``_langfuse_tool_spans`` has an entry for ``tool_call_id`` (after resolve).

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
        gen = tool_span.start_observation(
            name=f"{_normalize_tool_name_for_langfuse(tool_name) or tool_name}_generation",
            input=_with_prompt_labels(
                {"system_prompt": (system_prompt or "")[:200000]},
                prompt_label=prompt_label,
            ),
            as_type="generation",
        )
        try:
            setattr(gen, _LF_TOOL_GEN_START_NS_ATTR, time.time_ns())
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
        gen.update(
            output=output_text or "",
            model=llm_usage.get("model") if llm_usage and isinstance(llm_usage.get("model"), str) else None,
            usage_details=usage_details,
            cost_details=cost_details,
        )
        dm = _inner_llm_duration_ms(llm_usage)
        if dm is not None:
            try:
                gen.update(metadata={"duration_ms": float(dm)})
            except (TypeError, ValueError):
                pass
        gen_start = getattr(gen, _LF_TOOL_GEN_START_NS_ATTR, None)
        end_ns = _end_time_ns_from_start_and_duration_ms(
            gen_start if isinstance(gen_start, int) else None, dm
        )
        if end_ns is not None:
            gen.end(end_time=end_ns)
        else:
            gen.end()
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
        gen.end()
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
            setattr(tool_span, _LF_TOOL_START_NS_ATTR, time.time_ns())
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
            span_output.update(output_extra)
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
        tool_start = getattr(tool_span, _LF_TOOL_START_NS_ATTR, None)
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
        try:
            from src.logging.tracing_eval_context import record_tool_span_for_eval

            record_tool_span_for_eval(env, tool_name, result, tool_args)
        except Exception:
            pass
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
        span = root.start_observation(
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
            span.update(
                output=_lf_io({"error": str(error)[:800]}, env),
                metadata=meta,
            )
        else:
            meta["ok"] = True
            out = dict(output) if output else {}
            span.update(output=_lf_io(out, env), metadata=meta)
        span.end()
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
            span_output.update(output_extra)
        tool_start_ns = time.time_ns()
        if _tool_has_llm_child_generation(tool_name):
            tool_span = _start_llm_tool_observation(root, tool_name, tool_args)
        else:
            tool_span = _start_normal_tool_observation(root, tool_name, tool_args)
        try:
            setattr(tool_span, _LF_TOOL_START_NS_ATTR, tool_start_ns)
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
        span = root.start_observation(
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
        span.update(
            output=labeled_output
            if (pl or tul or ail or cil or rp)
            else prompt_text
        )
        span.end()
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
        gen = root.start_observation(
            name="agent_turn",
            input=_with_prompt_labels(
                {"agent_name": agent_name, "prompt": prompt_text or ""},
                prompt_label=pl,
                tool_usage_label=tul,
                acknowledgement_instructions_label=ail,
                connector_instructions_label=cil,
                role_play_prompt_labels=rp,
            ),
            as_type="generation",
            model=llm_usage.get("model") if llm_usage and isinstance(llm_usage.get("model"), str) else None,
            usage_details=usage_details,
            cost_details=cost_details,
        )
        try:
            setattr(gen, _LF_AGENT_GEN_START_NS_ATTR, gen_start_ns)
        except Exception:
            pass
        gen.update(output=output_text or "")
        try:
            from src.llm_usage_capture import get_agent_llm_stream_duration_ms as _stream_ms

            stream_ms = _stream_ms(env)
        except Exception:
            stream_ms = None
        dm = stream_ms if stream_ms is not None else _duration_ms_from_usage(llm_usage)
        if dm is not None:
            try:
                gen.update(metadata={"duration_ms": float(dm)})
            except (TypeError, ValueError):
                pass
        end_ns = _end_time_ns_from_start_and_duration_ms(gen_start_ns, dm)
        if end_ns is not None:
            gen.end(end_time=end_ns)
        else:
            gen.end()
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
        span = root.start_observation(
            name="tool_prompt",
            input=_with_prompt_labels(
                {"agent_id": agent_id, "tool_name": tool_name},
                prompt_label=prompt_label,
            ),
            as_type="span",
        )
        span.update(
            output=_with_prompt_labels({"prompt": prompt_text}, prompt_label=prompt_label)
            if prompt_label
            else prompt_text
        )
        span.end()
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
    span duration matches that interval in the Langfuse UI.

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
        turn_ms = compute_turn_latency_ms(env)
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
        trace_meta: dict[str, Any] = {}
        if interrupted:
            trace_meta["interrupted"] = True
        if turn_ms is not None:
            output["duration_ms"] = round(turn_ms, 2)
            trace_meta["duration_ms"] = float(turn_ms)
        if trace_meta:
            root.update(metadata=trace_meta)
        if interrupted:
            _apply_trace_correlating_attributes(root, env, trace_name="call_turn")
        stored_input = (_get(env, _ENV_KEY_TURN_USER_INPUT) or "").strip()
        input_agent_name = (
            (_get(env, _ENV_KEY_TURN_RECEIVING_AGENT_NAME) or "").strip()
            or normalized_agent_name
            or (_get(env, _ENV_KEY_CURRENT_AGENT_NAME) or "").strip()
        )
        if stored_input or input_agent_name:
            try:
                root.update(
                    input=_call_turn_input_payload(stored_input, input_agent_name, env=env)
                )
            except Exception:
                pass
        root.update(output=output)
        # NOTE: root.end() is deferred until reconcile_last_trace_with_tts_delivery
        # runs on AgentTurnEnded. Langfuse v4 spans stop accepting attribute
        # updates the moment .end() is called (otel span no longer recording —
        # see langfuse._client.span.LangfuseObservationWrapper.update lines
        # 628-629), which would silently drop the TTS-delivered response we
        # need to write. The originally-computed end_time_ns (≈ first agent
        # speech) is stashed on env so the eventual end() call preserves the
        # intended Langfuse latency display.
        _set_env(env, _ENV_KEY_LAST_TRACE_PENDING_END_NS, end_time_ns)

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
    client = _get_client()
    if not client:
        return None
    try:
        root = _get(env, _ENV_KEY_CURRENT_TRACE) if env is not None else None
        if root is None and env is not None:
            root = _get(env, _ENV_KEY_AGENT_INTRO_OPEN_ROOT)
        inp: dict[str, Any] = _with_prompt_labels(
            {
                "agent_name": agent_name or "",
                "system_prompt": (system_prompt or "")[:120000],
            },
            prompt_label=prompt_label,
        )
        model_name = model if isinstance(model, str) and model.strip() else None
        if root:
            gen = root.start_observation(
                name="question_delivery_generation",
                input=inp,
                as_type="generation",
                model=model_name,
            )
        else:
            gen = client.start_observation(
                name="question_delivery_generation",
                input=inp,
                as_type="generation",
                model=model_name,
            )
            if env is not None:
                _apply_trace_correlating_attributes(
                    gen,
                    env,
                    trace_name="call_turn",
                )
        try:
            setattr(gen, _LF_TOOL_GEN_START_NS_ATTR, time.time_ns())
        except Exception:
            pass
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
    """
    if gen is None:
        return
    try:
        model_name = (
            llm_usage.get("model")
            if llm_usage and isinstance(llm_usage.get("model"), str)
            else None
        )
        if error:
            gen.update(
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
        upd: dict[str, Any] = {
            "output": (raw_output or "")[:120000],
            "model": model_name,
        }
        if usage_details is not None:
            upd["usage_details"] = usage_details
        if cost_details is not None:
            upd["cost_details"] = cost_details
        if meta:
            upd["metadata"] = meta
        gen.update(**upd)
        gen_start = getattr(gen, _LF_TOOL_GEN_START_NS_ATTR, None)
        end_ns = _end_time_ns_from_start_and_duration_ms(
            gen_start if isinstance(gen_start, int) else None,
            dm,
        )
        if end_ns is not None:
            gen.end(end_time=end_ns)
        else:
            gen.end()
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
        gen_kw: dict[str, Any] = {
            "name": span_name,
            "input": _with_prompt_labels(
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
            "as_type": "generation",
            "model": llm_usage.get("model") if isinstance(llm_usage.get("model"), str) else None,
        }
        if usage_details is not None:
            gen_kw["usage_details"] = usage_details
        if cost_details is not None:
            gen_kw["cost_details"] = cost_details
        gen = root.start_observation(**gen_kw)
        meta: dict[str, Any] = {"build_time": True}
        if dm is not None:
            try:
                meta["duration_ms"] = float(dm)
            except (TypeError, ValueError):
                pass
        gen.update(output=(output_text or "")[:120000], metadata=meta)
        end_ns = _end_time_ns_from_start_and_duration_ms(gen_start_ns, dm)
        if end_ns is not None:
            gen.end(end_time=end_ns)
        else:
            gen.end()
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
        qd_span = root.start_observation(
            name="question_delivery",
            input={"agent_name": agent_name},
            as_type="span",
        )
        qd_span.update(output={"text": text})
        qd_span.end()
    except Exception:
        pass


def log_question_delivery_trace(
    env: Any,
    question_text: str,
    *,
    agent_name: str = "",
    conversation_history: str | None = None,
    llm_usage: LLMUsageDict | None = None,
    system_prompt: str | None = None,
    global_memory: dict[str, Any] | None = None,
    module_memory: dict[str, Any] | None = None,
    role_play_prompt_labels: dict[str, str] | None = None,
    prompt_label: str | None = None,
    tool_usage_label: str | None = None,
    acknowledgement_instructions_label: str | None = None,
    connector_instructions_label: str | None = None,
) -> None:
    """Log a call_turn trace for a question delivered with no preceding user turn.

    This helper exists for rare cases where an agent delivers a question without a user turn
    immediately preceding it, so there is no active ``call_turn`` trace on env. It creates a
    ``call_turn`` trace with ``input.input = ""`` (no user spoke) and records the question.

    The spoken question text is recorded as a child ``question_delivery`` **span** (not the
    root) and also as ``output.response`` on the trace — matching the standard call_turn
    output shape so evals can read it via the same ``.response`` field.

    Covers role-play without pre ``flag_wait``. When the Take button gate is used, opener spans
    are logged under :func:`log_wait_flag_trace` instead (see
    :func:`stash_role_play_opening_trace_for_wait_flag`).
    """
    client = _get_client()
    if not client:
        return
    session_id = _get_session_id(env)
    if not session_id:
        return
    text = (question_text or "").strip()
    if not text:
        return
    if role_play_prompt_labels:
        set_role_play_prompt_labels_on_env(env, role_play_prompt_labels)
    # Defensive: close any prior speech-bearing trace awaiting reconciliation.
    end_pending_trace_safely(env)
    try:
        # No user spoke before this trace → user-perceived latency is 0 ms.
        # Pin end_time to start_ns so the Langfuse UI Latency renders as 0 ms.
        start_ns = time.time_ns()
        normalized_agent_name = _normalize_trace_agent_name(agent_name)
        root = client.start_observation(
            name="call_turn",
            input=_call_turn_input_payload("", normalized_agent_name, env=env),  # empty = no user spoke
            as_type="span",
        )
        _apply_trace_correlating_attributes(
            root,
            env,
            trace_name="call_turn",
        )

        if llm_usage:
            _attach_build_time_llm_generation_span(
                root,
                env,
                span_name="role_play_opening_generation",
                llm_usage=llm_usage,
                system_prompt=system_prompt or "",
                output_text=text,
                agent_name=normalized_agent_name,
                prompt_label=prompt_label,
                tool_usage_label=tool_usage_label,
                acknowledgement_instructions_label=acknowledgement_instructions_label,
                connector_instructions_label=connector_instructions_label,
                role_play_prompt_labels=role_play_prompt_labels,
            )

        # question_delivery is a child SPAN under the call_turn root — not the root itself.
        qd_span = root.start_observation(
            name="question_delivery",
            input=_lf_io({"agent_name": normalized_agent_name}, env),
            as_type="span",
        )
        qd_span.update(output=_lf_io({"text": text}, env, agent_name=normalized_agent_name))
        qd_span.end()

        qd_out = _call_turn_output_payload(
            text,
            normalized_agent_name,
            env=env,
            global_memory=global_memory,
            module_memory=module_memory,
            duration_ms=0.0,
        )
        _attach_conversation_history_to_output(qd_out, env, conversation_history)
        if qd_out.get("conversation_history"):
            _set_env(env, _ENV_KEY_LATEST_CONVERSATION_HISTORY, qd_out["conversation_history"])
        root.update(output=qd_out, metadata={"duration_ms": 0.0})
        _set_env(env, _ENV_KEY_LAST_TRACE_FIELDS, _snapshot_call_turn_fields_from_output(qd_out))
        _set_env(env, _ENV_KEY_CURRENT_AGENT_NAME, normalized_agent_name)
        # Defer root.end() until AgentTurnEnded reconciliation. pending_end_ns =
        # start_ns gives a 0-ms user-perceived latency (consistent with all
        # no-user-speech ``call_turn`` traces).
        _set_env(env, _ENV_KEY_LAST_TRACE_REF, root)
        _set_env(env, _ENV_KEY_LAST_TRACE_OUTPUT, dict(qd_out))
        _set_env(env, _ENV_KEY_LAST_TRACE_PENDING_END_NS, start_ns)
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
    client = _get_client()
    if not client:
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
        root = client.start_observation(
            name="call_turn",
            input=_call_turn_input_payload("", normalized_agent_name, env=env),  # empty input = no user spoke
            as_type="span",
        )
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
        root.update(output=nudge_out, metadata={"duration_ms": 0.0})
        # Defer root.end() until AgentTurnEnded reconciliation. pending_end_ns =
        # start_ns gives a 0-ms user-perceived latency for the silence nudge.
        _set_env(env, _ENV_KEY_LAST_TRACE_REF, root)
        _set_env(env, _ENV_KEY_LAST_TRACE_OUTPUT, dict(nudge_out))
        _set_env(env, _ENV_KEY_LAST_TRACE_FIELDS, _snapshot_call_turn_fields_from_output(nudge_out))
        _set_env(env, _ENV_KEY_LAST_TRACE_PENDING_END_NS, start_ns)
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

    Fires after the inner agent finishes speaking the static ``introduction`` (post ``CallStarted``).
    There is no user speech on this trace; user-perceived latency is 0 ms.

    When :func:`stash_role_play_opening_trace_for_wait_flag` ran on ``CallStarted``, nests
    ``role_play_opening_generation`` (build-time opener LLM: tokens, cost, latency) and
    ``question_delivery`` under this ``wait_flag`` root so opener observability is not split
    across two traces.
    """
    client = _get_client()
    if not client:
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
        root = client.start_observation(
            name="wait_flag",
            input=_call_turn_input_payload("", normalized_agent_name, env=env),
            as_type="span",
        )
        _apply_trace_correlating_attributes(
            root,
            env,
            trace_name="call_turn",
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
        if wait_out.get("conversation_history"):
            _set_env(env, _ENV_KEY_LATEST_CONVERSATION_HISTORY, wait_out["conversation_history"])
        root.update(output=wait_out, metadata={"duration_ms": 0.0})
        # Defer root.end() until AgentTurnEnded reconciliation. pending_end_ns =
        # start_ns gives a 0-ms user-perceived latency for the wait-flag trace.
        _set_env(env, _ENV_KEY_LAST_TRACE_REF, root)
        _set_env(env, _ENV_KEY_LAST_TRACE_OUTPUT, dict(wait_out))
        _set_env(env, _ENV_KEY_LAST_TRACE_FIELDS, _snapshot_call_turn_fields_from_output(wait_out))
        _set_env(env, _ENV_KEY_LAST_TRACE_PENDING_END_NS, start_ns)
        _set_env(env, _ENV_KEY_CURRENT_AGENT_NAME, normalized_agent_name)
    except Exception:
        pass


def flush() -> None:
    """Flush the Langfuse client. Call on CallEnded."""
    client = _get_client()
    if client:
        try:
            client.flush()
        except Exception:
            pass
