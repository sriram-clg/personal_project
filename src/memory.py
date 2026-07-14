"""
Global memory: shared across all nodes/edges (company_context, agent_capabilities, candidate_intro_info).
Module memory: per-question agent (followup_count, retry_count, followup_count_max, retry_count_max,
retry_reason_* observability counters for ask_retry / ask_retry_role_play,
last_user_speak_duration_sec, question_params snapshot of the question config for module nodes only).
Also stores merged-connector retry fields on the first question agent when a connector block
was merged into that agent.

Global memory is inferred from company_config (company_context, agent_capabilities) and
candidate_intro_info is updated only via the store_candidate_info tool. These three remain
constant for the whole flow. Module memory is freshly created for each agent in a module chain.
last_user_speak_duration_sec is set each turn by the guard from env (DurationAwareAgent) for use by
language-module tools (e.g. check_user_speaking_duration).
"""

from __future__ import annotations

import copy
import json
from typing import Any

from src.speech_text import join_speech_chunks
from src.logging.flow_logger import (
    log_global_memory_initialized,
    log_module_memory_initialized,
    log_module_memory_updated,
)

# ─── Global memory keys (shared for entire flow) ─────────────────────────────
KEY_COMPANY_CONTEXT = "company_context"
KEY_AGENT_CAPABILITIES = "agent_capabilities"
KEY_CANDIDATE_INTRO_INFO = "candidate_intro_info"
# Flow structure (natural-language text) for retry logic. Stored in global memory; parseable (includes node_id per section).
KEY_FLOW_STRUCTURE = "flow_structure"
# Current position in the flow; set by the guard on global memory each turn for retry/LLM context.
KEY_CURRENT_NODE_ID = "current_node_id"
KEY_CURRENT_QUESTION_ID = "current_question_id"
# Multi-branch routing: map routing_key (e.g. KO question id) -> int branch code; updated via store_flow_routing.
KEY_FLOW_ROUTING = "flow_routing"
# Cumulative interview transcript (agent:/user: lines) for question delivery / ice_breaking & knock_out; appended by
# GuardedLlmAgent (all module turns) and AutoHandoffConnectorAgent (connector intro and any connector LLM replies).
KEY_INTERVIEW_TRANSCRIPT = "interview_transcript"
# Backward-compatible alias (same key value in global_memory).
KEY_KNOCKOUT_SECTION_TRANSCRIPT = KEY_INTERVIEW_TRANSCRIPT

# Latest completed user utterance (UserTurnEnded); used to stitch transcript for question_delivery on CallStarted
# when merged history has not yet committed that turn.
KEY_LAST_USER_UTTERANCE = "last_user_utterance"

# ─── Module memory keys (fresh per question agent in a module chain) ─────────
KEY_FOLLOWUP_COUNT = "followup_count"
KEY_RETRY_COUNT = "retry_count"
KEY_FOLLOWUP_COUNT_MAX = "followup_count_max"
KEY_RETRY_COUNT_MAX = "retry_count_max"
# Retries while the candidate interrupts during merged connector delivery (first question only).
KEY_CONNECTOR_RETRY_COUNT = "connector_retry_count"
KEY_CONNECTOR_RETRY_COUNT_MAX = "connector_retry_count_max"
# Merged connector script spoken before the first question (first question agent only).
KEY_MERGED_CONNECTOR_DELIVERY = "merged_connector_delivery"
# Question / opener spoken after the merged connector (first question with merged connector only).
KEY_FIRST_QUESTION_BODY_WITHOUT_CONNECTOR = "first_question_body_without_connector"
# Role-play safety retries (``ask_retry_role_play``); separate from interview ``retry_count``.
KEY_ROLE_PLAY_RETRY_COUNT = "role_play_retry_count"
KEY_ROLE_PLAY_RETRY_COUNT_MAX = "role_play_retry_count_max"
# Consecutive role-play retries without an in-character advancing turn between them.
KEY_ROLE_PLAY_RETRY_CONSECUTIVE_COUNT = "role_play_retry_consecutive_count"
KEY_ROLE_PLAY_RETRY_CONSECUTIVE_COUNT_MAX = "role_play_retry_consecutive_count_max"
# Per-turn flags for resetting consecutive retries after an in-character advancing turn.
KEY_ROLE_PLAY_PREV_TURN_HAD_RETRY = "role_play_prev_turn_had_retry"
KEY_ROLE_PLAY_THIS_TURN_HAD_RETRY = "role_play_this_turn_had_retry"
# Observability only: which guard/silence class drove retries (updated with retry_count / role_play_retry_count).
KEY_RETRY_REASON_SILENCE_COUNT = "retry_reason_silence_count"
KEY_RETRY_REASON_OFF_TOPIC_COUNT = "retry_reason_off_topic_count"
KEY_RETRY_REASON_INJECTION_COUNT = "retry_reason_injection_count"
# Set each turn by GuardedLlmAgent from env (DurationAwareAgent); used by language-module check_user_speaking_duration.
KEY_LAST_USER_SPEAK_DURATION_SEC = "last_user_speak_duration_sec"
# Last agent message before the current user turn; set by GuardedLlmAgent for ask_followup / ask_retry prompts.
KEY_LAST_AGENT_TEXT = "last_agent_text"
# For fixed/selective followup types: 1-based indices of follow_up_list items already asked (so we only offer unasked).
KEY_FOLLOWUPS_ASKED = "followups_asked"
# Full question entry from flow config (content, control, etc.) for this agent; not set for connector agents.
KEY_QUESTION_PARAMS = "question_params"
# Module description from the connector node's delivery.content preceding this module; available to retry tool LLM.
KEY_MODULE_DESCRIPTION = "module_description"
# Set when handoff instruction was appended to inner LLM system prompt after content-policy fallback + exhausted retries.
KEY_CONTENT_POLICY_HANDOFF_INSTR_APPLIED = "content_policy_handoff_instr_applied"

# Keys used inside candidate_intro_info when storing via store_candidate_info
CANDIDATE_NAME = "candidate_name"
CANDIDATE_EDUCATION = "education"
CANDIDATE_SPECIALIZATION = "specialization"
CANDIDATE_WORK_EXPERIENCE = "work_experience"

DEFAULT_COUNT = 0


def make_global_memory(
    company_context: dict[str, Any],
    agent_capabilities: dict[str, Any],
    candidate_intro_info: dict[str, Any],
) -> dict[str, Any]:
    """
    Build global memory shared by all nodes and edges. Inferred from company_config:
    company_context, agent_capabilities; candidate_intro_info is updated only via
    store_candidate_info and remains the same reference for the whole flow.
    """
    candidate_intro_keys = (
        list(candidate_intro_info.keys())
        if isinstance(candidate_intro_info, dict)
        else []
    )
    log_global_memory_initialized(candidate_intro_keys=candidate_intro_keys)
    return {
        KEY_COMPANY_CONTEXT: company_context,
        KEY_AGENT_CAPABILITIES: agent_capabilities,
        KEY_CANDIDATE_INTRO_INFO: candidate_intro_info,
        KEY_FLOW_STRUCTURE: "",
        KEY_CURRENT_NODE_ID: "",
        KEY_CURRENT_QUESTION_ID: "",
        KEY_FLOW_ROUTING: {},
        KEY_INTERVIEW_TRANSCRIPT: "",
        KEY_LAST_USER_UTTERANCE: "",
    }


def make_module_memory(
    followup_count_max: int = 0,
    retry_count_max: int = 0,
    *,
    role_play_retry_consecutive_max: int | None = None,
    question_params: dict[str, Any] | None = None,
    module_description: str = "",
    connector_retry_count_max: int = 0,
    merged_connector_delivery: str = "",
) -> dict[str, Any]:
    """
    Build module memory for one question agent. Fresh for each agent in a module chain.
    Holds followup/retry counts (initialized to 0), their max limits, and
    last_user_speak_duration_sec (set each turn by the guard from env).
    When ``question_params`` is set, stores a deep copy of the question config dict
    under KEY_QUESTION_PARAMS (module nodes only; connector agents do not use this).
    When ``module_description`` is set, stores the connector delivery content for the module
    (merged text when multiple consecutive connectors precede the section).

    When ``connector_retry_count_max`` > 0 (first question with a merged connector), the
    ``ask_retry`` tool may use ``retry_context='during_connector'`` against
    ``KEY_CONNECTOR_RETRY_COUNT``. The factory sets ``KEY_FIRST_QUESTION_BODY_WITHOUT_CONNECTOR``
    on that agent so connector-phase retries can instruct verbatim repetition without an extra LLM.
    """
    log_module_memory_initialized(
        followup_count_max=followup_count_max,
        retry_count_max=retry_count_max,
        has_question_params=question_params is not None,
    )
    try:
        cr_max = max(0, int(connector_retry_count_max))
    except (TypeError, ValueError):
        cr_max = 0
    if role_play_retry_consecutive_max is None:
        rp_consec_max = retry_count_max
    else:
        try:
            rp_consec_max = max(0, int(role_play_retry_consecutive_max))
        except (TypeError, ValueError):
            rp_consec_max = retry_count_max
    if retry_count_max > 0:
        rp_consec_max = min(rp_consec_max, retry_count_max)
    out: dict[str, Any] = {
        KEY_FOLLOWUP_COUNT: DEFAULT_COUNT,
        KEY_RETRY_COUNT: DEFAULT_COUNT,
        KEY_FOLLOWUP_COUNT_MAX: followup_count_max,
        KEY_RETRY_COUNT_MAX: retry_count_max,
        KEY_ROLE_PLAY_RETRY_COUNT: DEFAULT_COUNT,
        KEY_ROLE_PLAY_RETRY_COUNT_MAX: retry_count_max,
        KEY_ROLE_PLAY_RETRY_CONSECUTIVE_COUNT: DEFAULT_COUNT,
        KEY_ROLE_PLAY_RETRY_CONSECUTIVE_COUNT_MAX: rp_consec_max,
        KEY_ROLE_PLAY_PREV_TURN_HAD_RETRY: False,
        KEY_ROLE_PLAY_THIS_TURN_HAD_RETRY: False,
        KEY_RETRY_REASON_SILENCE_COUNT: DEFAULT_COUNT,
        KEY_RETRY_REASON_OFF_TOPIC_COUNT: DEFAULT_COUNT,
        KEY_RETRY_REASON_INJECTION_COUNT: DEFAULT_COUNT,
        KEY_LAST_USER_SPEAK_DURATION_SEC: None,
        KEY_FOLLOWUPS_ASKED: [],
        KEY_MODULE_DESCRIPTION: module_description or "",
        KEY_CONNECTOR_RETRY_COUNT: DEFAULT_COUNT,
        KEY_CONNECTOR_RETRY_COUNT_MAX: cr_max,
        KEY_MERGED_CONNECTOR_DELIVERY: (merged_connector_delivery or "").strip(),
    }
    if question_params is not None:
        out[KEY_QUESTION_PARAMS] = copy.deepcopy(question_params)
    return out


def retry_reason_bucket(classification: str, user_response: str) -> str | None:
    """
    Map guard/tool classification and user transcript hints to a retry breakdown bucket.
    Returns ``silence``, ``off_topic``, ``injection``, or ``None`` when unknown.
    """
    c = (classification or "").strip().lower()
    u = (user_response or "").strip().lower()
    if "injection" in c or "prompt_injection" in c or "jailbreak" in c or "jail break" in c:
        return "injection"
    if "off_topic" in c or "off-topic" in c or c == "ignore":
        return "off_topic"
    if "silence" in c:
        return "silence"
    for marker in ("(empty or silence)", "(silence timeout)", "(silence)"):
        if marker in u:
            return "silence"
    return None


def increment_retry_reason_breakdown(
    module_memory: dict[str, Any] | None,
    classification: str,
    user_response: str,
) -> None:
    """Increment one observability counter when a retry tool records an allowed retry."""
    if not module_memory or not isinstance(module_memory, dict):
        return
    bucket = retry_reason_bucket(classification, user_response)
    if bucket is None:
        return
    key = {
        "silence": KEY_RETRY_REASON_SILENCE_COUNT,
        "off_topic": KEY_RETRY_REASON_OFF_TOPIC_COUNT,
        "injection": KEY_RETRY_REASON_INJECTION_COUNT,
    }[bucket]
    prev = module_memory.get(key)
    try:
        n = int(prev) if prev is not None else 0
    except (TypeError, ValueError):
        n = 0
    module_memory[key] = n + 1
    log_module_memory_updated(key, previous_value=prev, new_value=module_memory[key])


def increment_retry_count_on_content_policy_fallback(module_memory: dict[str, Any] | None) -> None:
    """
    Increment ``retry_count`` when a LiteLLM content-policy fallback line is spoken or returned
    for this question agent (same key as ``ask_retry`` / ``accept_candidate_question``).
    """
    if not module_memory or not isinstance(module_memory, dict):
        return
    prev = module_memory.get(KEY_RETRY_COUNT)
    try:
        count = int(prev) if prev is not None else 0
    except (TypeError, ValueError):
        count = 0
    module_memory[KEY_RETRY_COUNT] = count + 1
    log_module_memory_updated(
        KEY_RETRY_COUNT, previous_value=prev, new_value=module_memory[KEY_RETRY_COUNT]
    )
    # Align with input_guard: content-policy failures are treated as injection-class for metrics.
    increment_retry_reason_breakdown(module_memory, "injection", "")


def interview_transcript_from_merged_history(merged: list[Any] | None) -> str:
    """
    Build ``user:`` / ``agent:`` lines from merged SDK+local history (chronological order).

    Consecutive ``AgentTextSent`` / ``UserTextSent`` chunks from streaming TTS or partial
    recognition are concatenated into one line per speaker turn (no extra spaces between chunks).
    """
    from line.events import AgentTextSent, UserTextSent

    if not merged:
        return ""
    lines: list[str] = []
    current_role: str | None = None
    current_parts: list[str] = []

    def flush() -> None:
        nonlocal current_role, current_parts
        if current_role and current_parts:
            text = join_speech_chunks(current_parts)
            if text:
                lines.append(f"{current_role}: {json.dumps(text)}")
        current_role = None
        current_parts = []

    for ev in merged:
        if isinstance(ev, UserTextSent):
            t = str(getattr(ev, "content", "") or "")
            if not t:
                continue
            if current_role != "user":
                flush()
                current_role = "user"
            current_parts.append(t)
        elif isinstance(ev, AgentTextSent):
            t = str(getattr(ev, "content", "") or "")
            if not t:
                continue
            if current_role != "agent":
                flush()
                current_role = "agent"
            current_parts.append(t)
        else:
            flush()

    flush()
    return "\n".join(lines)


def merged_event_to_interview_transcript(
    event: Any,
    inner_llm_agent: Any,
    *,
    global_memory: dict[str, Any] | None = None,
) -> str:
    """
    Merge event.history with inner LlmAgent local history (same merge as handoff persistence)
    and return ``agent:`` / ``user:`` interview transcript lines.

    ``global_memory`` is kept for call-site compatibility; it is not used.
    """
    _ = global_memory
    from src.db.serialize import build_full_history_for_storage

    input_hist = getattr(event, "history", None) or []
    history_obj = getattr(inner_llm_agent, "history", None) if inner_llm_agent is not None else None
    if history_obj is not None:
        local_hist = getattr(history_obj, "_local_history", None) or []
        current_id = getattr(history_obj, "_current_event_id", "") or ""
        merged = build_full_history_for_storage(input_hist, local_hist, current_id)
    else:
        merged = build_full_history_for_storage(input_hist, [], "")
    return interview_transcript_from_merged_history(merged).strip()


def sync_interview_transcript_from_merged_history(
    global_memory: dict[str, Any] | None,
    event: Any,
    inner_llm_agent: Any,
) -> None:
    """Replace KEY_INTERVIEW_TRANSCRIPT with merged SDK+local history (``agent:`` / ``user:`` lines)."""
    if not global_memory:
        return
    text = merged_event_to_interview_transcript(
        event, inner_llm_agent, global_memory=global_memory
    )
    if text:
        global_memory[KEY_INTERVIEW_TRANSCRIPT] = text


def append_interview_transcript_turn(
    global_memory: dict[str, Any] | None,
    *,
    user_text: str | None = None,
    agent_text: str | None = None,
) -> None:
    """Append user and/or agent lines using the same format as merged-history sync."""
    if not global_memory:
        return
    parts: list[str] = []
    if user_text is not None and str(user_text).strip():
        u = str(user_text).strip()
        parts.append(f"user: {json.dumps(u)}")
    if agent_text is not None and str(agent_text).strip():
        a = str(agent_text).strip()
        parts.append(f"agent: {json.dumps(a)}")
    if not parts:
        return
    block = "\n".join(parts)
    prev = (global_memory.get(KEY_INTERVIEW_TRANSCRIPT) or "").strip()
    global_memory[KEY_INTERVIEW_TRANSCRIPT] = f"{prev}\n{block}" if prev else block


def get_followup_retry_limits(question_spec: dict[str, Any]) -> tuple[int, int]:
    """
    Extract followup_count_max and retry_count_max from question spec.
    Returns (followup_count_max, retry_count_max); default 0 when not present.
    """
    control = question_spec.get("control") or {}
    followup_cfg = control.get("followup") or {}
    retry_cfg = control.get("retry_policy") or {}
    followup_max = followup_cfg.get("max_followups", DEFAULT_COUNT)
    retry_max = retry_cfg.get("max_retries", DEFAULT_COUNT)
    if not isinstance(followup_max, int):
        followup_max = DEFAULT_COUNT
    if not isinstance(retry_max, int):
        retry_max = DEFAULT_COUNT
    return followup_max, retry_max


def get_role_play_retry_consecutive_max(question_spec: dict[str, Any], retry_max: int) -> int:
    """
    Extract ``max_retries_continuous`` from ``control.retry_policy``.
    Defaults to ``retry_max`` when unset so existing flows behave unchanged.
    """
    if retry_max <= 0:
        return 0
    retry_cfg = (question_spec.get("control") or {}).get("retry_policy") or {}
    val = retry_cfg.get("max_retries_continuous", retry_max)
    if not isinstance(val, int):
        return retry_max
    return max(0, min(val, retry_max))


def reset_role_play_consecutive_retry_count(module_memory: dict[str, Any] | None) -> None:
    """Reset consecutive role-play retry counter after an in-character advancing turn."""
    if not module_memory or not isinstance(module_memory, dict):
        return
    prev = module_memory.get(KEY_ROLE_PLAY_RETRY_CONSECUTIVE_COUNT)
    if prev in (None, 0, DEFAULT_COUNT):
        return
    module_memory[KEY_ROLE_PLAY_RETRY_CONSECUTIVE_COUNT] = DEFAULT_COUNT
    log_module_memory_updated(
        KEY_ROLE_PLAY_RETRY_CONSECUTIVE_COUNT,
        previous_value=prev,
        new_value=DEFAULT_COUNT,
    )


def begin_role_play_user_turn(module_memory: dict[str, Any] | None) -> None:
    """Prepare role-play module memory at the start of a candidate turn."""
    if not module_memory or not isinstance(module_memory, dict):
        return
    if not module_memory.get(KEY_ROLE_PLAY_PREV_TURN_HAD_RETRY):
        reset_role_play_consecutive_retry_count(module_memory)
    module_memory[KEY_ROLE_PLAY_THIS_TURN_HAD_RETRY] = False


def end_role_play_user_turn(module_memory: dict[str, Any] | None) -> None:
    """Finalize role-play per-turn retry flags after the agent turn completes."""
    if not module_memory or not isinstance(module_memory, dict):
        return
    module_memory[KEY_ROLE_PLAY_PREV_TURN_HAD_RETRY] = bool(
        module_memory.get(KEY_ROLE_PLAY_THIS_TURN_HAD_RETRY)
    )


def mark_role_play_retry_this_turn(module_memory: dict[str, Any] | None) -> None:
    """Record that ``ask_retry_role_play`` ran on the current candidate turn."""
    if not module_memory or not isinstance(module_memory, dict):
        return
    module_memory[KEY_ROLE_PLAY_THIS_TURN_HAD_RETRY] = True


def role_play_retries_exhausted(module_memory: dict[str, Any] | None) -> bool:
    """True when total or consecutive role-play retry limits are reached."""
    if not module_memory or not isinstance(module_memory, dict):
        return False

    def _at_max(count_key: str, max_key: str) -> bool:
        try:
            c = int(module_memory.get(count_key)) if module_memory.get(count_key) is not None else 0
        except (TypeError, ValueError):
            c = 0
        try:
            m = int(module_memory.get(max_key)) if module_memory.get(max_key) is not None else 0
        except (TypeError, ValueError):
            m = 0
        return m > 0 and c >= m

    return _at_max(KEY_ROLE_PLAY_RETRY_COUNT, KEY_ROLE_PLAY_RETRY_COUNT_MAX) or _at_max(
        KEY_ROLE_PLAY_RETRY_CONSECUTIVE_COUNT,
        KEY_ROLE_PLAY_RETRY_CONSECUTIVE_COUNT_MAX,
    )


ROLE_PLAY_MSG_NO_RETRIES = (
    "No retries allowed! Immediately call next_question or next_section and handoff to the next agent."
)
ROLE_PLAY_MSG_MAX_RETRIES = (
    "Maximum retries hit! Immediately call next_question or next_section and handoff to the next agent."
)
ROLE_PLAY_MSG_MAX_CONSECUTIVE_RETRIES = (
    "Maximum consecutive retries hit! Immediately call next_question or next_section and handoff to the next agent."
)


def _int_from_module_memory(mod_mem: dict[str, Any], key: str, default: int = 0) -> int:
    try:
        return int(mod_mem.get(key, default))
    except (TypeError, ValueError):
        return default


def compute_role_play_retry_result(
    mod_mem: dict[str, Any],
    user_response: str,
    classification: str,
) -> str:
    """Update role-play retry counters and return the system instruction for the agent."""
    count = _int_from_module_memory(mod_mem, KEY_ROLE_PLAY_RETRY_COUNT)
    max_allowed = _int_from_module_memory(mod_mem, KEY_ROLE_PLAY_RETRY_COUNT_MAX)
    consecutive_count = _int_from_module_memory(mod_mem, KEY_ROLE_PLAY_RETRY_CONSECUTIVE_COUNT)
    consecutive_max = _int_from_module_memory(mod_mem, KEY_ROLE_PLAY_RETRY_CONSECUTIVE_COUNT_MAX)

    if max_allowed <= 0:
        return ROLE_PLAY_MSG_NO_RETRIES
    if count >= max_allowed:
        return ROLE_PLAY_MSG_MAX_RETRIES
    if consecutive_max > 0 and consecutive_count >= consecutive_max:
        return ROLE_PLAY_MSG_MAX_CONSECUTIVE_RETRIES

    mark_role_play_retry_this_turn(mod_mem)
    mod_mem[KEY_ROLE_PLAY_RETRY_COUNT] = count + 1
    log_module_memory_updated(
        KEY_ROLE_PLAY_RETRY_COUNT, previous_value=count, new_value=mod_mem[KEY_ROLE_PLAY_RETRY_COUNT]
    )
    mod_mem[KEY_ROLE_PLAY_RETRY_CONSECUTIVE_COUNT] = consecutive_count + 1
    log_module_memory_updated(
        KEY_ROLE_PLAY_RETRY_CONSECUTIVE_COUNT,
        previous_value=consecutive_count,
        new_value=mod_mem[KEY_ROLE_PLAY_RETRY_CONSECUTIVE_COUNT],
    )
    increment_retry_reason_breakdown(mod_mem, classification, user_response)

    n = mod_mem[KEY_ROLE_PLAY_RETRY_COUNT]
    c = mod_mem[KEY_ROLE_PLAY_RETRY_CONSECUTIVE_COUNT]
    consec_part = (
        f", {c} of {consecutive_max} consecutive"
        if consecutive_max > 0 and consecutive_max < max_allowed
        else ""
    )
    return (
        f"Role-play safety retry recorded ({n} of {max_allowed} total{consec_part}). "
        "Stay in character; respond naturally to redirect back to the scenario. "
        "Do not mention tools, retries, or classifications. "
        "This tool did not produce a scripted line to read verbatim."
    )
