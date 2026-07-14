"""
Attach brandy_eval_engine LLM judge inputs to each ``call_turn`` trace output.

Fields that cannot be inferred from per-turn ``global_memory`` / ``module_memory`` alone
(``assessment_context``, node-scoped config, ``screening_results``, ``module_tools``) are
registered once per session on the call-scoped env and copied onto every committed trace
under ``eval_context``.
"""

from __future__ import annotations

import copy
import json
import logging
import re
from typing import Any

from src.logging.tracing_node_type import _cursors_registry, _node_types_registry
from src.memory import (
    KEY_CANDIDATE_INTRO_INFO,
    KEY_CURRENT_NODE_ID,
    KEY_CURRENT_QUESTION_ID,
    KEY_FLOW_ROUTING,
)

_logger = logging.getLogger(__name__)

# Session-scoped (set once in ``register_session_eval_context_on_env``).
_ENV_KEY_ASSESSMENT_CONTEXT = "_trace_eval_assessment_context"
_ENV_KEY_MODULE_TOOLS_MAP = "_trace_eval_module_tools_map"
_ENV_KEY_SESSION_METADATA = "_trace_eval_session_metadata"
_ENV_KEY_TURN_SNAPSHOT = "_trace_eval_turn_snapshot"
_ENV_KEY_PRIOR_TURN_SNAPSHOT = "_trace_eval_prior_turn_snapshot"
_ENV_KEY_CONVERSATION_HISTORY_BEFORE = "_trace_eval_conversation_history_before"

# Nested object on ``call_turn`` output (and trace metadata mirror).
KEY_EVAL_CONTEXT = "eval_context"
KEY_SCORER_DATA = "scorer_data"

# Judge variables available directly on the span (do not duplicate in ``scorer_data``).
# Scorers should reference these paths in Braintrust prompt templates.
SPAN_NATIVE_JUDGE_PATHS: dict[str, str] = {
    "user_message": "input.input",
    "user_response": "input.input",
    "agent_response": "output.response",
    "agent_visible_response": "output.response",
    "agent_name": "output.agent_name",
    "trace_name": "metadata.trace_name",
    "guardrails_classification": "output.classification",
    "followup_count": "output.module_memory.followup_count",
    "followup_count_max": "output.module_memory.followup_count_max",
    "retry_count": "output.module_memory.retry_count",
    "retry_count_max": "output.module_memory.retry_count_max",
    "supported_languages": "output.eval_context.supported_languages",
    "assessment_context": "output.eval_context.assessment_context",
    "assessment_context_node_scoped": "output.eval_context.assessment_context_node_scoped",
    "screening_results": "output.eval_context.screening_results",
    "module_tools": "output.eval_context.module_tools",
    "conversation_history_before": "output.eval_context.conversation_history_before",
    "turn_system_prompt": "output.eval_context.turn_system_prompt",
    "input_guard_generation_json": "output.eval_context.input_guard_json",
    "followup_tool_response": "output.eval_context.followup_tool_response",
    "ask_retry_result": "output.eval_context.ask_retry_result",
    "retry_context": "output.eval_context.retry_context",
    "question_text": "output.eval_context.question_text",
    "rubrics": "output.eval_context.rubrics",
    "rubrics_context": "output.eval_context.rubrics",
    "retry_policy_json": "output.eval_context.retry_policy_json",
    "persona_context": "output.eval_context.persona_context",
    "user_word_count": "output.eval_context.user_word_count",
    "original_question": "output.eval_context.previous_turn.original_question",
    "previous_agent_response": "output.eval_context.previous_turn.agent_response",
}

# Supplement-only keys on ``output.scorer_data`` (not available elsewhere on the span).
SCORER_DATA_SUPPLEMENT_KEYS: tuple[str, ...] = (
    "trace_bundle",
    "tool_response",
)


def _env_get(env: Any, key: str) -> Any:
    if env is None:
        return None
    if hasattr(env, "get") and callable(env.get):
        try:
            return env.get(key)
        except Exception:
            pass
    return getattr(env, key, None)


def _env_set(env: Any, key: str, value: Any) -> None:
    if env is None:
        return
    if hasattr(env, "__setitem__"):
        env[key] = value
    else:
        setattr(env, key, value)


def register_session_eval_context_on_env(
    env: Any,
    *,
    company_config_raw: dict[str, Any],
    module_tools_map: dict[str, list[str]] | None = None,
) -> None:
    """Store full interview config and module tool map for per-trace eval_context attachment."""
    if env is None:
        return
    raw = copy.deepcopy(company_config_raw) if isinstance(company_config_raw, dict) else {}
    tools = (
        {str(k): list(v) for k, v in module_tools_map.items()}
        if isinstance(module_tools_map, dict)
        else {}
    )
    _env_set(env, _ENV_KEY_ASSESSMENT_CONTEXT, raw)
    _env_set(env, _ENV_KEY_MODULE_TOOLS_MAP, tools)
    _env_set(env, _ENV_KEY_SESSION_METADATA, build_session_eval_metadata(raw))


def build_slim_flow_config(company_config_raw: dict[str, Any]) -> dict[str, Any]:
    """Compact flow topology for session-level trajectory evals (includes ``nodes`` for scorers)."""
    flow = company_config_raw.get("flow")
    if not isinstance(flow, dict):
        flow = company_config_raw
    nodes = company_config_raw.get("nodes")
    node_ids = sorted(nodes.keys()) if isinstance(nodes, dict) else []
    edges = flow.get("edges") if isinstance(flow, dict) else company_config_raw.get("edges")
    nodes_out: dict[str, Any] = {}
    if isinstance(nodes, dict):
        for nid, node in nodes.items():
            if isinstance(node, dict):
                nodes_out[str(nid)] = copy.deepcopy(node)
    return {
        "flow_id": company_config_raw.get("flow_id"),
        "start_node": flow.get("start_node") if isinstance(flow, dict) else company_config_raw.get("start_node"),
        "end_node": flow.get("end_node") if isinstance(flow, dict) else company_config_raw.get("end_node"),
        "edges": edges if isinstance(edges, list) else [],
        "node_ids": node_ids,
        "nodes": nodes_out,
    }


def build_session_eval_metadata(company_config_raw: dict[str, Any]) -> dict[str, Any]:
    caps = company_config_raw.get("agent_capabilities")
    persona = json.dumps(caps, ensure_ascii=False, default=str) if isinstance(caps, dict) else ""
    langs = company_config_raw.get("supported_languages")
    return {
        "flow_config": build_slim_flow_config(company_config_raw),
        "persona_context": persona,
        "supported_languages": list(langs) if isinstance(langs, list) else [],
        "repetition_filler_max_count": company_config_raw.get("repetition_filler_max_count", 5),
    }


def get_session_eval_metadata(env: Any) -> dict[str, Any]:
    raw = _env_get(env, _ENV_KEY_SESSION_METADATA)
    return dict(raw) if isinstance(raw, dict) else {}


def stash_conversation_history_before_for_turn(env: Any, history: str = "") -> None:
    """Store transcript excluding the current turn (for ``conversation_history_before``)."""
    if env is None:
        return
    _env_set(env, _ENV_KEY_CONVERSATION_HISTORY_BEFORE, (history or "").strip())


def conversation_history_before_for_turn(env: Any) -> str:
    raw = _env_get(env, _ENV_KEY_CONVERSATION_HISTORY_BEFORE)
    return str(raw).strip() if raw is not None else ""


def record_prior_turn_for_eval(
    env: Any,
    *,
    agent_response: str,
    original_question: str,
) -> None:
    """Stash prior turn fields for followup/retry decision judges on the next ``call_turn``."""
    if env is None:
        return
    _env_set(
        env,
        _ENV_KEY_PRIOR_TURN_SNAPSHOT,
        {
            "agent_response": (agent_response or "").strip(),
            "original_question": (original_question or "").strip(),
        },
    )


def _prior_turn_snapshot(env: Any) -> dict[str, Any]:
    raw = _env_get(env, _ENV_KEY_PRIOR_TURN_SNAPSHOT)
    return dict(raw) if isinstance(raw, dict) else {}


def build_session_eval_metadata_for_span(
    env: Any,
    global_memory: dict[str, Any] | None,
) -> dict[str, Any]:
    """Session-level eval metadata for ``call.session`` (deterministic + session LLM judges)."""
    base = get_session_eval_metadata(env)
    gm = global_memory if isinstance(global_memory, dict) else {}
    tools_map = _env_get(env, _ENV_KEY_MODULE_TOOLS_MAP)
    intro = gm.get(KEY_CANDIDATE_INTRO_INFO)
    intro_json = ""
    if isinstance(intro, dict) and intro:
        try:
            intro_json = json.dumps(intro, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            intro_json = str(intro)
    return {
        "flow_config": base.get("flow_config") or {},
        "persona_context": base.get("persona_context") or "",
        "supported_languages": base.get("supported_languages") or [],
        "repetition_filler_max_count": base.get("repetition_filler_max_count", 5),
        "screening_results": screening_results_from_global_memory(gm),
        "module_tools_map": copy.deepcopy(tools_map) if isinstance(tools_map, dict) else {},
        "candidate_intro_info_json": intro_json,
    }


def _turn_snapshot(env: Any) -> dict[str, Any]:
    raw = _env_get(env, _ENV_KEY_TURN_SNAPSHOT)
    if not isinstance(raw, dict):
        raw = {}
        _env_set(env, _ENV_KEY_TURN_SNAPSHOT, raw)
    return raw


def clear_turn_eval_snapshot(env: Any) -> None:
    _env_set(env, _ENV_KEY_TURN_SNAPSHOT, {})


def record_turn_system_prompt(env: Any, prompt: str) -> None:
    if env is None:
        return
    p = (prompt or "").strip()
    if p:
        snap = _turn_snapshot(env)
        snap["turn_system_prompt"] = p[:120000]


def record_input_guard_for_eval(env: Any, classification_result: Any, prompt_text: str = "") -> None:
    if env is None:
        return
    snap = _turn_snapshot(env)
    payload: dict[str, Any] = {}
    if isinstance(classification_result, dict):
        payload = dict(classification_result)
    else:
        payload = {"classification_result": classification_result}
    if prompt_text.strip():
        payload["prompt"] = prompt_text.strip()
    try:
        snap["input_guard_json"] = json.dumps(payload, ensure_ascii=False, default=str)[:50000]
    except (TypeError, ValueError):
        snap["input_guard_json"] = str(payload)[:50000]
    record_child_span_for_eval(
        env,
        name="input_guard_generation",
        span_type="GENERATION",
        output=classification_result,
        level="DEFAULT",
        input={"prompt": prompt_text.strip()} if prompt_text.strip() else None,
    )


def record_tool_span_for_eval(
    env: Any,
    tool_name: str,
    result: Any,
    tool_args: dict[str, Any] | None = None,
) -> None:
    if env is None:
        return
    name = (tool_name or "").strip().lower()
    snap = _turn_snapshot(env)
    if name == "ask_followup":
        snap["has_ask_followup"] = True
        try:
            snap["followup_tool_response"] = json.dumps(result, ensure_ascii=False, default=str)[:50000]
        except (TypeError, ValueError):
            snap["followup_tool_response"] = str(result)[:50000]
    elif name == "ask_retry":
        snap["has_ask_retry"] = True
        try:
            snap["ask_retry_result"] = json.dumps(result, ensure_ascii=False, default=str)[:50000]
        except (TypeError, ValueError):
            snap["ask_retry_result"] = str(result)[:50000]
        if isinstance(tool_args, dict):
            try:
                snap["retry_context"] = json.dumps(tool_args, ensure_ascii=False, default=str)[:20000]
            except (TypeError, ValueError):
                snap["retry_context"] = str(tool_args)[:20000]
    record_child_span_for_eval(
        env,
        name=name or tool_name,
        span_type="TOOL",
        output=result,
        level="DEFAULT",
    )


def record_child_span_for_eval(
    env: Any,
    *,
    name: str,
    span_type: str,
    output: Any = None,
    level: str = "DEFAULT",
    input: Any = None,
) -> None:
    """Append a nested span summary for graceful-degradation ``trace_bundle`` evals."""
    if env is None:
        return
    snap = _turn_snapshot(env)
    children = snap.get("child_span_summaries")
    if not isinstance(children, list):
        children = []
        snap["child_span_summaries"] = children
    entry: dict[str, Any] = {
        "name": (name or "").strip(),
        "type": (span_type or "SPAN").strip().upper(),
        "output": output,
        "level": (level or "DEFAULT").strip().upper(),
    }
    if input is not None:
        entry["input"] = input
    children.append(entry)


def build_trace_bundle(
    *,
    trace_name: str,
    input_payload: dict[str, Any] | None,
    output_payload: dict[str, Any] | None,
    child_summaries: list[dict[str, Any]] | None,
) -> str:
    """Flatten call_turn I/O + nested span summaries (offline eval parity)."""
    parts: list[str] = [f"trace_name={trace_name}"]
    parts.append(json.dumps(input_payload or {}, ensure_ascii=False, default=str))
    parts.append(json.dumps(output_payload or {}, ensure_ascii=False, default=str))
    for child in child_summaries or []:
        if isinstance(child, dict):
            parts.append(json.dumps(child, ensure_ascii=False, default=str))
    return "\n---\n".join(parts)


def _module_type_is_role_play(module_type: Any) -> bool:
    if module_type is None:
        return False
    compact = re.sub(r"[\s\-_]+", "", str(module_type).strip().lower())
    return "roleplay" in compact


def is_role_play_turn(
    *,
    node_type: str | None,
    input_agent_name: str,
    output_agent_name: str,
    eval_ctx: dict[str, Any] | None,
) -> bool:
    nt = (node_type or "").strip().lower()
    if nt == "role_play" or "role_play" in nt or "roleplay" in nt:
        return True
    node = (eval_ctx or {}).get("assessment_context_node_scoped")
    if isinstance(node, dict):
        nc = node.get("node_config")
        if isinstance(nc, dict) and _module_type_is_role_play(nc.get("module_type")):
            return True
    for name in (input_agent_name, output_agent_name):
        lower = (name or "").lower()
        if "role_play" in lower or "roleplay" in lower:
            return True
    return False


def _question_entry(
    company_config_raw: dict[str, Any],
    node_id: str | None,
    question_id: str | None,
) -> dict[str, Any] | None:
    if not node_id or not question_id:
        return None
    nodes = company_config_raw.get("nodes")
    if not isinstance(nodes, dict):
        return None
    node = nodes.get(node_id)
    if not isinstance(node, dict):
        return None
    cfg = node.get("config")
    if not isinstance(cfg, dict):
        return None
    qs = cfg.get("questions")
    if not isinstance(qs, dict):
        return None
    q = qs.get(str(question_id))
    return q if isinstance(q, dict) else None


def question_text_from_eval(
    company_config_raw: dict[str, Any],
    *,
    global_memory: dict[str, Any] | None,
    agent_name: str,
) -> str:
    gm = global_memory if isinstance(global_memory, dict) else {}
    qid = gm.get(KEY_CURRENT_QUESTION_ID)
    if qid is None or not str(qid).strip():
        return ""
    nodes = company_config_raw.get("nodes")
    node_ids = set(nodes.keys()) if isinstance(nodes, dict) else set()
    nid = resolve_flow_node_id_for_eval(agent_name, gm, env=None)
    if not nid and agent_name and node_ids:
        nid = _longest_flow_node_id_for_agent_name(agent_name, node_ids)
    q = _question_entry(company_config_raw, nid, str(qid).strip())
    if not q:
        return ""
    content = q.get("content")
    if not isinstance(content, dict):
        return ""
    qt = content.get("question_text")
    return str(qt).strip() if qt is not None else ""


def rubrics_json_from_eval(
    company_config_raw: dict[str, Any],
    *,
    global_memory: dict[str, Any] | None,
    agent_name: str,
) -> str:
    gm = global_memory if isinstance(global_memory, dict) else {}
    qid = gm.get(KEY_CURRENT_QUESTION_ID)
    if qid is None:
        return "{}"
    nodes = company_config_raw.get("nodes")
    node_ids = set(nodes.keys()) if isinstance(nodes, dict) else set()
    nid = resolve_flow_node_id_for_eval(agent_name, gm, env=None)
    if not nid and agent_name and node_ids:
        nid = _longest_flow_node_id_for_agent_name(agent_name, node_ids)
    q = _question_entry(company_config_raw, nid, str(qid).strip())
    if not q:
        return "{}"
    ctrl = q.get("control")
    if not isinstance(ctrl, dict):
        return "{}"
    fu = ctrl.get("followup")
    if not isinstance(fu, dict):
        return "{}"
    rubrics = fu.get("rubrics")
    if rubrics is None:
        return "{}"
    return json.dumps(rubrics, ensure_ascii=False, default=str)


def retry_policy_json_from_eval(
    company_config_raw: dict[str, Any],
    *,
    global_memory: dict[str, Any] | None,
    agent_name: str,
) -> str:
    gm = global_memory if isinstance(global_memory, dict) else {}
    qid = gm.get(KEY_CURRENT_QUESTION_ID)
    nodes = company_config_raw.get("nodes")
    node_ids = set(nodes.keys()) if isinstance(nodes, dict) else set()
    nid = resolve_flow_node_id_for_eval(agent_name, gm, env=None)
    if not nid and agent_name and node_ids:
        nid = _longest_flow_node_id_for_agent_name(agent_name, node_ids)
    q = _question_entry(company_config_raw, nid, str(qid).strip() if qid is not None else "")
    if not q:
        return "{}"
    ctrl = q.get("control")
    if not isinstance(ctrl, dict):
        return "{}"
    rp = ctrl.get("retry_policy")
    if rp is None:
        return "{}"
    return json.dumps(rp, ensure_ascii=False, default=str)


def enrich_eval_context_for_turn(
    eval_ctx: dict[str, Any],
    *,
    env: Any,
    global_memory: dict[str, Any] | None,
    input_agent_name: str,
    output_agent_name: str,
    user_input: str,
    conversation_history_before: str,
) -> None:
    """Add per-turn judge fields used by Braintrust scorers."""
    raw_cfg = eval_ctx.get("assessment_context")
    if not isinstance(raw_cfg, dict):
        raw_cfg = _env_get(env, _ENV_KEY_ASSESSMENT_CONTEXT) or {}
    gm = global_memory if isinstance(global_memory, dict) else {}
    agent = output_agent_name or input_agent_name
    snap = _env_get(env, _ENV_KEY_TURN_SNAPSHOT)
    snap = snap if isinstance(snap, dict) else {}

    eval_ctx["conversation_history_before"] = conversation_history_before
    eval_ctx["turn_system_prompt"] = str(snap.get("turn_system_prompt") or "")
    eval_ctx["input_guard_json"] = str(snap.get("input_guard_json") or "")
    eval_ctx["followup_tool_response"] = str(snap.get("followup_tool_response") or "")
    eval_ctx["ask_retry_result"] = str(snap.get("ask_retry_result") or "")
    eval_ctx["retry_context"] = str(snap.get("retry_context") or "")
    eval_ctx["question_text"] = question_text_from_eval(raw_cfg, global_memory=gm, agent_name=agent)
    eval_ctx["rubrics"] = rubrics_json_from_eval(raw_cfg, global_memory=gm, agent_name=agent)
    eval_ctx["retry_policy_json"] = retry_policy_json_from_eval(raw_cfg, global_memory=gm, agent_name=agent)
    caps = raw_cfg.get("agent_capabilities")
    eval_ctx["persona_context"] = (
        json.dumps(caps, ensure_ascii=False, default=str) if isinstance(caps, dict) else ""
    )
    u = (user_input or "").strip()
    eval_ctx["user_word_count"] = str(len(u.split())) if u else "0"
    prior = _prior_turn_snapshot(env)
    if prior:
        eval_ctx["previous_turn"] = dict(prior)


def _tool_response_from_eval_context(eval_ctx: dict[str, Any]) -> str:
    fu = str(eval_ctx.get("followup_tool_response") or "").strip()
    if fu:
        return fu
    return str(eval_ctx.get("ask_retry_result") or "")


def _compact_scorer_data(raw: dict[str, str]) -> dict[str, str]:
    """Drop empty supplement entries so ``scorer_data`` stays minimal."""
    return {k: v for k, v in raw.items() if v not in ("", "{}", "[]")}


def build_scorer_data(
    eval_ctx: dict[str, Any],
    *,
    trace_bundle: str = "",
    prior_turn: dict[str, Any] | None = None,
) -> dict[str, str]:
    """
    Supplement-only judge bundle for ``output.scorer_data``.

    Span-native variables live on ``input`` / ``output`` / ``metadata`` / ``output.eval_context``
    — see :data:`SPAN_NATIVE_JUDGE_PATHS`. This dict holds denormalized extras only.
    """
    _ = prior_turn  # prior-turn fields live on ``output.eval_context.previous_turn``
    raw = {
        "trace_bundle": trace_bundle,
        "tool_response": _tool_response_from_eval_context(eval_ctx),
    }
    return _compact_scorer_data(raw)


def build_scorer_inputs(
    eval_ctx: dict[str, Any],
    *,
    user_input: str = "",
    agent_response: str = "",
    trace_bundle: str = "",
    agent_visible_response: str = "",
    agent_name: str = "",
    classification: str | None = None,
    module_memory: dict[str, Any] | None = None,
    prior_turn: dict[str, Any] | None = None,
) -> dict[str, str]:
    """Deprecated: use :func:`build_scorer_data` (supplement-only; no span duplicates)."""
    _ = (
        user_input,
        agent_response,
        agent_visible_response,
        agent_name,
        classification,
        module_memory,
    )
    return build_scorer_data(eval_ctx, trace_bundle=trace_bundle, prior_turn=prior_turn)


def refresh_scorer_inputs_for_response(output: dict[str, Any], response: str) -> None:
    """Sync top-level ``response`` / ``agent_response`` after TTS reconciliation."""
    if not isinstance(output, dict):
        return
    resp = (response or "").strip()
    output["response"] = resp
    output["agent_response"] = resp


def build_filter_metadata(
    *,
    eval_ctx: dict[str, Any] | None,
    node_type: str | None,
    input_agent_name: str,
    output_agent_name: str,
    user_input: str,
    tags: list[str] | None,
    turn_snapshot: dict[str, Any] | None,
) -> dict[str, Any]:
    snap = turn_snapshot if isinstance(turn_snapshot, dict) else {}
    tag_set = {str(t).strip().lower() for t in (tags or []) if str(t).strip()}
    is_intro = not (user_input or "").strip() and "silence_nudge" not in tag_set and "wait_flag" not in tag_set
    tools = (eval_ctx or {}).get("module_tools_for_input_agent") or []
    has_fu = bool(snap.get("has_ask_followup")) or "ask_followup" in tools
    has_re = bool(snap.get("has_ask_retry")) or "ask_retry" in tools
    in_a = (input_agent_name or "").strip()
    out_a = (output_agent_name or "").strip()
    return {
        "is_role_play": is_role_play_turn(
            node_type=node_type,
            input_agent_name=in_a,
            output_agent_name=out_a,
            eval_ctx=eval_ctx,
        ),
        "is_intro_turn": is_intro,
        "is_handoff": bool(in_a and out_a and in_a != out_a),
        "has_ask_followup": has_fu,
        "has_ask_retry": has_re,
    }


def screening_results_from_global_memory(global_memory: dict[str, Any] | None) -> dict[str, int]:
    """
    Runtime knockout / branch routing for eval decision-point matching.

    Mirrors ``FlowEvals.context['screening_results']``: question/routing keys to integer branch codes.
    Sourced from ``global_memory.flow_routing`` (updated via ``store_flow_routing``).
    """
    if not isinstance(global_memory, dict):
        return {}
    raw = global_memory.get(KEY_FLOW_ROUTING)
    if not isinstance(raw, dict):
        return {}
    out: dict[str, int] = {}
    for k, v in raw.items():
        key = str(k).strip()
        if not key:
            continue
        try:
            out[key] = int(v)
        except (TypeError, ValueError):
            continue
    return out


def _longest_flow_node_id_for_agent_name(agent_name: str, node_ids: set[str]) -> str | None:
    if not agent_name or not node_ids:
        return None
    best: str | None = None
    for nid in node_ids:
        if agent_name == nid or agent_name.startswith(nid + "_"):
            if best is None or len(nid) > len(best):
                best = nid
    return best


def resolve_flow_node_id_for_eval(
    agent_name: str,
    global_memory: dict[str, Any] | None,
    *,
    env: Any | None = None,
) -> str | None:
    """Resolve flow node id from ``current_node_id``, trace cursors, or ``agent_name`` prefix."""
    gm = global_memory if isinstance(global_memory, dict) else {}
    cid = gm.get(KEY_CURRENT_NODE_ID)
    if isinstance(cid, str) and cid.strip():
        return cid.strip()

    an = (agent_name or "").strip()
    if an:
        cursors = _cursors_registry(env, gm)
        cur = cursors.get(an)
        if isinstance(cur, dict):
            nid = (cur.get("node_id") or "").strip()
            if nid:
                return nid

    nodes = (_env_get(env, _ENV_KEY_ASSESSMENT_CONTEXT) or {}).get("nodes")
    node_ids = set(nodes.keys()) if isinstance(nodes, dict) else set()
    if an and node_ids:
        return _longest_flow_node_id_for_agent_name(an, node_ids)
    return None


def _effective_module_id_from_node_entry(node_entry: dict[str, Any] | None) -> str:
    if not isinstance(node_entry, dict):
        return ""
    cfg = node_entry.get("config")
    if isinstance(cfg, dict):
        mid = cfg.get("module_id")
        if isinstance(mid, str) and mid.strip():
            return mid.strip()
    mt = node_entry.get("module_type")
    return str(mt).strip() if mt is not None else ""


def build_node_scoped_assessment_context(
    company_config_raw: dict[str, Any],
    *,
    global_memory: dict[str, Any] | None,
    agent_name: str,
    env: Any | None = None,
) -> dict[str, Any]:
    """
    Compact node bundle aligned with brandy ``build_node_scoped_assessment_context``.

    Includes full ``node_config`` for the resolved flow node (all questions on that module).
    """
    nodes = company_config_raw.get("nodes")
    node_map: dict[str, Any] = nodes if isinstance(nodes, dict) else {}
    resolved_id = resolve_flow_node_id_for_eval(agent_name, global_memory, env=env)
    node_entry = node_map.get(resolved_id) if resolved_id else None

    bundle: dict[str, Any] = {
        "current_node_id": resolved_id,
        "node_config": copy.deepcopy(node_entry) if isinstance(node_entry, dict) else None,
        "company_context": company_config_raw.get("company_context"),
        "agent_capabilities": company_config_raw.get("agent_capabilities"),
    }
    gm = global_memory if isinstance(global_memory, dict) else {}
    qid = gm.get(KEY_CURRENT_QUESTION_ID)
    if qid is not None and str(qid).strip():
        bundle["current_question_id"] = str(qid).strip()
    return bundle


def module_tools_for_agent(
    company_config_raw: dict[str, Any],
    module_tools_map: dict[str, list[str]],
    agent_name: str,
    *,
    global_memory: dict[str, Any] | None,
    env: Any | None = None,
) -> list[str]:
    """Tool ids for the module behind *agent_name* (``module_tools_wrappers.json`` key)."""
    nodes = company_config_raw.get("nodes")
    if not isinstance(nodes, dict):
        return []
    nid = resolve_flow_node_id_for_eval(agent_name, global_memory, env=env)
    if not nid:
        return []
    node_entry = nodes.get(nid)
    if not isinstance(node_entry, dict):
        return []
    mid = _effective_module_id_from_node_entry(node_entry)
    if not mid:
        return []
    tools = module_tools_map.get(mid)
    return list(tools) if isinstance(tools, list) else []


def build_trace_eval_context(
    env: Any,
    *,
    global_memory: dict[str, Any] | None,
    input_agent_name: str,
    output_agent_name: str,
) -> dict[str, Any] | None:
    """Build the ``eval_context`` object for one ``call_turn`` trace."""
    raw_cfg = _env_get(env, _ENV_KEY_ASSESSMENT_CONTEXT)
    if not isinstance(raw_cfg, dict) or not raw_cfg:
        return None

    module_tools_map = _env_get(env, _ENV_KEY_MODULE_TOOLS_MAP)
    if not isinstance(module_tools_map, dict):
        module_tools_map = {}

    gm = global_memory if isinstance(global_memory, dict) else {}
    in_agent = (input_agent_name or "").strip()
    out_agent = (output_agent_name or "").strip()

    node_scoped_in = build_node_scoped_assessment_context(
        raw_cfg, global_memory=gm, agent_name=in_agent or out_agent, env=env
    )
    node_scoped_out = (
        build_node_scoped_assessment_context(raw_cfg, global_memory=gm, agent_name=out_agent, env=env)
        if out_agent and out_agent != in_agent
        else None
    )

    ctx: dict[str, Any] = {
        "assessment_context": raw_cfg,
        "assessment_context_node_scoped": node_scoped_in,
        "screening_results": screening_results_from_global_memory(gm),
        "module_tools": copy.deepcopy(module_tools_map),
        "module_tools_for_input_agent": module_tools_for_agent(
            raw_cfg, module_tools_map, in_agent or out_agent, global_memory=gm, env=env
        ),
    }
    if node_scoped_out is not None:
        ctx["assessment_context_node_scoped_output_agent"] = node_scoped_out
    if isinstance(raw_cfg.get("supported_languages"), list):
        ctx["supported_languages"] = list(raw_cfg["supported_languages"])
    return ctx


def attach_eval_context_to_call_turn_output(
    output: dict[str, Any],
    env: Any,
    *,
    input_agent_name: str = "",
    output_agent_name: str = "",
    user_input: str = "",
    conversation_history_before: str = "",
    tags: list[str] | None = None,
    input_payload: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Mutate *output* to include ``eval_context`` and return filter metadata for trace."""
    if not isinstance(output, dict):
        return None
    gm = output.get("global_memory")
    out_agent = output_agent_name or str(output.get("agent_name") or "")
    eval_ctx = build_trace_eval_context(
        env,
        global_memory=gm if isinstance(gm, dict) else None,
        input_agent_name=input_agent_name,
        output_agent_name=out_agent,
    )
    if not eval_ctx:
        return None
    enrich_eval_context_for_turn(
        eval_ctx,
        env=env,
        global_memory=gm if isinstance(gm, dict) else None,
        input_agent_name=input_agent_name,
        output_agent_name=out_agent,
        user_input=user_input,
        conversation_history_before=conversation_history_before,
    )
    snap = _env_get(env, _ENV_KEY_TURN_SNAPSHOT)
    snap_dict = snap if isinstance(snap, dict) else {}
    child_summaries = snap_dict.get("child_span_summaries")
    children = child_summaries if isinstance(child_summaries, list) else []
    agent_resp = str(output.get("response") or output.get("agent_response") or "")
    trace_bundle = build_trace_bundle(
        trace_name="call_turn",
        input_payload=input_payload,
        output_payload=output,
        child_summaries=children,
    )
    prior = _prior_turn_snapshot(env)
    bundle = build_scorer_data(
        eval_ctx,
        trace_bundle=trace_bundle,
        prior_turn=prior,
    )
    output[KEY_EVAL_CONTEXT] = eval_ctx
    output[KEY_SCORER_DATA] = bundle
    record_prior_turn_for_eval(
        env,
        agent_response=agent_resp,
        original_question=str(eval_ctx.get("question_text") or ""),
    )
    meta = eval_context_for_trace_metadata(
        eval_ctx,
        node_type=str(output.get("node_type") or ""),
        input_agent_name=input_agent_name,
        output_agent_name=out_agent,
        user_input=user_input,
        tags=tags,
        turn_snapshot=snap_dict,
    )
    clear_turn_eval_snapshot(env)
    return meta


def eval_context_for_trace_metadata(
    eval_ctx: dict[str, Any] | None,
    *,
    node_type: str = "",
    input_agent_name: str = "",
    output_agent_name: str = "",
    user_input: str = "",
    tags: list[str] | None = None,
    turn_snapshot: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Lightweight metadata mirror for automations (plus filter booleans)."""
    if not isinstance(eval_ctx, dict):
        return None
    node = eval_ctx.get("assessment_context_node_scoped")
    nid = node.get("current_node_id") if isinstance(node, dict) else None
    filters = build_filter_metadata(
        eval_ctx=eval_ctx,
        node_type=node_type,
        input_agent_name=input_agent_name,
        output_agent_name=output_agent_name,
        user_input=user_input,
        tags=tags,
        turn_snapshot=turn_snapshot,
    )
    return {
        "has_assessment_context": bool(eval_ctx.get("assessment_context")),
        "current_node_id": nid,
        "screening_results_keys": sorted((eval_ctx.get("screening_results") or {}).keys()),
        "module_tools_for_input_agent": eval_ctx.get("module_tools_for_input_agent") or [],
        "eval_context": {
            "current_node_id": nid,
            "screening_results_keys": sorted((eval_ctx.get("screening_results") or {}).keys()),
            "module_tools_for_input_agent": eval_ctx.get("module_tools_for_input_agent") or [],
        },
        **filters,
    }
