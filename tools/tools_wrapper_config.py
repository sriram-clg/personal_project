"""
Declarative registry for which tools and wrappers apply to flow module agents.

**Primary configuration** — ``tools/module_tools_wrappers.json`` with two objects:

- ``module_tools``: ``module_id`` → ordered tool id strings (see ``ToolId``). Handoff tools
  ``next_question`` / ``next_section`` are **not** configured here; ``langfuse_factory`` appends
  the acknowledgement handoff tool (same names as before).
- ``module_wrappers``: ``module_id`` → ordered wrapper names (see ``WrapperId``), **outermost first**.
  The factory applies them inside-out: innermost wrapper sits directly on the ``LlmAgent``.
- ``paraphrasing`` (optional): list of ``module_id`` strings for which the intro paraphrase LLM runs
  on handoff (see ``acknowledgement_agent_handoff`` / connector ``CallStarted``).

**Module id** — ``effective_module_id(node)``: ``node.config["module_id"]`` when set (non-empty
string), else ``node.module_type``. All question agents under nodes sharing that id use the same
lists.

**Source of truth** — The JSON file is required at import time (missing file or invalid shape
raises). Keys in JSON define explicit tool and wrapper lists. If a flow node’s
``effective_module_id`` is **absent** from ``module_tools``, runtime uses **no** loopback tools
(handoff tools are still added in ``langfuse_factory``). If absent from ``module_wrappers``,
runtime falls back to **only** ``GuardedLlmAgent``. An explicit ``module_wrappers`` entry with an
empty list still raises (invalid).

Alternate path: env ``MODULE_TOOLS_WRAPPERS_JSON``.

**Tools** — add a new implementation under ``tools/`` (sibling to this file) and wire its id in ``_instantiate_tool_ids``.

**Wrappers** — root/session wrappers are documented in ``ROOT_OUTER_WRAPPERS``; connector uses
``CONNECTOR_WRAPPER``. ``PreSpeakGateAgent`` is still applied in ``langfuse_factory`` when ``control.flag_wait`` is set.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Literal

from line.llm_agent import end_call

from agents.input_guard import DEFAULT_GUARD_MODEL
from src.config.types import FlowConfig, ModuleNode
from src.flow.branch_labels import (
    branch_choice_doc_hint,
    build_label_to_code_map,
    build_str_synonym_to_canonical,
    format_branch_choice_hint,
    routing_mode_for_key,
    str_branch_choice_doc_hint,
)
from .accept_candidate_question import make_q_and_a_accept_question_tool
from .ask_followup import make_ask_followup_tool
from .ask_retry import make_ask_retry_tool
from .ask_retry_role_play import make_ask_retry_role_play_tool
from .check_user_speaking_duration import make_check_user_speaking_duration_tool
from .report_role_play_goal import make_report_role_play_goal_tool
from .store_candidate_info import make_store_candidate_info_tool
from .store_flow_routing import make_store_flow_routing_tool
from wrappers.guarded_llm_agent import GuardedLlmAgent
from wrappers.pre_speak_gate_agent import GATE_MODE_POST, PreSpeakGateAgent
from wrappers.relevance_gated_agent import RelevanceGatedAgent


def format_rubrics_for_llm(rubrics: Any) -> str:
    """Normalize rubrics from config (string or score→condition dict) for prompts and tools."""
    if rubrics is None:
        return ""
    if isinstance(rubrics, str):
        return rubrics.strip()
    if isinstance(rubrics, dict):
        parts: list[str] = []
        for k, v in rubrics.items():
            ks = str(k).strip()
            vs = (str(v).strip() if v is not None else "")
            if not ks or not vs:
                continue
            if re.fullmatch(r"-?\d+", ks):
                parts.append(f"Score {ks}: {vs}")
            else:
                parts.append(f"{ks}: {vs}")
        return " | ".join(parts)
    return str(rubrics).strip()


def format_rubrics_for_flow_routing_tool(rubrics: Any) -> str:
    """Multiline rubrics snippet for ``store_flow_routing`` tool ``Annotated`` descriptions."""
    if rubrics is None:
        return ""
    if isinstance(rubrics, str):
        return rubrics.strip()
    if isinstance(rubrics, dict):
        lines: list[str] = []
        for k, v in rubrics.items():
            ks = str(k).strip()
            vs = (str(v).strip() if v is not None else "")
            if not ks or not vs:
                continue
            if re.fullmatch(r"-?\d+", ks):
                lines.append(f"- Score {ks}: {vs}")
            else:
                lines.append(f"- {ks}: {vs}")
        return "\n".join(lines)
    return str(rubrics).strip()


_MODULE_TOOLS_WRAPPERS_ENV = "MODULE_TOOLS_WRAPPERS_JSON"

HANDOFF_GATE_WRAPPER = "PreSpeakGateAgent"

CONNECTOR_WRAPPER = "AutoHandoffConnectorAgent"


class ToolId:
    END_CALL = "end_call"
    ASK_FOLLOWUP = "ask_followup"
    ASK_RETRY = "ask_retry"
    ASK_RETRY_ROLE_PLAY = "ask_retry_role_play"
    CHECK_USER_SPEAKING_DURATION = "check_user_speaking_duration"
    ACCEPT_CANDIDATE_QUESTION = "accept_candidate_question"
    STORE_CANDIDATE_INFO = "store_candidate_info"
    STORE_FLOW_ROUTING = "store_flow_routing"
    REPORT_ROLE_PLAY_GOAL = "report_role_play_goal"
    # Handoff tools are appended in langfuse_factory, not in module_tools / _instantiate_tool_ids.
    NEXT_QUESTION = "next_question"
    NEXT_SECTION = "next_section"


_HANDOFF_TOOL_IDS = frozenset({ToolId.NEXT_QUESTION, ToolId.NEXT_SECTION})

def module_tools_wrappers_json_path() -> Path:
    """Path to the module tools/wrappers JSON (``MODULE_TOOLS_WRAPPERS_JSON`` or default beside this file)."""
    raw = os.environ.get(_MODULE_TOOLS_WRAPPERS_ENV)
    if raw:
        return Path(raw).expanduser().resolve()
    return Path(__file__).resolve().parent / "module_tools_wrappers.json"


def _coerce_str_list(obj: Any) -> list[str]:
    if not isinstance(obj, list):
        return []
    out: list[str] = []
    for x in obj:
        if x is None:
            continue
        s = str(x).strip()
        if s:
            out.append(s)
    return out


def _load_module_tools_wrappers_from_disk() -> tuple[dict[str, list[str]], dict[str, list[str]], frozenset[str]]:
    path = module_tools_wrappers_json_path()
    if not path.is_file():
        raise FileNotFoundError(
            f"module tools/wrappers JSON not found: {path} "
            f"(set {_MODULE_TOOLS_WRAPPERS_ENV} or add tools/module_tools_wrappers.json)"
        )
    try:
        with path.open(encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON in module tools/wrappers file {path}: {e}") from e
    except OSError as e:
        raise RuntimeError(f"Cannot read module tools/wrappers file {path}: {e}") from e
    if not isinstance(data, dict):
        raise ValueError(f"{path}: root must be a JSON object")
    raw_tools = data.get("module_tools")
    raw_wrappers = data.get("module_wrappers")
    if not isinstance(raw_tools, dict):
        raise ValueError(f"{path}: 'module_tools' must be a JSON object")
    if not isinstance(raw_wrappers, dict):
        raise ValueError(f"{path}: 'module_wrappers' must be a JSON object")
    tools: dict[str, list[str]] = {}
    wrappers: dict[str, list[str]] = {}
    for k, v in raw_tools.items():
        key = str(k).strip() if k is not None else ""
        if not key:
            continue
        tools[key] = _coerce_str_list(v)
    for k, v in raw_wrappers.items():
        key = str(k).strip() if k is not None else ""
        if not key:
            continue
        wrappers[key] = _coerce_str_list(v)
    tools_keys, wrap_keys = frozenset(tools), frozenset(wrappers)
    if not tools_keys:
        raise ValueError(f"{path}: module_tools must define at least one module_id")
    if tools_keys != wrap_keys:
        only_tools = sorted(tools_keys - wrap_keys)
        only_wrap = sorted(wrap_keys - tools_keys)
        raise ValueError(
            f"{path}: module_tools and module_wrappers keys must match exactly. "
            f"Only in module_tools: {only_tools or '—'}; only in module_wrappers: {only_wrap or '—'}"
        )
    raw_par = data.get("paraphrasing")
    if raw_par is None:
        paraphrase_ids: frozenset[str] = frozenset()
    elif isinstance(raw_par, list):
        paraphrase_ids = frozenset(_coerce_str_list(raw_par))
    else:
        raise ValueError(f"{path}: 'paraphrasing' must be an array of strings when present")
    return tools, wrappers, paraphrase_ids


MODULE_TOOLS, MODULE_WRAPPERS, MODULE_IDS_INTRO_PARAPHRASE = _load_module_tools_wrappers_from_disk()


def module_intro_paraphrase_enabled(module_id: str) -> bool:
    """True when ``module_id`` is listed under ``paraphrasing`` in ``module_tools_wrappers.json``."""
    return (module_id or "").strip() in MODULE_IDS_INTRO_PARAPHRASE


def effective_module_id(node: ModuleNode) -> str:
    """``config.module_id`` if set, else ``module_type`` (flow node’s module kind)."""
    raw = (node.config or {}).get("module_id")
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    return (node.module_type or "").strip()


# --- Wrapper order (names match exported classes in ``wrappers/``) ---

ROOT_OUTER_WRAPPERS: tuple[str, ...] = (
    "SpeedWrapper",
    "DurationAwareAgent",
)

def _strip_handoff_tool_ids(tool_ids: list[str]) -> list[str]:
    """Remove handoff ids if present (e.g. misconfigured ``module_tools`` entries)."""
    out: list[str] = []
    for t in tool_ids:
        ts = str(t).strip()
        if not ts:
            continue
        if ts in _HANDOFF_TOOL_IDS:
            continue
        if ts.startswith("next_question_") or ts.startswith("next_section_"):
            continue
        out.append(t)
    return out


class WrapperId:
    GUARDED_LLM_AGENT = "GuardedLlmAgent"
    RELEVANCE_GATED_AGENT = "RelevanceGatedAgent"
    PRE_SPEAK_GATE = "PreSpeakGateAgent"
    DURATION_AWARE = "DurationAwareAgent"


def resolve_node_tool_ids(node: ModuleNode) -> list[str]:
    """
    Ordered tool ids from JSON ``module_tools`` for ``effective_module_id(node)``.
    If ``module_id`` is missing from JSON, returns no loopback tools (handoffs added elsewhere).
    Never includes ``next_question`` / ``next_section`` (stripped if misconfigured).
    """
    mid = effective_module_id(node)
    if mid not in MODULE_TOOLS:
        return []
    return _strip_handoff_tool_ids(list(MODULE_TOOLS[mid]))


def get_wrappers_for_module(module_id: str) -> list[str]:
    """
    Ordered wrapper names (outermost first) from JSON ``module_wrappers``.
    If ``module_id`` is missing from JSON, returns only ``GuardedLlmAgent``.
    """
    if module_id not in MODULE_WRAPPERS:
        return [WrapperId.GUARDED_LLM_AGENT]
    seq = list(MODULE_WRAPPERS[module_id])
    if not seq:
        raise ValueError(
            f"module_wrappers[{module_id!r}] must list at least one wrapper in {module_tools_wrappers_json_path()}"
        )
    return seq


def _instantiate_tool_ids(
    tool_ids: list[str],
    *,
    module_memory: dict[str, Any],
    global_memory: dict[str, Any],
    node: ModuleNode,
    q_spec: dict[str, Any],
    question_id: str | None = None,
    model: str,
    api_key: str,
    api_base: str | None,
    guard_model: str | None,
    runtime_llm_prompts: Any,
    information_available_to_agent: str = "",
    flow_routing_mode: Literal["int", "str"] = "int",
    flow_routing_label_map: dict[str, int] | None = None,
    flow_str_synonym_to_canonical: dict[str, str] | None = None,
    flow_branch_choice_doc: str | None = None,
    flow_routing_rubrics: str | None = None,
    role_play_goal_tool_description: str | None = None,
    role_play_scenario_id: str | None = None,
    ask_retry_merged_connector_script: str = "",
    ask_retry_connector_retry_prompt_obj: Any | None = None,
    ask_retry_connector_tools_model: str | None = None,
) -> tuple[list[Any], list[str], Any]:
    followup_cfg = (q_spec.get("control") or {}).get("followup") or {}
    fixed_followups: list[str] = followup_cfg.get("follow_up_list") or followup_cfg.get("questions") or []
    if not isinstance(fixed_followups, list):
        fixed_followups = []
    fixed_followups = [str(q).strip() for q in fixed_followups if q and str(q).strip()]
    followup_type = followup_cfg.get("type")
    boundary_prompt = followup_cfg.get("boundary_prompt") or ""

    gm = guard_model or DEFAULT_GUARD_MODEL

    ask_followup_tool: Any = None
    ask_retry_tool: Any = None
    ask_retry_role_play_tool: Any = None
    accept_tool: Any = None
    compute_fn: Any = None

    tools_list: list[Any] = []
    tool_names: list[str] = []

    for tid in tool_ids:
        if tid == ToolId.END_CALL:
            tools_list.append(end_call)
            tool_names.append("end_call")
        elif tid == ToolId.ASK_FOLLOWUP:
            if ask_followup_tool is None:
                ask_followup_tool = make_ask_followup_tool(
                    module_memory,
                    fixed_followups=fixed_followups,
                    followup_type=followup_type,
                    boundary_prompt=boundary_prompt,
                    llm_model=model,
                    llm_api_key=api_key,
                    llm_api_base=api_base,
                    generative_prompt_obj=runtime_llm_prompts.tool_generative_followup,
                    selective_prompt_obj=runtime_llm_prompts.tool_selective_followup,
                    information_available_to_agent=information_available_to_agent,
                    retry_prompt_obj=runtime_llm_prompts.tool_retry,
                    global_memory=global_memory,
                )
            tools_list.append(ask_followup_tool)
            tool_names.append("ask_followup")
        elif tid == ToolId.ASK_RETRY:
            if ask_retry_tool is None:
                ask_retry_tool, compute_fn = make_ask_retry_tool(
                    module_memory,
                    global_memory=global_memory,
                    guard_model=gm,
                    api_key=api_key,
                    api_base=api_base,
                    retry_prompt_obj=runtime_llm_prompts.tool_retry,
                    information_available_to_agent=information_available_to_agent,
                    connector_interrupt_retry_prompt_obj=ask_retry_connector_retry_prompt_obj,
                    merged_connector_script=ask_retry_merged_connector_script,
                    connector_interrupt_tools_model=ask_retry_connector_tools_model,
                )
            tools_list.append(ask_retry_tool)
            tool_names.append("ask_retry")
        elif tid == ToolId.ASK_RETRY_ROLE_PLAY:
            if ask_retry_role_play_tool is None:
                ask_retry_role_play_tool, compute_fn = make_ask_retry_role_play_tool(module_memory)
            tools_list.append(ask_retry_role_play_tool)
            tool_names.append("ask_retry_role_play")
        elif tid == ToolId.CHECK_USER_SPEAKING_DURATION:
            tools_list.append(
                make_check_user_speaking_duration_tool(module_memory, global_memory=global_memory)
            )
            tool_names.append("check_user_speaking_duration")
        elif tid == ToolId.ACCEPT_CANDIDATE_QUESTION:
            if accept_tool is None:
                accept_tool, compute_fn = make_q_and_a_accept_question_tool(module_memory)
            tools_list.append(accept_tool)
            tool_names.append("accept_candidate_question")
        elif tid == ToolId.STORE_CANDIDATE_INFO:
            tools_list.append(make_store_candidate_info_tool(global_memory))
            tool_names.append("store_candidate_info")
        elif tid == ToolId.REPORT_ROLE_PLAY_GOAL:
            desc = (role_play_goal_tool_description or "").strip()
            if not desc:
                raise ValueError(
                    "report_role_play_goal is configured for this module but "
                    "role_play_goal_tool_description was not provided (role_play build only)."
                )
            tools_list.append(
                make_report_role_play_goal_tool(
                    module_memory,
                    tool_description=desc,
                    scenario_id=(role_play_scenario_id or "").strip(),
                    question_id=(question_id or "").strip(),
                )
            )
            tool_names.append("report_role_play_goal")
        elif tid == ToolId.STORE_FLOW_ROUTING:
            content = (q_spec.get("content") or q_spec)
            # question_id (e.g. KO_*) must win over routing_key / memory_key so flow lookup
            # matches graph evaluation keys; human-readable routing_key alone breaks mode/map detection.
            default_key = (
                (question_id or content.get("routing_key") or content.get("memory_key") or "")
                .strip()
                or None
            )
            tools_list.append(
                make_store_flow_routing_tool(
                    global_memory,
                    module_memory=module_memory,
                    default_key=default_key,
                    routing_mode=flow_routing_mode,
                    label_to_code=flow_routing_label_map,
                    str_synonym_to_canonical=flow_str_synonym_to_canonical,
                    branch_choice_doc=flow_branch_choice_doc,
                    rubrics_snippet=flow_routing_rubrics,
                )
            )
            tool_names.append("store_flow_routing")
        elif tid in _HANDOFF_TOOL_IDS:
            raise ValueError(
                f"Handoff tool {tid!r} must not appear in tool_ids; "
                "append acknowledgement_agent_handoff in langfuse_factory instead."
            )
        else:
            raise ValueError(f"Unknown tool id {tid!r} in tool list for node {node.node_id!r}")

    if compute_fn is None:

        async def _noop_compute(*_a: Any, **_kw: Any) -> tuple[str, str]:
            return ("", "")

        compute_fn = _noop_compute

    return (tools_list, tool_names, compute_fn)


def assemble_module_tools(
    *,
    module_memory: dict[str, Any],
    global_memory: dict[str, Any],
    node: ModuleNode,
    q_spec: dict[str, Any],
    question_id: str | None = None,
    model: str,
    api_key: str,
    api_base: str | None,
    guard_model: str | None,
    runtime_llm_prompts: Any,
    flow: FlowConfig | None = None,
    information_available_to_agent: str = "",
    role_play_goal_tool_description: str | None = None,
    role_play_scenario_id: str | None = None,
    ask_retry_merged_connector_script: str = "",
    ask_retry_connector_retry_prompt_obj: Any | None = None,
    ask_retry_connector_tools_model: str | None = None,
) -> tuple[list[Any], list[str], Any]:
    """
    Build ``tools_list``, parallel ``tool_names``, and the retry / q&a compute function
    for ``GuardedLlmAgent`` from JSON ``module_tools`` for the node's module id.

    Does **not** append ``next_question`` / ``next_section``; the factory adds
    ``acknowledgement_agent_handoff`` after this returns.
    """
    tool_ids = list(resolve_node_tool_ids(node))
    content = (q_spec.get("content") or q_spec)
    memory_key = (content.get("memory_key") or "").strip()
    if (
        memory_key
        and ToolId.STORE_FLOW_ROUTING not in tool_ids
        and (q_spec.get("control") or {}).get("flow_routing", True) is not False
    ):
        tool_ids = list(tool_ids) + [ToolId.STORE_FLOW_ROUTING]

    _rk_candidates: list[str] = []
    for _rk in (
        (question_id or "").strip(),
        (content.get("routing_key") or "").strip(),
        (content.get("memory_key") or "").strip(),
    ):
        if _rk and _rk not in _rk_candidates:
            _rk_candidates.append(_rk)
    rk_for_labels: str | None = _rk_candidates[0] if _rk_candidates else None
    followup_for_routing = (q_spec.get("control") or {}).get("followup") or {}
    rubrics_for_store = followup_for_routing.get("rubrics")
    flow_routing_rubrics: str | None = None
    _rubric_flow = format_rubrics_for_flow_routing_tool(rubrics_for_store)
    if _rubric_flow:
        flow_routing_rubrics = _rubric_flow

    flow_routing_mode: Literal["int", "str"] = "int"
    flow_routing_label_map: dict[str, int] | None = None
    flow_str_synonym_to_canonical: dict[str, str] | None = None
    flow_branch_choice_doc: str | None = None
    if flow is not None and _rk_candidates:
        mode = None
        chosen_rk: str | None = None
        for cand in _rk_candidates:
            mode = routing_mode_for_key(flow, cand)
            if mode is not None:
                chosen_rk = cand
                break
        if chosen_rk is not None:
            rk_for_labels = chosen_rk
        if mode == "str" and chosen_rk is not None:
            sm = build_str_synonym_to_canonical(flow, chosen_rk)
            flow_routing_mode = "str"
            flow_str_synonym_to_canonical = sm or None
            flow_branch_choice_doc = str_branch_choice_doc_hint(
                format_branch_choice_hint(flow, chosen_rk)
            )
        elif mode == "int" and chosen_rk is not None:
            lm = build_label_to_code_map(flow, chosen_rk)
            if lm:
                flow_routing_label_map = lm
                flow_branch_choice_doc = branch_choice_doc_hint(
                    lm, format_branch_choice_hint(flow, chosen_rk)
                )

    return _instantiate_tool_ids(
        tool_ids,
        module_memory=module_memory,
        global_memory=global_memory,
        node=node,
        q_spec=q_spec,
        question_id=question_id,
        model=model,
        api_key=api_key,
        api_base=api_base,
        guard_model=guard_model,
        runtime_llm_prompts=runtime_llm_prompts,
        information_available_to_agent=information_available_to_agent,
        flow_routing_mode=flow_routing_mode,
        flow_routing_label_map=flow_routing_label_map,
        flow_str_synonym_to_canonical=flow_str_synonym_to_canonical,
        flow_branch_choice_doc=flow_branch_choice_doc,
        flow_routing_rubrics=flow_routing_rubrics,
        role_play_goal_tool_description=role_play_goal_tool_description,
        role_play_scenario_id=role_play_scenario_id,
        ask_retry_merged_connector_script=ask_retry_merged_connector_script,
        ask_retry_connector_retry_prompt_obj=ask_retry_connector_retry_prompt_obj,
        ask_retry_connector_tools_model=ask_retry_connector_tools_model,
    )


def wrap_module_question_agent(
    inner_agent: Any,
    *,
    node_id: str,
    question_id: str,
    module_id: str,
    wrapper_sequence: list[str] | None = None,
    **guard_kwargs: Any,
) -> Any:
    """
    Wrap ``inner_agent`` (an ``LlmAgent``) using ``module_wrappers`` from JSON for ``module_id``,
    unless ``wrapper_sequence`` is set (e.g. form assist).

    Wrappers are applied **inside-out** (innermost in the list sits on the ``LlmAgent``).
    """
    seq = (
        list(wrapper_sequence)
        if wrapper_sequence is not None
        else get_wrappers_for_module(module_id)
    )
    _legacy_drop = frozenset(
        {
            "delivery_question_text",
            "question_delivery_prompt_obj",
            "question_delivery_module_type",
            "question_delivery_first_question",
            "prefetch_question_delivery_target",
        }
    )
    if not seq:
        _gk = {k: v for k, v in guard_kwargs.items() if k not in _legacy_drop}
        return GuardedLlmAgent(
            inner_agent=inner_agent,
            node_id=node_id,
            question_id=question_id,
            **_gk,
        )
    n_guarded = sum(1 for w in seq if w == WrapperId.GUARDED_LLM_AGENT)
    if n_guarded > 1:
        raise ValueError(
            f"module_wrappers lists GuardedLlmAgent more than once for node_id={node_id!r} "
            f"question_id={question_id!r}; nested guards are not supported."
        )
    n_relevance = sum(1 for w in seq if w == WrapperId.RELEVANCE_GATED_AGENT)
    if n_relevance > 1:
        raise ValueError(
            f"Wrapper sequence lists RelevanceGatedAgent more than once for node_id={node_id!r} "
            f"question_id={question_id!r}; nested relevance gates are not supported."
        )
    relevance_only_keys = {"relevance_model", "relevance_prompt_obj", "relevance_batch_size", "frontend_payload"}
    guarded_kwargs = {
        k: v
        for k, v in guard_kwargs.items()
        if k not in relevance_only_keys and k not in _legacy_drop
    }
    if "intro_paraphrase_first_question" not in guarded_kwargs:
        guarded_kwargs["intro_paraphrase_first_question"] = bool(
            guard_kwargs.get("intro_paraphrase_first_question")
            or guard_kwargs.get("question_delivery_first_question")
        )
    agent: Any = inner_agent
    for w in reversed(seq):
        if w == WrapperId.GUARDED_LLM_AGENT:
            agent = GuardedLlmAgent(
                inner_agent=agent,
                node_id=node_id,
                question_id=question_id,
                **guarded_kwargs,
            )
        elif w == WrapperId.RELEVANCE_GATED_AGENT:
            agent = RelevanceGatedAgent(
                inner_agent=agent,
                relevance_model=guard_kwargs.get("relevance_model") or DEFAULT_GUARD_MODEL,
                api_key=guard_kwargs["api_key"],
                relevance_prompt_obj=guard_kwargs.get("relevance_prompt_obj"),
                api_base=guard_kwargs.get("api_base"),
                batch_size=int(guard_kwargs.get("relevance_batch_size") or 5),
                agent_name=guard_kwargs.get("agent_name"),
                node_id=node_id,
                question_id=question_id,
                frontend_payload=guard_kwargs.get("frontend_payload") or {},
                custom_handoff_type=guard_kwargs.get("custom_handoff_type"),
            )
        else:
            raise ValueError(
                f"Unsupported module_wrappers entry {w!r} for module agent "
                f"(node_id={node_id!r}, question_id={question_id!r}). "
                f"Implemented wrappers: {WrapperId.GUARDED_LLM_AGENT!r}, {WrapperId.RELEVANCE_GATED_AGENT!r}."
            )
    return agent


def maybe_wrap_handoff_with_pre_speak(
    inner: Any,
    *,
    flag_wait: bool,
    agent_name: str,
    gate_mode: str | None = None,
) -> Any:
    """Return ``PreSpeakGateAgent(inner, ...)`` when ``flag_wait`` is true, else ``inner``."""
    if not flag_wait:
        return inner
    return PreSpeakGateAgent(
        inner=inner,
        agent_name=agent_name,
        gate_mode=gate_mode or GATE_MODE_POST,
    )


__all__ = [
    "CONNECTOR_WRAPPER",
    "HANDOFF_GATE_WRAPPER",
    "MODULE_IDS_INTRO_PARAPHRASE",
    "MODULE_TOOLS",
    "MODULE_WRAPPERS",
    "ROOT_OUTER_WRAPPERS",
    "ToolId",
    "WrapperId",
    "assemble_module_tools",
    "effective_module_id",
    "get_wrappers_for_module",
    "maybe_wrap_handoff_with_pre_speak",
    "module_intro_paraphrase_enabled",
    "module_tools_wrappers_json_path",
    "resolve_node_tool_ids",
    "wrap_module_question_agent",
]
