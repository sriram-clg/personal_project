"""
Module Langfuse prompt variables: load keys from JSON, collect values from flow/config, subset for compile.

``prompts/module_prompt_variables.json`` holds ``prompt_variables`` (placeholders per ``module_type``).
``prompts.prompt_variable_labels.PROMPT_VARIABLE_LABELS`` provides display names for ``information_available_to_agent``.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from src.config.types import FlowConfig, ModuleNode

from prompts.prompt_variable_labels import PROMPT_VARIABLE_LABELS
from tools.tools_wrapper_config import format_rubrics_for_llm

_JSON_PATH = Path(__file__).resolve().parent / "module_prompt_variables.json"


def _load_module_prompt_variable_keys() -> dict[str, list[str]]:
    with open(_JSON_PATH, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"{_JSON_PATH}: root must be an object")
    pv = data.get("prompt_variables")
    if not isinstance(pv, dict):
        raise ValueError(f"{_JSON_PATH}: 'prompt_variables' must be an object")
    out_keys: dict[str, list[str]] = {}
    for module_type, keys in pv.items():
        mt = str(module_type).strip()
        if not mt:
            continue
        if not isinstance(keys, list):
            raise ValueError(f"{_JSON_PATH}: prompt_variables[{module_type!r}] must be a list of strings")
        out_keys[mt] = [str(k) for k in keys]
    return out_keys


MODULE_PROMPT_VARIABLE_KEYS: dict[str, list[str]] = _load_module_prompt_variable_keys()


# Omitted from ``information_available_to_agent`` for follow-up/retry tools (module Langfuse compile still uses JSON keys).
INFORMATION_AVAILABLE_TO_AGENT_EXCLUDE = frozenset(
    {
        "tool_usage",
        "acknowledgement_instructions",
        "memory_key",
        "max_duration_seconds",
        "goal_milestone_tool_usage",
        "role_play_retry_tool_usage",
        "module_description",
        "connector_delivery_content",
        "question_text_without_connector",
        "connector_instructions",
    }
)


def company_context_nl(company_context: dict[str, Any]) -> str:
    parts = []
    if company_context.get("company_name"):
        parts.append(f"Company: {company_context['company_name']}.")
    if company_context.get("industry"):
        parts.append(f"Industry: {company_context['industry']}.")
    if company_context.get("role"):
        parts.append(f"Role: {company_context['role']}.")
    if company_context.get("location"):
        parts.append(f"Location: {company_context['location']}.")
    if company_context.get("job_description"):
        parts.append(f"Job description: {company_context['job_description']}")
    return " ".join(parts) if parts else ""


def agent_persona_nl(agent_capabilities: dict[str, Any]) -> str:
    persona = agent_capabilities.get("persona") or ""
    langs = agent_capabilities.get("languages")
    if langs:
        persona += f" Use language(s): {', '.join(langs)}."
    return persona


def languages_str(agent_capabilities: dict[str, Any]) -> str:
    langs = agent_capabilities.get("languages")
    if not langs:
        return ""
    return ", ".join(langs)


def _faq_context_nl(faq_list: list[dict[str, Any]] | None) -> str:
    if not faq_list:
        return ""
    lines = []
    for item in faq_list:
        q = item.get("question") or ""
        a = item.get("answer") or ""
        if q and a:
            lines.append(f"- Q: {q}\n  A: {a}")
    return "\n".join(lines) if lines else ""


def _faq_questions_only(faq_list: list[dict[str, Any]] | None) -> str:
    if not faq_list:
        return ""
    lines = []
    for item in faq_list:
        if isinstance(item, dict):
            q = (item.get("question") or "").strip()
            if q:
                lines.append(q)
    return "\n".join(lines)


def resolve_role_play_scenario_id(question_id: str, question_spec: dict[str, Any]) -> str:
    """
    Prefer ``content.scenario_id``; else use ``question_id`` when it matches ``RP_XXXX``.

    Raises ``ValueError`` if neither yields a valid scenario id.
    """
    content = question_spec.get("content") or {}
    raw = content.get("scenario_id")
    explicit = raw.strip() if isinstance(raw, str) else ""
    if explicit:
        return explicit
    qid = (question_id or "").strip()
    if re.fullmatch(r"RP_\d{4}", qid):
        return qid
    raise ValueError(
        f"role_play question {question_id!r} must set content.scenario_id (e.g. RP_0007) "
        "or use a question_id matching RP_XXXX"
    )


def collect_module_variable_values(
    flow: FlowConfig,
    node: ModuleNode,
    question_id: str,
    question_spec: dict[str, Any],
    *,
    tool_usage_text: str,
) -> dict[str, Any]:
    """
    Build all values keyed by variable name. Only keys listed in ``module_prompt_variables.json``
    for a given ``module_type`` are passed to Langfuse for compile; this function
    still fills every key used by any module so one dict can be shared.
    """
    from src.langfuse_factory import get_acknowledgement_instructions_text

    acknowledgement_instructions = get_acknowledgement_instructions_text()
    module_type = (node.module_type or "").strip()
    if module_type == "role_play":
        from src.langfuse_factory import (
            fetch_role_play_segments,
            get_role_play_goal_tool_usage_text,
            get_role_play_retry_tool_usage_text,
        )

        scenario_id = resolve_role_play_scenario_id(question_id, question_spec)
        segments = fetch_role_play_segments(scenario_id)
        content = question_spec.get("content") or {}
        ec = content.get("edge_case_handling")
        edge_case_handling = ec.strip() if isinstance(ec, str) else ""
        return {
            "persona": segments["persona"],
            "data": segments["data"],
            "goals": segments["goals"],
            "edge_case_handling": edge_case_handling,
            "goal_milestone_tool_usage": get_role_play_goal_tool_usage_text(),
            "role_play_retry_tool_usage": get_role_play_retry_tool_usage_text(),
            "acknowledgement_instructions": acknowledgement_instructions,
            "connector_delivery_content": "",
            "question_text_without_connector": "",
            "connector_instructions": "",
        }

    content = question_spec.get("content") or question_spec
    control = question_spec.get("control") or {}
    followup = control.get("followup") or {}
    time_constraints = control.get("time_constraints") or {}
    retry_policy = control.get("retry_policy") or {}

    persona = agent_persona_nl(flow.agent_capabilities)
    languages = languages_str(flow.agent_capabilities)
    company_context = company_context_nl(flow.company_context)

    q_text = (content.get("question_text") or "").strip()
    user_prompt = content.get("user_prompt") or ""
    memory_key = content.get("memory_key") or ""
    delivery_mode = content.get("delivery_mode", "stylistic")
    retry_prompt = retry_policy.get("retry_prompt", "Could you please repeat or clarify?")
    max_duration_seconds = time_constraints.get("max_duration_seconds") or ""
    criticality = control.get("criticality") or ""
    rubrics = format_rubrics_for_llm(followup.get("rubrics"))
    faq_list = (node.config or {}).get("faq")
    if not isinstance(faq_list, list):
        faq_list = None
    faq_block = _faq_context_nl(faq_list)
    faq_questions = _faq_questions_only(faq_list)

    return {
        "persona": persona,
        "languages": languages,
        "company_context": company_context,
        "module_name": node.module_name,
        "connector_delivery_content": "",
        "question_text": q_text,
        "question_text_without_connector": q_text,
        "connector_instructions": "",
        "user_prompt": user_prompt,
        "memory_key": memory_key,
        "delivery_mode": delivery_mode,
        "retry_prompt": retry_prompt,
        "max_duration_seconds": max_duration_seconds,
        "criticality": criticality,
        "rubrics": rubrics,
        "faq_block": faq_block,
        "faq_questions": faq_questions,
        "tool_usage": tool_usage_text,
        "acknowledgement_instructions": acknowledgement_instructions,
    }


def variables_for_module_prompt(module_type: str, full: dict[str, Any]) -> dict[str, Any]:
    """Subset of ``full`` containing only keys declared for ``module_type`` in JSON."""
    if module_type not in MODULE_PROMPT_VARIABLE_KEYS:
        raise KeyError(
            f"module_type {module_type!r} not in {_JSON_PATH.name}; add an entry for its prompt variables."
        )
    keys = MODULE_PROMPT_VARIABLE_KEYS[module_type]
    return {k: full[k] for k in keys}


def information_available_to_agent_block(module_type: str, full: dict[str, Any]) -> str:
    """
    One line per variable in JSON order: ``Label: <value>`` using ``PROMPT_VARIABLE_LABELS``.
    Skips ``INFORMATION_AVAILABLE_TO_AGENT_EXCLUDE`` (still compiled into module prompts via JSON).
    """
    if module_type not in MODULE_PROMPT_VARIABLE_KEYS:
        raise KeyError(
            f"module_type {module_type!r} not in {_JSON_PATH.name}; add an entry for its prompt variables."
        )
    keys = MODULE_PROMPT_VARIABLE_KEYS[module_type]
    lines: list[str] = []
    for key in keys:
        if key in INFORMATION_AVAILABLE_TO_AGENT_EXCLUDE:
            continue
        label = PROMPT_VARIABLE_LABELS[key]
        val = full.get(key, "")
        lines.append(f"{label}: {val}")
    return "\n".join(lines)
