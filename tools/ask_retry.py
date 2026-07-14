"""Loopback tool: ask_retry and shared retry compute for the input guard and merged connector delivery."""

from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Callable
from typing import Annotated, Any

import litellm
from line.llm_agent import loopback_tool

from src.logging.flow_logger import log_module_memory_updated, log_tool_called
from prompts.langfuse_prompts import LABEL_TOOL_CONNECTOR_RETRY, LABEL_TOOL_RETRY
from src.logging.observability_tracing import (
    add_tool_span,
    end_tool_llm_generation_span,
    start_tool_llm_generation_span,
    start_tool_span,
)
from src.llm_defaults import DEFAULT_LLM_MODEL
from src.litellm_content_fallback import get_content_policy_fallback_message, is_content_policy_violation
from src.memory import (
    KEY_AGENT_CAPABILITIES,
    KEY_CANDIDATE_INTRO_INFO,
    KEY_COMPANY_CONTEXT,
    KEY_CONNECTOR_RETRY_COUNT,
    KEY_CONNECTOR_RETRY_COUNT_MAX,
    KEY_CURRENT_NODE_ID,
    KEY_CURRENT_QUESTION_ID,
    KEY_FIRST_QUESTION_BODY_WITHOUT_CONNECTOR,
    KEY_FLOW_STRUCTURE,
    KEY_INTERVIEW_TRANSCRIPT,
    KEY_LAST_AGENT_TEXT,
    KEY_MERGED_CONNECTOR_DELIVERY,
    KEY_QUESTION_PARAMS,
    KEY_RETRY_COUNT,
    KEY_RETRY_COUNT_MAX,
    increment_retry_count_on_content_policy_fallback,
    increment_retry_reason_breakdown,
)

from tools._common import (
    MODULE_MEMORY_KEY_LAST_TOOL_LLM_USAGE,
    MODULE_MEMORY_KEY_TOOL_PROMPT_TYPE,
    MODULE_MEMORY_KEY_TOOL_PROMPT_VARS,
    TOOL_TYPE_RETRY,
    TOOL_TYPE_RETRY_CONNECTOR,
    build_tool_llm_usage,
    compile_connector_retry_system_prompt_markdown,
    compile_prompt_obj_to_system_messages,
    compile_retry_system_prompt_markdown,
    finalize_tool_langfuse_usage,
    get_langfuse_tool_context,
    last_agent_text_from_module_memory,
    set_prompt_vars_on_module_memory,
    set_tool_llm_usage_on_module_memory,
    tools_llm_model,
    tools_temperature,
)


def _build_flow_context_for_retry(
    flow_structure: str,
    current_node_id: str,
    current_question_id: str,
) -> str:
    """Enrich raw flow_structure with parsed section position for retry LLM prompts."""
    flow_nl = (flow_structure or "").strip() or "The interview flow is not available."
    position_parts: list[str] = []
    section_re = re.compile(r"Section \d+ \[([^\]]+)\] — ([^:]+): (\d+) question")
    sections: list[tuple[str, str, int]] = []
    for m in section_re.finditer(flow_structure or ""):
        sections.append((m.group(1).strip(), m.group(2).strip(), int(m.group(3))))
    if sections and current_node_id:
        current_idx = next((i for i, (nid, _, _) in enumerate(sections) if nid == current_node_id), None)
        if current_idx is not None:
            _node_id, section_name, count = sections[current_idx]
            position_parts.append(
                f"Current section: {section_name}. {count} question(s) in this section."
            )
            remaining = sections[current_idx + 1 :]
            if remaining:
                rem_desc = "; ".join(f"{name} ({c} question(s))" for _, name, c in remaining)
                position_parts.append(f"Remaining: {len(remaining)} section(s) — {rem_desc}.")
                total_remaining = sum(c for _, _, c in remaining)
                position_parts.append(f"Total {total_remaining} question(s) left after this section.")
            else:
                position_parts.append("No sections remaining after this one.")
    if position_parts:
        flow_nl = flow_nl + "\n\n" + " ".join(position_parts)
    return flow_nl


def _json_pretty(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    try:
        return json.dumps(value, ensure_ascii=False, indent=2)
    except TypeError:
        return str(value)


def _content_policy_fallback_env_override() -> str | None:
    raw = (os.getenv("CONTENT_POLICY_FALLBACK_MESSAGE") or "").strip()
    return raw if raw else None


def _content_policy_use_retry_llm() -> bool:
    raw = (os.getenv("CONTENT_POLICY_FALLBACK_USE_RETRY_LLM") or "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


async def generate_retry_ask_text(
    *,
    user_response: str,
    classification: str,
    model: str,
    api_key: str,
    api_base: str | None,
    retry_prompt_obj: Any,
    global_memory: dict[str, Any] | None,
    module_memory: dict[str, Any] | None,
    information_available_to_agent: str = "",
    env: Any | None = None,
    tool_call_id: str = "",
    tool_args: dict[str, Any] | None = None,
    skip_content_policy_retry_increment: bool = False,
) -> str:
    """LiteLLM call for ``Tools/Retry_Tool``; shared by ``ask_retry`` and content-policy fallback."""
    if not model or not api_key:
        return "Could you please repeat or clarify?"
    user_response_s = (user_response or "").strip() or "(empty or silence)"
    classification_s = (classification or "").strip() or "not specified"
    flow_structure_raw = ""
    current_node_id = ""
    current_question_id = ""
    if global_memory and isinstance(global_memory, dict):
        raw_fs = global_memory.get(KEY_FLOW_STRUCTURE)
        flow_structure_raw = (
            raw_fs if isinstance(raw_fs, str) else (str(raw_fs) if raw_fs is not None else "")
        )
        nid = global_memory.get(KEY_CURRENT_NODE_ID)
        current_node_id = nid.strip() if isinstance(nid, str) else (str(nid) if nid else "")
        qid = global_memory.get(KEY_CURRENT_QUESTION_ID)
        current_question_id = qid.strip() if isinstance(qid, str) else (str(qid) if qid else "")
    flow_structure_s = _build_flow_context_for_retry(
        flow_structure_raw, current_node_id, current_question_id
    )
    last_agent_text = last_agent_text_from_module_memory(module_memory)
    info_available = information_available_to_agent or ""
    if module_memory and isinstance(module_memory, dict):
        from src.memory import KEY_MODULE_DESCRIPTION
        from prompts.prompt_variable_labels import PROMPT_VARIABLE_LABELS

        mod_desc = (module_memory.get(KEY_MODULE_DESCRIPTION) or "").strip()
        if mod_desc:
            label = PROMPT_VARIABLE_LABELS.get("module_description", "Module_Description")
            info_line = f"{label}: {mod_desc}"
            info_available = f"{info_available}\n{info_line}".strip() if info_available else info_line
    gen_started = False
    try:
        system_messages_for_llm = compile_prompt_obj_to_system_messages(
            retry_prompt_obj,
            user_response=user_response_s,
            classification=classification_s,
            information_available_to_agent=info_available,
            flow_structure=flow_structure_s,
            last_agent_text=last_agent_text,
        )
        if not system_messages_for_llm:
            return "Could you please repeat or clarify?"
        if module_memory is not None:
            set_prompt_vars_on_module_memory(
                module_memory,
                TOOL_TYPE_RETRY,
                {
                    "user_response": user_response_s,
                    "classification": classification_s,
                    "information_available_to_agent": info_available,
                    "flow_structure": flow_structure_s,
                    "last_agent_text": last_agent_text,
                },
            )
        system_prompt_md = compile_retry_system_prompt_markdown(
            {
                "user_response": user_response_s,
                "classification": classification_s,
                "information_available_to_agent": info_available,
                "flow_structure": flow_structure_s,
                "last_agent_text": last_agent_text,
            },
            retry_prompt_obj,
        )
        gen_started = bool(env and tool_call_id)
        if gen_started:
            start_tool_llm_generation_span(
                env,
                tool_call_id,
                "ask_retry",
                system_prompt_md,
                tool_args=tool_args,
                prompt_label=LABEL_TOOL_RETRY,
            )
        resolved_model = tools_llm_model(model)
        t0 = time.perf_counter()
        response = await litellm.acompletion(
            model=resolved_model,
            messages=system_messages_for_llm,
            api_key=api_key,
            api_base=api_base,
            temperature=tools_temperature(),
            max_tokens=150,
        )
        llm_ms = (time.perf_counter() - t0) * 1000.0
        u = build_tool_llm_usage(response, resolved_model, llm_duration_ms=llm_ms)
        if module_memory is not None:
            set_tool_llm_usage_on_module_memory(module_memory, u)
        out = (response.choices[0].message.content or "").strip()
        out = out if out else "Could you please repeat or clarify?"
        if gen_started:
            end_tool_llm_generation_span(env, tool_call_id, out, u, tool_name="ask_retry")
        return out
    except Exception as e:
        if gen_started:
            end_tool_llm_generation_span(env, tool_call_id, "", None, tool_name="ask_retry")
        if is_content_policy_violation(e):
            if not skip_content_policy_retry_increment:
                increment_retry_count_on_content_policy_fallback(module_memory)
                return await generate_injection_retry_spoken_line(
                    user_response=user_response,
                    model=model,
                    api_key=api_key,
                    api_base=api_base,
                    retry_prompt_obj=retry_prompt_obj,
                    global_memory=global_memory,
                    module_memory=module_memory,
                    information_available_to_agent=information_available_to_agent,
                    env=env,
                    tool_call_id=tool_call_id,
                    tool_args=tool_args,
                )
            return get_content_policy_fallback_message()
        return "Could you please repeat or clarify?"


async def generate_injection_retry_spoken_line(
    *,
    user_response: str,
    model: str,
    api_key: str,
    api_base: str | None,
    retry_prompt_obj: Any,
    global_memory: dict[str, Any] | None,
    module_memory: dict[str, Any] | None,
    information_available_to_agent: str = "",
    env: Any | None = None,
    tool_call_id: str = "",
    tool_args: dict[str, Any] | None = None,
) -> str:
    """
    Spoken line when the main agent or a tool hits LiteLLM content policy.

    Calls ``Tools/Retry_Tool`` unchanged with ``classification=injection`` (same variables
    as ``ask_retry``). Does not increment ``retry_count`` (caller handles that).
    """
    override = _content_policy_fallback_env_override()
    if override:
        return override
    if not _content_policy_use_retry_llm():
        return get_content_policy_fallback_message()
    if not retry_prompt_obj or not (model or "").strip() or not (api_key or "").strip():
        return get_content_policy_fallback_message()
    try:
        out = await generate_retry_ask_text(
            user_response=user_response,
            classification="injection",
            model=model,
            api_key=api_key,
            api_base=api_base,
            retry_prompt_obj=retry_prompt_obj,
            global_memory=global_memory,
            module_memory=module_memory,
            information_available_to_agent=information_available_to_agent,
            env=env,
            tool_call_id=tool_call_id,
            tool_args=tool_args,
            skip_content_policy_retry_increment=True,
        )
        return (out or "").strip() or get_content_policy_fallback_message()
    except Exception:
        return get_content_policy_fallback_message()


def _content_policy_ask_retry_tool_args(user_response: str) -> dict[str, Any]:
    return {
        "user_response": user_response or "",
        "classification": "injection",
        "retry_context": "after_question",
        "content_policy_fallback": True,
    }


def content_policy_ask_retry_tool_args(user_response: str) -> dict[str, Any]:
    """Public wrapper for content-policy ``ask_retry`` tool args (Langfuse + frontend customs)."""
    return _content_policy_ask_retry_tool_args(user_response)


def content_policy_span_output_extra() -> dict[str, Any]:
    """Mark Langfuse tool span output when retry was triggered by content-policy fallback."""
    return {"content_policy_fallback": True}


def content_policy_fallback_tool_name(
    module_type: str,
    tool_names: list[str] | None = None,
) -> str:
    """Module tool to record in Langfuse when the main LLM hits content policy."""
    mt = (module_type or "").strip()
    names = list(tool_names or [])
    if mt == "role_play" or "ask_retry_role_play" in names:
        return "ask_retry_role_play"
    if mt == "q_and_a" or "accept_candidate_question" in names:
        return "accept_candidate_question"
    return "ask_retry"


def _content_policy_tool_args(tool_name: str, user_response: str) -> dict[str, Any]:
    if tool_name == "ask_retry_role_play":
        return {
            "user_response": user_response or "",
            "classification": "injection",
            "content_policy_fallback": True,
        }
    if tool_name == "accept_candidate_question":
        return {
            "candidate_question": (user_response or "").strip() or "(content policy fallback)",
            "content_policy_fallback": True,
        }
    return _content_policy_ask_retry_tool_args(user_response)


async def _invoke_retry_compute_fn_for_content_policy(
    retry_compute_fn: Any,
    *,
    tool_name: str,
    module_memory: dict[str, Any] | None,
    user_response: str,
    global_memory: dict[str, Any] | None,
    model: str,
    api_key: str,
    api_base: str | None,
    env: Any | None,
    tool_call_id: str,
    tool_args: dict[str, Any],
) -> tuple[str, str]:
    if tool_name == "accept_candidate_question":
        return await retry_compute_fn(
            module_memory,
            user_response or "",
            "injection",
            "",
            global_memory,
            model,
            api_key,
            api_base,
        )
    return await retry_compute_fn(
        module_memory,
        user_response or "",
        "injection",
        global_memory,
        model,
        api_key,
        api_base,
        langfuse_env=env,
        tool_call_id=tool_call_id,
        tool_args=tool_args,
    )


def tool_prompt_dict_for_ask_retry_span(
    module_memory: dict[str, Any] | None,
    retry_prompt_obj: Any,
    *,
    agent_id: str = "",
) -> dict[str, Any] | None:
    """Build ``tool_prompt`` for :func:`add_tool_span` after Retry_Tool ran on module memory."""
    if not module_memory or not isinstance(module_memory, dict) or retry_prompt_obj is None:
        return None
    from prompts.langfuse_prompts import label_for_tool_prompt_type

    tool_type = module_memory.get(MODULE_MEMORY_KEY_TOOL_PROMPT_TYPE)
    variables = module_memory.get(MODULE_MEMORY_KEY_TOOL_PROMPT_VARS)
    module_memory.pop(MODULE_MEMORY_KEY_TOOL_PROMPT_TYPE, None)
    module_memory.pop(MODULE_MEMORY_KEY_TOOL_PROMPT_VARS, None)
    if not isinstance(tool_type, str) or tool_type.strip() != TOOL_TYPE_RETRY:
        return None
    if not isinstance(variables, dict) or not variables:
        return None
    try:
        prompt_md = compile_retry_system_prompt_markdown(variables, retry_prompt_obj)
    except Exception:
        return None
    if not prompt_md:
        return None
    out: dict[str, Any] = {
        "agent_id": agent_id,
        "tool_name": TOOL_TYPE_RETRY,
        "system_prompt": prompt_md,
    }
    tpl = label_for_tool_prompt_type(TOOL_TYPE_RETRY)
    if tpl:
        out["prompt_label"] = tpl
    return out


async def execute_content_policy_module_tool(
    env: Any,
    *,
    tool_name: str,
    user_response: str,
    retry_compute_fn: Any | None,
    module_memory: dict[str, Any] | None,
    global_memory: dict[str, Any] | None,
    model: str,
    api_key: str,
    api_base: str | None,
) -> tuple[str, dict[str, Any], str]:
    """
    Run ``ask_retry_role_play`` or ``accept_candidate_question`` for content-policy fallback.

    Returns ``(tool_call_id, tool_args, tool_result)`` for injection into the inner LLM context.
    """
    from tools.accept_candidate_question import compute_accept_candidate_question_result

    cp_tool = (tool_name or "").strip()
    tool_args = _content_policy_tool_args(cp_tool, user_response)
    tool_call_id = f"content_policy_{cp_tool}_{time.time_ns()}"
    start_tool_span(
        env,
        tool_call_id=tool_call_id,
        tool_name=cp_tool,
        tool_args=tool_args,
    )
    try:
        if cp_tool == "accept_candidate_question":
            if not module_memory or not isinstance(module_memory, dict):
                tool_result = "Could not accept question: memory not available."
            else:
                tool_result = compute_accept_candidate_question_result(
                    module_memory,
                    str(tool_args.get("candidate_question") or ""),
                )
        elif cp_tool == "ask_retry_role_play" and retry_compute_fn is not None:
            tool_result, _ack = await _invoke_retry_compute_fn_for_content_policy(
                retry_compute_fn,
                tool_name=cp_tool,
                module_memory=module_memory,
                user_response=user_response,
                global_memory=global_memory,
                model=model,
                api_key=api_key,
                api_base=api_base,
                env=env,
                tool_call_id=tool_call_id,
                tool_args=tool_args,
            )
        else:
            tool_result = ""
    finally:
        tool_llm_usage = None
        if module_memory and isinstance(module_memory, dict):
            tool_llm_usage = module_memory.pop(MODULE_MEMORY_KEY_LAST_TOOL_LLM_USAGE, None)
        add_tool_span(
            env,
            tool_name=cp_tool,
            tool_args=tool_args,
            result=tool_result,
            llm_usage=tool_llm_usage,
            tool_call_id=tool_call_id,
            output_extra=content_policy_span_output_extra(),
        )
    return tool_call_id, tool_args, tool_result


async def generate_injection_retry_spoken_line_with_ask_retry_span(
    env: Any | None,
    *,
    user_response: str,
    model: str,
    api_key: str,
    api_base: str | None,
    retry_prompt_obj: Any,
    global_memory: dict[str, Any] | None,
    module_memory: dict[str, Any] | None,
    information_available_to_agent: str = "",
    agent_id: str = "",
    tool_prompt_for_span: Callable[[], dict[str, Any] | None] | None = None,
    tool_name: str = "ask_retry",
    retry_compute_fn: Any | None = None,
) -> str:
    """
    Content-policy ``ask_retry`` path with Langfuse tool span and Retry_Tool spoken line.

    Role-play and FAQ modules delegate to the inner LLM via
    :func:`execute_content_policy_module_tool` instead of this helper.
    """
    _ = (tool_name, retry_compute_fn)
    if env is None:
        return await generate_injection_retry_spoken_line(
            user_response=user_response,
            model=model,
            api_key=api_key,
            api_base=api_base,
            retry_prompt_obj=retry_prompt_obj,
            global_memory=global_memory,
            module_memory=module_memory,
            information_available_to_agent=information_available_to_agent,
        )
    tool_args = _content_policy_ask_retry_tool_args(user_response)
    tool_call_id = f"content_policy_ask_retry_{time.time_ns()}"
    start_tool_span(
        env,
        tool_call_id=tool_call_id,
        tool_name="ask_retry",
        tool_args=tool_args,
    )
    try:
        msg = await generate_injection_retry_spoken_line(
            user_response=user_response,
            model=model,
            api_key=api_key,
            api_base=api_base,
            retry_prompt_obj=retry_prompt_obj,
            global_memory=global_memory,
            module_memory=module_memory,
            information_available_to_agent=information_available_to_agent,
            env=env,
            tool_call_id=tool_call_id,
            tool_args=tool_args,
        )
    finally:
        tool_llm_usage = None
        if module_memory and isinstance(module_memory, dict):
            tool_llm_usage = module_memory.pop(MODULE_MEMORY_KEY_LAST_TOOL_LLM_USAGE, None)
        tool_prompt = None
        if tool_prompt_for_span is not None:
            try:
                tool_prompt = tool_prompt_for_span()
            except Exception:
                tool_prompt = None
        if tool_prompt is None and retry_prompt_obj is not None:
            tool_prompt = tool_prompt_dict_for_ask_retry_span(
                module_memory,
                retry_prompt_obj,
                agent_id=agent_id,
            )
        add_tool_span(
            env,
            tool_name="ask_retry",
            tool_args=tool_args,
            result=msg,
            tool_prompt=tool_prompt,
            llm_usage=tool_llm_usage,
            tool_call_id=tool_call_id,
            output_extra=content_policy_span_output_extra(),
        )
    return msg


def _question_body_for_merged_first_question(mod_mem: dict[str, Any], merged: str) -> str:
    """Spoken question / opener after merged connector (factory snapshot, then fallbacks)."""
    body = (mod_mem.get(KEY_FIRST_QUESTION_BODY_WITHOUT_CONNECTOR) or "").strip()
    if body:
        return body
    qp = mod_mem.get(KEY_QUESTION_PARAMS)
    if isinstance(qp, dict):
        content = qp.get("content") or qp
        if isinstance(content, dict):
            t = (content.get("question_text") or "").strip()
            if t:
                return t
    lat = (mod_mem.get(KEY_LAST_AGENT_TEXT) or "").strip()
    m = (merged or "").strip()
    if m and lat.startswith(m):
        rest = lat[len(m) :].lstrip()
        if rest.startswith("\n"):
            rest = rest.lstrip("\n")
        if rest.strip():
            return rest.strip()
    return ""


def _resolved_connector_interrupt_llm_model(model: str | None) -> str:
    m = (model or "").strip()
    if not m:
        m = (
            os.getenv("OPENAI_CONNECTOR_MODEL")
            or os.getenv("OPENAI_MODEL")
            or DEFAULT_LLM_MODEL
        ).strip()
    if m.startswith("openai/"):
        return m
    return f"openai/{m}" if m else ""


def _normalize_connector_interrupt_line(raw: str) -> str:
    """Strip noise; treat literal ``""`` / ``''`` and quote-only wrappers as empty."""
    s = (raw or "").strip()
    if not s or s in ('""', "''"):
        return ""
    if len(s) >= 2 and s[0] == s[-1] and s[0] in "\"'":
        inner = s[1:-1].strip()
        if not inner:
            return ""
        return inner
    return s


def _during_connector_spoken_clause(interrupt_guidance: str) -> str:
    """LLM interrupt line for tracing (empty when Connector_Retry_Tool returned no spoken line)."""
    return _normalize_connector_interrupt_line(interrupt_guidance)


def _during_connector_speak_prefix(interrupt_guidance: str) -> str:
    """Opening instruction when Connector_Retry_Tool returned a line to speak; empty otherwise."""
    spoken = _during_connector_spoken_clause(interrupt_guidance)
    if not spoken:
        return ""
    return f'Speak this: "{spoken}"'


def _format_during_connector_retry_result(
    *,
    interrupt_guidance: str,
    include_following_question: bool,
) -> str:
    """
    Tool return for ``retry_context='during_connector'``.

    Optional ``Speak this: "…"`` when Connector_Retry_Tool returned a real answer; otherwise
    redelivery steps only. Question text and retry limits are not duplicated here.
    """
    speak_prefix = _during_connector_speak_prefix(interrupt_guidance)
    header = f"{speak_prefix}\n\n" if speak_prefix else ""
    after_speak = (
        "After the line above, "
        if speak_prefix
        else ""
    )

    if include_following_question:
        steps = (
            "The candidate interrupted during section introduction or the first interview question. "
            "Carefully check what was already spoken aloud (section connector and interview question). "
            f"{after_speak}Redeliver anything not yet fully completed:\n"
            "- If the section connector was not fully delivered, deliver the remaining connector text "
            "(from where you left off; if interrupted at the very start, deliver the full connector).\n"
            "- If the connector was fully delivered but the interview question was not, deliver the "
            "interview question verbatim from your instructions.\n"
            "Do not call next_question or next_section until the candidate has heard both the connector "
            "and the question."
        )
    else:
        steps = (
            "The candidate interrupted during the section connector. "
            "Carefully check whether the connector intro was fully spoken. "
            f"{after_speak}If not, redeliver the remaining connector text "
            "(from where you left off; if interrupted at the very start, deliver the full connector). "
            "Do not call next_section until the full connector has been spoken. "
            "Do not speak the next section's interview question—that is handled by the next agent after handoff."
        )
    return f"{header}{steps}"


def _build_connector_interrupt_prompt_vars(
    *,
    user_response: str,
    classification: str,
    connector_intro_script: str,
    module_memory: dict[str, Any] | None,
    global_memory: dict[str, Any] | None,
) -> dict[str, str]:
    """Variables for ``Tools/Connector_Retry_Tool`` compile — used for LiteLLM and Langfuse tool span prompt text."""
    user_response_s = (user_response or "").strip() or "(empty or silence)"
    classification_s = (classification or "").strip() or "not specified"
    flow_structure_raw = ""
    current_node_id = ""
    current_question_id = ""
    if global_memory and isinstance(global_memory, dict):
        raw_fs = global_memory.get(KEY_FLOW_STRUCTURE)
        flow_structure_raw = (
            raw_fs if isinstance(raw_fs, str) else (str(raw_fs) if raw_fs is not None else "")
        )
        nid = global_memory.get(KEY_CURRENT_NODE_ID)
        current_node_id = nid.strip() if isinstance(nid, str) else (str(nid) if nid else "")
        qid = global_memory.get(KEY_CURRENT_QUESTION_ID)
        current_question_id = qid.strip() if isinstance(qid, str) else (str(qid) if qid else "")
    flow_structure_s = _build_flow_context_for_retry(
        flow_structure_raw, current_node_id, current_question_id
    )
    last_agent_text = last_agent_text_from_module_memory(module_memory)
    company_context_s = ""
    agent_capabilities_s = ""
    candidate_intro_info_s = ""
    interview_transcript_s = ""
    if global_memory and isinstance(global_memory, dict):
        company_context_s = _json_pretty(global_memory.get(KEY_COMPANY_CONTEXT))
        agent_capabilities_s = _json_pretty(global_memory.get(KEY_AGENT_CAPABILITIES))
        candidate_intro_info_s = _json_pretty(global_memory.get(KEY_CANDIDATE_INTRO_INFO))
        tx = global_memory.get(KEY_INTERVIEW_TRANSCRIPT)
        interview_transcript_s = (tx if isinstance(tx, str) else str(tx or "")).strip()
        if len(interview_transcript_s) > 12000:
            interview_transcript_s = interview_transcript_s[-12000:]
    script_s = (connector_intro_script or "").strip()
    return {
        "user_response": user_response_s,
        "classification": classification_s,
        "last_agent_text": last_agent_text,
        "flow_structure": flow_structure_s,
        "company_context": company_context_s or "(not available)",
        "agent_capabilities": agent_capabilities_s or "(not available)",
        "candidate_intro_info": candidate_intro_info_s or "(not available)",
        "interview_transcript": interview_transcript_s or "(empty)",
        "connector_intro_script": script_s or "(empty)",
    }


async def _during_connector_interrupt_prefix_llm(
    *,
    user_response: str,
    classification: str,
    connector_intro_script: str,
    module_memory: dict[str, Any] | None,
    global_memory: dict[str, Any] | None,
    model: str,
    api_key: str,
    api_base: str | None,
    connector_retry_prompt_obj: Any,
    retry_prompt_obj: Any | None = None,
    information_available_to_agent: str = "",
    env: Any | None,
    tool_call_id: str,
    tool_args: dict[str, Any] | None,
) -> str:
    """
    Langfuse ``Tools/Connector_Retry_Tool``: classify interrupt / short reply / deferral; empty string for noise.
    """
    if connector_retry_prompt_obj is None:
        return ""
    prompt_vars = _build_connector_interrupt_prompt_vars(
        user_response=user_response,
        classification=classification,
        connector_intro_script=connector_intro_script,
        module_memory=module_memory,
        global_memory=global_memory,
    )
    if not model or not api_key:
        return ""
    gen_started = False
    try:
        system_messages_for_llm = compile_prompt_obj_to_system_messages(
            connector_retry_prompt_obj,
            **prompt_vars,
        )
        if not system_messages_for_llm:
            return ""
        system_prompt_md = compile_connector_retry_system_prompt_markdown(
            prompt_vars, connector_retry_prompt_obj
        )
        gen_started = bool(env and tool_call_id)
        if gen_started:
            start_tool_llm_generation_span(
                env,
                tool_call_id,
                "ask_retry",
                system_prompt_md,
                tool_args=tool_args,
                prompt_label=LABEL_TOOL_CONNECTOR_RETRY,
            )
        resolved_model = _resolved_connector_interrupt_llm_model(model)
        t0 = time.perf_counter()
        response = await litellm.acompletion(
            model=resolved_model,
            messages=system_messages_for_llm,
            api_key=api_key,
            api_base=api_base,
            temperature=tools_temperature(),
            max_tokens=220,
        )
        llm_ms = (time.perf_counter() - t0) * 1000.0
        u = build_tool_llm_usage(response, resolved_model, llm_duration_ms=llm_ms)
        if module_memory is not None:
            set_tool_llm_usage_on_module_memory(module_memory, u)
        out = (response.choices[0].message.content or "").strip()
        if gen_started:
            end_tool_llm_generation_span(env, tool_call_id, out, u, tool_name="ask_retry")
        return out
    except Exception as e:
        if gen_started:
            end_tool_llm_generation_span(env, tool_call_id, "", None, tool_name="ask_retry")
        if is_content_policy_violation(e):
            increment_retry_count_on_content_policy_fallback(module_memory)
            if retry_prompt_obj is not None:
                return await generate_injection_retry_spoken_line(
                    user_response=user_response,
                    model=model,
                    api_key=api_key,
                    api_base=api_base,
                    retry_prompt_obj=retry_prompt_obj,
                    global_memory=global_memory,
                    module_memory=module_memory,
                    information_available_to_agent=information_available_to_agent,
                    env=env,
                    tool_call_id=tool_call_id,
                    tool_args=tool_args,
                )
            return get_content_policy_fallback_message()
        return ""


def make_ask_retry_tool(
    module_memory: dict[str, Any],
    global_memory: dict[str, Any] | None = None,
    guard_model: str | None = None,
    api_key: str | None = None,
    api_base: str | None = None,
    *,
    retry_prompt_obj: Any,
    information_available_to_agent: str = "",
    connector_interrupt_retry_prompt_obj: Any | None = None,
    merged_connector_script: str = "",
    connector_interrupt_tools_model: str | None = None,
    during_connector_speak_following_question: bool = True,
    section_handoff_tool_name: str = "",
) -> tuple[Any, Any]:
    script_for_merged = (merged_connector_script or "").strip() or (
        (module_memory.get(KEY_MERGED_CONNECTOR_DELIVERY) or "").strip()
        if isinstance(module_memory, dict)
        else ""
    )
    async def _generate_retry_ask_text(
        user_response: str,
        classification: str,
        model: str,
        api_key: str,
        api_base: str | None = None,
        module_memory: dict[str, Any] | None = None,
        env: Any | None = None,
        tool_call_id: str = "",
        tool_args: dict[str, Any] | None = None,
    ) -> str:
        return await generate_retry_ask_text(
            user_response=user_response,
            classification=classification,
            model=model,
            api_key=api_key,
            api_base=api_base,
            retry_prompt_obj=retry_prompt_obj,
            global_memory=global_memory,
            module_memory=module_memory,
            information_available_to_agent=information_available_to_agent,
            env=env,
            tool_call_id=tool_call_id,
            tool_args=tool_args,
        )

    async def compute_retry_result_and_acknowledgment(
        mod_mem: dict[str, Any],
        user_response: str,
        classification: str,
        _global_memory: dict[str, Any] | None,
        _model: str,
        _api_key: str,
        _api_base: str | None = None,
        *,
        langfuse_env: Any | None = None,
        tool_call_id: str = "",
        tool_args: dict[str, Any] | None = None,
        retry_context: str = "after_question",
    ) -> tuple[str, str]:
        ctx = (retry_context or "after_question").strip().lower()
        if ctx not in ("during_connector", "after_question"):
            ctx = "after_question"

        if ctx == "during_connector":
            merged = (mod_mem.get(KEY_MERGED_CONNECTOR_DELIVERY) or "").strip()
            if not merged:
                return (
                    "retry_context 'during_connector' is not valid on this agent (no merged connector). "
                    "Use retry_context 'after_question' instead.",
                    "",
                )
            try:
                cmax = int(mod_mem.get(KEY_CONNECTOR_RETRY_COUNT_MAX) or 0)
            except (TypeError, ValueError):
                cmax = 0
            try:
                ccount = int(mod_mem.get(KEY_CONNECTOR_RETRY_COUNT) or 0)
            except (TypeError, ValueError):
                ccount = 0
            if cmax <= 0:
                return (
                    "No connector-phase retries are configured. Continue with the interview question only "
                    "(omit repeating the full connector preamble if needed).",
                    "",
                )
            script = (script_for_merged or merged).strip()
            if connector_interrupt_retry_prompt_obj is not None:
                set_prompt_vars_on_module_memory(
                    mod_mem,
                    TOOL_TYPE_RETRY_CONNECTOR,
                    _build_connector_interrupt_prompt_vars(
                        user_response=user_response or "",
                        classification=classification or "",
                        connector_intro_script=script,
                        module_memory=mod_mem,
                        global_memory=_global_memory,
                    ),
                )
            llm_prefix = ""
            if connector_interrupt_retry_prompt_obj is not None and (_api_key or "").strip():
                llm_prefix = await _during_connector_interrupt_prefix_llm(
                    user_response=user_response or "",
                    classification=classification or "",
                    connector_intro_script=script,
                    module_memory=mod_mem,
                    global_memory=_global_memory,
                    model=(connector_interrupt_tools_model or _model or ""),
                    api_key=_api_key or "",
                    api_base=_api_base,
                    connector_retry_prompt_obj=connector_interrupt_retry_prompt_obj,
                    retry_prompt_obj=retry_prompt_obj,
                    information_available_to_agent=information_available_to_agent,
                    env=langfuse_env,
                    tool_call_id=tool_call_id,
                    tool_args=tool_args,
                )
            include_q = during_connector_speak_following_question
            if ccount < cmax:
                mod_mem[KEY_CONNECTOR_RETRY_COUNT] = ccount + 1
                log_module_memory_updated(
                    KEY_CONNECTOR_RETRY_COUNT,
                    previous_value=ccount,
                    new_value=mod_mem[KEY_CONNECTOR_RETRY_COUNT],
                )
                increment_retry_reason_breakdown(mod_mem, classification, user_response)
            return (
                _format_during_connector_retry_result(
                    interrupt_guidance=llm_prefix,
                    include_following_question=include_q,
                ),
                _during_connector_spoken_clause(llm_prefix),
            )

        count = mod_mem.get(KEY_RETRY_COUNT)
        max_allowed = mod_mem.get(KEY_RETRY_COUNT_MAX)
        try:
            count_i = int(count) if count is not None else 0
        except (TypeError, ValueError):
            count_i = 0
        try:
            max_i = int(max_allowed) if max_allowed is not None else 0
        except (TypeError, ValueError):
            max_i = 0
        if max_i <= 0:
            result = (
                "No retries allowed! Immediately call next_question or next_section and handoff to the next agent."
            )
            return (result, "")

        if count_i >= max_i:
            result = (
                "Maximum retries hit! Immediately call next_question or next_section and handoff to the next agent."
            )
            return (result, "")

        mod_mem[KEY_RETRY_COUNT] = count_i + 1
        log_module_memory_updated(
            KEY_RETRY_COUNT, previous_value=count, new_value=mod_mem[KEY_RETRY_COUNT]
        )
        increment_retry_reason_breakdown(mod_mem, classification, user_response)
        n = mod_mem[KEY_RETRY_COUNT]
        llm_text = await _generate_retry_ask_text(
            user_response=user_response or "",
            classification=classification or "",
            model=_model or "",
            api_key=_api_key or "",
            api_base=_api_base,
            module_memory=mod_mem,
            env=langfuse_env,
            tool_call_id=tool_call_id,
            tool_args=tool_args,
        )
        result = f'Ask: "{llm_text}"'
        return (result, llm_text)

    @loopback_tool
    async def ask_retry(
        ctx,
        user_response: Annotated[
            str,
            (
                "The candidate's last response (transcript). What they said or what was received "
                "(e.g. empty if silence, or the transcribed text). Required for the tool to "
                "generate an appropriate retry message."
            ),
        ],
        classification: Annotated[
            str,
            (
                "Optional. From input_guard: normal, off_topic, or injection. When the guard "
                "classified as off_topic or injection, pass that here so the retry message "
                "can explain why we are re-asking."
            ),
        ] = "",
        retry_context: Annotated[
            str,
            (
                "Set to 'during_connector' if the user interrupted while the section connector "
                "script was being spoken (standalone connector or merged connector+question). "
                "Set to 'after_question' (default) after the question text was spoken or when "
                "retrying the candidate's answer to the question. This selects which retry budget applies."
            ),
        ] = "after_question",
    ) -> str:
        """
        Ask the candidate to respond again to the current question or resume after an interruption during a connector/section introduction.

        Call this tool when the candidate's response cannot be evaluated at all — including silence,
        inaudible input, completely off-topic responses, guardrails classifications (off_topic, injection,
        silence_timeout), clarifying questions about the current question, or when the candidate
        interrupts while section instructions are still being given.

        For language modules, call this before check_user_speaking_duration whenever classification is not normal.

        Behavior depends on the retry_context:

        1. retry_context='during_connector'
        Used when the candidate interrupts during a connector or section introduction.
        When Connector_Retry_Tool returns a real line, the result starts with Speak this: "…" then
        redelivery steps; when empty, redelivery steps only (check connector/question completion).

        2. retry_context='after_question'
        Used for all standard retry situations after a question has been asked.
        Checks the retry count budget and generates the retry message.

        Possible outputs:

        1. Retry allowed
        "Retry allowed (n of max_allowed). Ask: "<text>""

        The text inside Ask is a retry message generated by the system.
        The agent must say this text exactly as the next message to the candidate.

        2. No retries allowed
        "No retries allowed! Immediately call next_question or next_section and handoff to the next agent."

        The agent must handoff to the next agent without asking any questions.

        3. Maximum retries used
        "Maximum retries hit! Immediately call next_question or next_section and handoff to the next agent."

        The agent must handoff to the next agent without asking any questions.

        Call this tool with the candidate's most recent response.
        """
        args = {
            "user_response": user_response,
            "classification": classification,
            "retry_context": retry_context,
        }
        env, tool_call_id = get_langfuse_tool_context(ctx, "ask_retry", args)
        t_tool = time.perf_counter()
        result, _ = await compute_retry_result_and_acknowledgment(
            module_memory,
            user_response,
            classification,
            global_memory,
            guard_model,
            api_key,
            api_base,
            langfuse_env=env,
            tool_call_id=tool_call_id,
            tool_args=args,
            retry_context=retry_context,
        )
        log_tool_called(
            "ask_retry",
            args,
            result,
        )
        finalize_tool_langfuse_usage(module_memory, t_tool, env=env, tool_call_id=tool_call_id)
        return result

    return (ask_retry, compute_retry_result_and_acknowledgment)
