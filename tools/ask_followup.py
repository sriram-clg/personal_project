"""Loopback tool: ask_followup (generative or from-list follow-ups)."""

from __future__ import annotations

import time
from typing import Annotated, Any

import litellm
from line.llm_agent import loopback_tool

from src.logging.flow_logger import log_module_memory_updated, log_tool_called
from prompts.langfuse_prompts import (
    LABEL_TOOL_GENERATIVE_FOLLOWUP,
    LABEL_TOOL_SELECTIVE_FOLLOWUP,
)
from src.logging.observability_tracing import end_tool_llm_generation_span, start_tool_llm_generation_span
from src.memory import KEY_FOLLOWUP_COUNT, KEY_FOLLOWUP_COUNT_MAX, KEY_FOLLOWUPS_ASKED

from src.litellm_content_fallback import is_content_policy_violation
from src.memory import increment_retry_count_on_content_policy_fallback
from tools.ask_retry import generate_injection_retry_spoken_line

from tools._common import (
    FOLLOWUP_TYPE_FROM_LIST,
    FOLLOWUP_TYPE_GENERATIVE,
    TOOL_TYPE_GENERATIVE_FOLLOWUP,
    TOOL_TYPE_SELECTIVE_FOLLOWUP,
    compile_followup_system_prompt_markdown,
    compile_prompt_obj_to_system_messages,
    finalize_tool_langfuse_usage,
    get_langfuse_tool_context,
    last_agent_text_from_module_memory,
    normalize_followup_type,
    set_prompt_vars_on_module_memory,
    set_tool_llm_usage_on_module_memory,
    build_tool_llm_usage,
    tools_llm_model,
    tools_temperature,
)


def make_ask_followup_tool(
    module_memory: dict[str, Any],
    fixed_followups: list[str] | None = None,
    followup_type: str | None = None,
    boundary_prompt: str | None = None,
    llm_model: str | None = None,
    llm_api_key: str | None = None,
    llm_api_base: str | None = None,
    *,
    generative_prompt_obj: Any,
    selective_prompt_obj: Any,
    information_available_to_agent: str = "",
    retry_prompt_obj: Any | None = None,
    global_memory: dict[str, Any] | None = None,
) -> Any:
    fixed = [s for s in (fixed_followups or []) if s and str(s).strip()]
    ftype = normalize_followup_type(followup_type)
    if not followup_type and fixed:
        ftype = FOLLOWUP_TYPE_FROM_LIST

    async def _generate_followup_with_llm(
        user_response: str,
        boundary_str: str,
        model: str,
        api_key: str,
        api_base: str | None,
        mod_mem: dict[str, Any] | None,
        env: Any | None = None,
        tool_call_id: str = "",
        tool_args: dict[str, Any] | None = None,
    ) -> str:
        last_agent_text = last_agent_text_from_module_memory(mod_mem)
        # Append module_description from module_memory to information_available_to_agent
        info_available = information_available_to_agent or ""
        if mod_mem and isinstance(mod_mem, dict):
            from src.memory import KEY_MODULE_DESCRIPTION
            from prompts.prompt_variable_labels import PROMPT_VARIABLE_LABELS
            mod_desc = (mod_mem.get(KEY_MODULE_DESCRIPTION) or "").strip()
            if mod_desc:
                label = PROMPT_VARIABLE_LABELS.get("module_description", "Module_Description")
                info_line = f"{label}: {mod_desc}"
                info_available = f"{info_available}\n{info_line}".strip() if info_available else info_line
        system_messages_for_llm = compile_prompt_obj_to_system_messages(
            generative_prompt_obj,
            candidate_response=user_response or "(empty)",
            boundary_prompt=boundary_str or "",
            information_available_to_agent=info_available,
            last_agent_text=last_agent_text,
        )
        if not system_messages_for_llm:
            return "Could you elaborate a bit more on that?"
        if mod_mem is not None:
            set_prompt_vars_on_module_memory(
                mod_mem,
                TOOL_TYPE_GENERATIVE_FOLLOWUP,
                {
                    "candidate_response": user_response or "(empty)",
                    "boundary_prompt": boundary_str or "",
                    "information_available_to_agent": info_available,
                    "last_agent_text": last_agent_text,
                },
            )
        system_prompt_md = compile_followup_system_prompt_markdown(
            TOOL_TYPE_GENERATIVE_FOLLOWUP,
            {
                "candidate_response": user_response or "(empty)",
                "boundary_prompt": boundary_str or "",
                "information_available_to_agent": info_available,
                "last_agent_text": last_agent_text,
            },
            generative_prompt_obj,
        )
        gen_started = bool(env and tool_call_id)
        if gen_started:
            start_tool_llm_generation_span(
                env,
                tool_call_id,
                "ask_followup",
                system_prompt_md,
                tool_args=tool_args,
                prompt_label=LABEL_TOOL_GENERATIVE_FOLLOWUP,
            )
        try:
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
            if mod_mem is not None:
                set_tool_llm_usage_on_module_memory(mod_mem, u)
            out = (response.choices[0].message.content or "").strip()
            out = out if out else "Could you elaborate a bit more on that?"
            if gen_started:
                end_tool_llm_generation_span(env, tool_call_id, out, u, tool_name="ask_followup")
            return out
        except Exception as e:
            if gen_started:
                end_tool_llm_generation_span(env, tool_call_id, "", None, tool_name="ask_followup")
            if is_content_policy_violation(e):
                increment_retry_count_on_content_policy_fallback(mod_mem)
                if retry_prompt_obj is not None:
                    return await generate_injection_retry_spoken_line(
                        user_response=user_response,
                        model=model,
                        api_key=api_key,
                        api_base=api_base,
                        retry_prompt_obj=retry_prompt_obj,
                        global_memory=global_memory,
                        module_memory=mod_mem,
                        information_available_to_agent=information_available_to_agent,
                        env=env,
                        tool_call_id=tool_call_id,
                        tool_args=tool_args,
                    )
                from src.litellm_content_fallback import get_content_policy_fallback_message

                return get_content_policy_fallback_message()
            return "Could you elaborate a bit more on that?"

    async def _select_most_relevant_followup_from_list(
        user_response: str,
        unasked_questions: list[str],
        model: str,
        api_key: str,
        api_base: str | None,
        mod_mem: dict[str, Any] | None,
        env: Any | None = None,
        tool_call_id: str = "",
        tool_args: dict[str, Any] | None = None,
    ) -> str:
        if not unasked_questions:
            return ""
        if len(unasked_questions) == 1:
            return unasked_questions[0].strip()
        followup_options = "\n".join(f"{i}. {q.strip()}" for i, q in enumerate(unasked_questions, 1))
        last_agent_text = last_agent_text_from_module_memory(mod_mem)
        # Append module_description from module_memory to information_available_to_agent
        info_available = information_available_to_agent or ""
        if mod_mem and isinstance(mod_mem, dict):
            from src.memory import KEY_MODULE_DESCRIPTION
            from prompts.prompt_variable_labels import PROMPT_VARIABLE_LABELS
            mod_desc = (mod_mem.get(KEY_MODULE_DESCRIPTION) or "").strip()
            if mod_desc:
                label = PROMPT_VARIABLE_LABELS.get("module_description", "Module_Description")
                info_line = f"{label}: {mod_desc}"
                info_available = f"{info_available}\n{info_line}".strip() if info_available else info_line
        system_messages_for_llm = compile_prompt_obj_to_system_messages(
            selective_prompt_obj,
            candidate_response=user_response or "(empty)",
            followup_options=followup_options,
            information_available_to_agent=info_available,
            last_agent_text=last_agent_text,
        )
        if not system_messages_for_llm:
            return unasked_questions[0].strip()
        if mod_mem is not None:
            set_prompt_vars_on_module_memory(
                mod_mem,
                TOOL_TYPE_SELECTIVE_FOLLOWUP,
                {
                    "candidate_response": user_response or "(empty)",
                    "followup_options": followup_options,
                    "information_available_to_agent": info_available,
                    "last_agent_text": last_agent_text,
                },
            )
        system_prompt_md = compile_followup_system_prompt_markdown(
            TOOL_TYPE_SELECTIVE_FOLLOWUP,
            {
                "candidate_response": user_response or "(empty)",
                "followup_options": followup_options,
                "information_available_to_agent": info_available,
                "last_agent_text": last_agent_text,
            },
            selective_prompt_obj,
        )
        gen_started = bool(env and tool_call_id)
        if gen_started:
            start_tool_llm_generation_span(
                env,
                tool_call_id,
                "ask_followup",
                system_prompt_md,
                tool_args=tool_args,
                prompt_label=LABEL_TOOL_SELECTIVE_FOLLOWUP,
            )
        try:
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
            if mod_mem is not None:
                set_tool_llm_usage_on_module_memory(mod_mem, u)
            out = (response.choices[0].message.content or "").strip()
            if not out:
                pick = unasked_questions[0].strip()
                if gen_started:
                    end_tool_llm_generation_span(env, tool_call_id, pick, u, tool_name="ask_followup")
                return pick
            out_clean = out.strip().strip('."')
            for q in unasked_questions:
                if q.strip() == out_clean or out_clean in q.strip() or q.strip() in out_clean:
                    picked = q.strip()
                    if gen_started:
                        end_tool_llm_generation_span(env, tool_call_id, picked, u, tool_name="ask_followup")
                    return picked
            picked = unasked_questions[0].strip()
            if gen_started:
                end_tool_llm_generation_span(env, tool_call_id, picked, u, tool_name="ask_followup")
            return picked
        except Exception as e:
            if gen_started:
                end_tool_llm_generation_span(env, tool_call_id, "", None, tool_name="ask_followup")
            if is_content_policy_violation(e):
                increment_retry_count_on_content_policy_fallback(mod_mem)
                if retry_prompt_obj is not None:
                    return await generate_injection_retry_spoken_line(
                        user_response=user_response,
                        model=model,
                        api_key=api_key,
                        api_base=api_base,
                        retry_prompt_obj=retry_prompt_obj,
                        global_memory=global_memory,
                        module_memory=mod_mem,
                        information_available_to_agent=information_available_to_agent,
                        env=env,
                        tool_call_id=tool_call_id,
                        tool_args=tool_args,
                    )
                from src.litellm_content_fallback import get_content_policy_fallback_message

                return get_content_policy_fallback_message()
            return unasked_questions[0].strip()

    if ftype == FOLLOWUP_TYPE_GENERATIVE:
        boundary_str = (boundary_prompt or "").strip()
        model = llm_model or ""
        api_key = llm_api_key or ""
        api_base = llm_api_base

        @loopback_tool
        async def ask_followup(
            ctx,
            user_response: Annotated[
                str,
                "The candidate's last response. Used with rubrics to generate one follow-up question about what is still missing or unclear.",
            ],
        ) -> str:
            """
            Generate a follow-up question based on the candidate's response.

            Call this tool when the candidate's response is relevant to the question but incomplete —
            including partially answered questions, vague responses that are not off-topic, answers
            missing one or more rubric criteria, or logically inconsistent responses. Never call this
            tool for silence, off-topic responses, or guardrails classifications (off_topic, injection, silence_timeout).
            Only call after input_guard classification is normal. For off_topic, injection, or silence_timeout,
            call ask_retry instead.

            The tool analyzes the original question, evaluation rubrics, and the
            candidate's response to determine what important information is still missing.

            Possible outputs:

            1. Follow-up allowed
            "Follow-up allowed (n of max_allowed). Ask: "<text>""

            The text inside Ask is the follow-up question generated by the system.
            The agent must say this text exactly as the next message to the candidate.

            2. No follow-ups allowed
            "No follow-ups allowed! Immediately call next_question or next_section and handoff to the next agent."

            The agent must handoff to the next agent without asking any questions.

            3. Maximum follow-ups used
            "Maximum follow-ups hit! Immediately call next_question or next_section and handoff to the next agent."

            The agent must handoff to the next agent without asking any questions.


            Call this tool with the candidate's most recent response.
            """
            args = {"user_response": user_response}
            env, tool_call_id = get_langfuse_tool_context(ctx, "ask_followup", args)
            t_tool = time.perf_counter()
            count = module_memory.get(KEY_FOLLOWUP_COUNT)
            max_allowed = module_memory.get(KEY_FOLLOWUP_COUNT_MAX)
            if max_allowed <= 0:
                result = (
                    "No follow-ups allowed! Immediately call next_question or next_section and handoff to the next agent."
                )
                log_tool_called("ask_followup", args, result)
                finalize_tool_langfuse_usage(module_memory, t_tool, env=env, tool_call_id=tool_call_id)
                return result

            if count >= max_allowed:
                result = (
                    "Maximum follow-ups hit! Immediately call next_question or next_section and handoff to the next agent."
                )
                log_tool_called("ask_followup", args, result)
                finalize_tool_langfuse_usage(module_memory, t_tool, env=env, tool_call_id=tool_call_id)
                return result

            if not user_response or not str(user_response).strip():
                result = "Provide the candidate's response so a follow-up can be generated. If they did not respond, use ask_retry instead."
                log_tool_called("ask_followup", args, result)
                finalize_tool_langfuse_usage(module_memory, t_tool, env=env, tool_call_id=tool_call_id)
                return result
            prompt = await _generate_followup_with_llm(
                str(user_response).strip(),
                boundary_str,
                model,
                api_key,
                api_base,
                module_memory,
                env,
                tool_call_id,
                args,
            )
            module_memory[KEY_FOLLOWUP_COUNT] = count + 1
            log_module_memory_updated(
                KEY_FOLLOWUP_COUNT, previous_value=count, new_value=module_memory[KEY_FOLLOWUP_COUNT]
            )
            result = f"Ask: \"{prompt}\""
            log_tool_called("ask_followup", args, result)
            finalize_tool_langfuse_usage(module_memory, t_tool, env=env, tool_call_id=tool_call_id)
            return result

        return ask_followup

    asked_key = KEY_FOLLOWUPS_ASKED
    fixed_list = fixed
    model = llm_model or ""
    api_key = llm_api_key or ""
    api_base = llm_api_base

    @loopback_tool
    async def ask_followup(
        ctx,
        user_response: Annotated[
            str,
            "The candidate's last response. The tool will analyse the list of follow-ups and return the most relevant one to ask from the available (not yet asked) list.",
        ],
    ) -> str:
        """
        Select the most relevant follow-up question from a predefined list.

        Call this tool when the candidate's response is relevant to the question but incomplete —
        including partially answered questions, vague responses that are not off-topic, answers
        missing one or more rubric criteria, or logically inconsistent responses. Never call this
        tool for silence, off-topic responses, or guardrails classifications (off_topic, injection, silence_timeout).
        Only call after input_guard classification is normal. For off_topic, injection, or silence_timeout,
        call ask_retry instead.

        The tool analyzes the candidate's response and chooses the best follow-up
        from the available unasked follow-ups while respecting the follow-up limit.

        Possible outputs:

        1. Follow-up allowed
        "Follow-up allowed (n of max_allowed). Ask: "<text>""

        The text inside Ask is the selected follow-up question.
        The agent must say this text exactly as the next message to the candidate.

        2. No follow-ups allowed
        "No follow-ups allowed! Immediately call next_question or next_section and handoff to the next agent."

        The agent must handoff to the next agent without asking any questions.

        3. Maximum follow-ups used
        "Maximum follow-ups hit! Immediately call next_question or next_section and handoff to the next agent."

        The agent must handoff to the next agent without asking any questions.


        Call this tool with the candidate's most recent response.
        """
        args = {"user_response": user_response}
        env, tool_call_id = get_langfuse_tool_context(ctx, "ask_followup", args)
        t_tool = time.perf_counter()
        count = module_memory.get(KEY_FOLLOWUP_COUNT)
        max_allowed = module_memory.get(KEY_FOLLOWUP_COUNT_MAX)

        if max_allowed <= 0:
            result = (
                "No follow-ups allowed! Immediately call next_question or next_section and handoff to the next agent."
            )
            log_tool_called("ask_followup", args, result)
            finalize_tool_langfuse_usage(module_memory, t_tool, env=env, tool_call_id=tool_call_id)
            return result

        if count >= max_allowed:
            result = (
                "Maximum follow-ups hit! Immediately call next_question or next_section and handoff to the next agent."
            )
            log_tool_called("ask_followup", args, result)
            finalize_tool_langfuse_usage(module_memory, t_tool, env=env, tool_call_id=tool_call_id)
            return result

        if not fixed_list:
            result = "Immediately call next_question or next_section and handoff to the next agent."
            log_tool_called("ask_followup", args, result)
            finalize_tool_langfuse_usage(module_memory, t_tool, env=env, tool_call_id=tool_call_id)
            return result
        asked: list[int] = module_memory.get(asked_key) or []
        if not isinstance(asked, list):
            asked = []
        unasked_indices = [i for i in range(1, len(fixed_list) + 1) if i not in asked]
        if not unasked_indices:
            result = "All predefined follow-ups have already been asked. Proceed to next_question or next_section."
            log_tool_called("ask_followup", args, result)
            finalize_tool_langfuse_usage(module_memory, t_tool, env=env, tool_call_id=tool_call_id)
            return result
        unasked_questions = [fixed_list[i - 1].strip() for i in unasked_indices]
        if not user_response or not str(user_response).strip():
            result = "Provide the candidate's response so the most relevant follow-up from the list can be chosen. If they did not respond, use ask_retry instead."
            log_tool_called("ask_followup", args, result)
            finalize_tool_langfuse_usage(module_memory, t_tool, env=env, tool_call_id=tool_call_id)
            return result
        chosen_text = await _select_most_relevant_followup_from_list(
            str(user_response).strip(),
            unasked_questions,
            model,
            api_key,
            api_base,
            module_memory,
            env,
            tool_call_id,
            args,
        )
        chosen_index = None
        for i in range(1, len(fixed_list) + 1):
            if i not in asked and (
                fixed_list[i - 1].strip() == chosen_text
                or chosen_text in fixed_list[i - 1].strip()
                or fixed_list[i - 1].strip() in chosen_text
            ):
                chosen_index = i
                break
        if chosen_index is None:
            chosen_index = unasked_indices[0]
            chosen_text = fixed_list[chosen_index - 1].strip()
        module_memory[asked_key] = list(asked) + [chosen_index]
        module_memory[KEY_FOLLOWUP_COUNT] = count + 1
        log_module_memory_updated(
            KEY_FOLLOWUP_COUNT, previous_value=count, new_value=module_memory[KEY_FOLLOWUP_COUNT]
        )
        result = f"Ask: \"{chosen_text}\""
        log_tool_called("ask_followup", args, result)
        finalize_tool_langfuse_usage(module_memory, t_tool, env=env, tool_call_id=tool_call_id)
        return result

    return ask_followup
