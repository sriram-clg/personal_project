"""Loopback tool: accept_candidate_question for q_and_a modules."""

from __future__ import annotations

import time
from typing import Annotated, Any

from line.llm_agent import loopback_tool

from src.logging.flow_logger import log_module_memory_updated, log_tool_called

from src.memory import KEY_RETRY_COUNT, KEY_RETRY_COUNT_MAX

from tools._common import finalize_tool_langfuse_usage, get_langfuse_tool_context


def compute_accept_candidate_question_result(
    module_memory: dict[str, Any],
    candidate_question: str,
) -> str:
    """Shared logic for ``accept_candidate_question`` (loopback tool and content-policy fallback)."""
    _ = candidate_question
    try:
        count = int(module_memory.get(KEY_RETRY_COUNT, 0))
    except (TypeError, ValueError):
        count = 0
    try:
        max_allowed = int(module_memory.get(KEY_RETRY_COUNT_MAX, 0))
    except (TypeError, ValueError):
        max_allowed = 0
    if max_allowed <= 0:
        return "No questions allowed. Immediately call next_section and hand off to the next agent."
    if count >= max_allowed:
        return "Maximum questions reached. Immediately call next_section and hand off to the next agent."
    prev = module_memory.get(KEY_RETRY_COUNT)
    module_memory[KEY_RETRY_COUNT] = count + 1
    log_module_memory_updated(
        KEY_RETRY_COUNT, previous_value=prev, new_value=module_memory[KEY_RETRY_COUNT]
    )
    n = module_memory[KEY_RETRY_COUNT]
    return (
        f"Question allowed ({n} of {max_allowed}). "
        "Answer the candidate's question using the FAQ and your instructions."
    )


def make_q_and_a_accept_question_tool(
    module_memory: dict[str, Any],
) -> tuple[Any, Any]:
    async def compute_q_and_a_deflection(
        mod_mem: dict[str, Any],
        user_response: str,
        classification: str,
        classification_reason: str,
        _global_memory: dict[str, Any] | None,
        _model: str = "",
        _api_key: str = "",
        _api_base: str | None = None,
    ) -> tuple[str, str]:
        _ = (mod_mem, user_response, classification, classification_reason)
        result = (
            "If you have any questions about the role, salary, process, or company, ask now. "
            "Otherwise say you have no more questions so we can move on."
        )
        ack = "If you have any questions, feel free to ask. Otherwise let me know when you're done."
        return (result, ack)

    @loopback_tool
    async def accept_candidate_question(
        ctx,
        candidate_question: Annotated[
            str,
            "The candidate's question (what they asked). Used to record that one question slot was used; answer their question in your next response.",
        ] = "",
    ) -> str:
        """
        Call this when the candidate has asked a question. The tool tracks how many
        questions have been accepted. If under the limit, you may answer. If the limit
        is reached, hand off to the next agent.

        Possible outputs:

        1. Question allowed
        "Question allowed (n of max). Answer the candidate's question using the FAQ and your instructions."

        Answer their question in your next message. Then wait for their next input (another question or "no more questions").

        2. No questions allowed
        "No questions allowed. Immediately call next_section and hand off to the next agent."

        3. Maximum questions reached
        "Maximum questions reached. Immediately call next_section and hand off to the next agent."

        When the candidate says they have no more questions, do not call this tool; call next_section directly to hand off.
        """
        args = {"candidate_question": (candidate_question or "").strip() or "(recorded)"}
        env, tool_call_id = get_langfuse_tool_context(ctx, "accept_candidate_question", args)
        t_tool = time.perf_counter()
        result = compute_accept_candidate_question_result(module_memory, args["candidate_question"])
        log_tool_called("accept_candidate_question", args, result)
        finalize_tool_langfuse_usage(module_memory, t_tool, env=env, tool_call_id=tool_call_id)
        return result

    return (accept_candidate_question, compute_q_and_a_deflection)
