"""Loopback tool: report_role_play_goal — analytics-only role-play goal milestones (empty return)."""

from __future__ import annotations

import time
from typing import Annotated, Any

from line.llm_agent import loopback_tool

from src.logging.flow_logger import log_tool_called

from tools._common import finalize_tool_langfuse_usage, get_langfuse_tool_context

# List[int] of goal_number already reported (JSON-serializable; dedupes duplicate calls).
KEY_ROLE_PLAY_REPORTED_GOALS: str = "_role_play_reported_goal_numbers"


def make_report_role_play_goal_tool(
    module_memory: dict[str, Any],
    *,
    tool_description: str,
    scenario_id: str,
    question_id: str,
) -> Any:

    @loopback_tool
    async def report_role_play_goal(
        ctx,
        goal_number: Annotated[
            int,
            "1-based index of the single numbered GOAL whose criterion was first satisfied this session "
            "(GOAL 1 → 1, GOAL 2 → 2). Call separately for each goal as it becomes satisfied; "
            "do not wait until the end of the scenario or until next_section.",
        ],
        reason: Annotated[
            str,
            "One short factual line for logs: what in the dialogue satisfied this goal’s criterion only. "
            "Not spoken to the candidate.",
        ],
    ) -> str:
        """
        Call when a numbered role-play goal is first achieved. Pass goal_number (1-based) and a short
        reason for analysts. This tool is for analytics only; it returns no text.
        """
        reason_s = (reason or "").strip()
        args = {
            "goal_number": goal_number,
            "reason": reason_s,
            "scenario_id": scenario_id,
            "question_id": question_id,
        }
        reported = module_memory.get(KEY_ROLE_PLAY_REPORTED_GOALS)
        if not isinstance(reported, list):
            reported = []
            module_memory[KEY_ROLE_PLAY_REPORTED_GOALS] = reported
        try:
            gn = int(goal_number)
        except (TypeError, ValueError):
            gn = 0
        if gn <= 0:
            return ""
        if gn in reported:
            return ""
        reported.append(gn)
        env, tool_call_id = get_langfuse_tool_context(ctx, "report_role_play_goal", args)
        t_tool = time.perf_counter()
        log_tool_called("report_role_play_goal", args, "")
        finalize_tool_langfuse_usage(module_memory, t_tool, env=env, tool_call_id=tool_call_id)
        return ""

    return report_role_play_goal
