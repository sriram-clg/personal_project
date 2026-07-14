"""Loopback tool: store_candidate_info in global memory."""

from __future__ import annotations

import time
from typing import Annotated, Any

from line.llm_agent import loopback_tool

from src.logging.flow_logger import log_global_memory_updated, log_tool_called

from src.memory import (
    CANDIDATE_EDUCATION,
    CANDIDATE_NAME,
    CANDIDATE_SPECIALIZATION,
    CANDIDATE_WORK_EXPERIENCE,
    KEY_CANDIDATE_INTRO_INFO,
)

from tools._common import finalize_tool_langfuse_usage, get_langfuse_tool_context


def make_store_candidate_info_tool(global_memory: dict[str, Any]) -> Any:
    @loopback_tool
    async def store_candidate_info(
        ctx,
        candidate_name: Annotated[
            str | None,
            "Full name of the candidate, if provided.",
        ] = None,
        education: Annotated[
            str | None,
            "Education background (e.g. degree, institution, year).",
        ] = None,
        specialization: Annotated[
            str | None,
            "Specialization or field of study.",
        ] = None,
        work_experience: Annotated[
            str | None,
            "Summary of work experience (roles, duration, domain).",
        ] = None,
    ) -> str:
        """
        Store candidate information in global memory. Call this after the candidate has shared
        their name and introduction (e.g. in the ice-breaking section). Only provide fields
        you have learned; omit or leave empty if not mentioned. Later sections can read this.
        """
        args = {
            "candidate_name": candidate_name,
            "education": education,
            "specialization": specialization,
            "work_experience": work_experience,
        }
        env, tool_call_id = get_langfuse_tool_context(ctx, "store_candidate_info", args)
        t_tool = time.perf_counter()
        store = global_memory.get(KEY_CANDIDATE_INTRO_INFO)
        if not isinstance(store, dict):
            result = "Could not store candidate info: memory not available."
            log_tool_called("store_candidate_info", args, result)
            finalize_tool_langfuse_usage(global_memory, t_tool, env=env, tool_call_id=tool_call_id)
            return result
        prev = dict(store)
        if candidate_name and str(candidate_name).strip():
            store[CANDIDATE_NAME] = str(candidate_name).strip()
            log_global_memory_updated(
                "candidate_intro",
                CANDIDATE_NAME,
                previous_value=prev.get(CANDIDATE_NAME),
                new_value=store[CANDIDATE_NAME],
            )
        if education is not None and str(education).strip():
            store[CANDIDATE_EDUCATION] = str(education).strip()
            log_global_memory_updated(
                "candidate_intro",
                CANDIDATE_EDUCATION,
                previous_value=prev.get(CANDIDATE_EDUCATION),
                new_value=store[CANDIDATE_EDUCATION],
            )
        if specialization is not None and str(specialization).strip():
            store[CANDIDATE_SPECIALIZATION] = str(specialization).strip()
            log_global_memory_updated(
                "candidate_intro",
                CANDIDATE_SPECIALIZATION,
                previous_value=prev.get(CANDIDATE_SPECIALIZATION),
                new_value=store[CANDIDATE_SPECIALIZATION],
            )
        if work_experience is not None and str(work_experience).strip():
            store[CANDIDATE_WORK_EXPERIENCE] = str(work_experience).strip()
            log_global_memory_updated(
                "candidate_intro",
                CANDIDATE_WORK_EXPERIENCE,
                previous_value=prev.get(CANDIDATE_WORK_EXPERIENCE),
                new_value=store[CANDIDATE_WORK_EXPERIENCE],
            )
        stored = [
            k
            for k in (CANDIDATE_NAME, CANDIDATE_EDUCATION, CANDIDATE_SPECIALIZATION, CANDIDATE_WORK_EXPERIENCE)
            if store.get(k)
        ]
        result = f"Stored in global memory: {', '.join(stored) or 'no new fields (all empty)'}."
        log_tool_called("store_candidate_info", args, result)
        finalize_tool_langfuse_usage(global_memory, t_tool, env=env, tool_call_id=tool_call_id)
        return result

    return store_candidate_info
