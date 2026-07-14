"""Loopback tool: check_user_speaking_duration for language modules."""

from __future__ import annotations

import re
import time
from typing import Any

from line.llm_agent import loopback_tool

from src.logging.flow_logger import log_tool_called
from src.memory import KEY_LAST_USER_SPEAK_DURATION_SEC, KEY_LAST_USER_UTTERANCE

from tools._common import (
    MODULE_MEMORY_KEY_INPUT_GUARD_RESPONSE,
    finalize_tool_langfuse_usage,
    get_langfuse_tool_context,
)

MIN_SPEAKING_DURATION_SECONDS_LANGUAGE = 25
MIN_SPEAKING_WORD_COUNT_LANGUAGE = 50

_NON_NORMAL_CLASSIFICATIONS = frozenset({"off_topic", "injection", "silence_timeout"})


def _parse_guard_classification(module_memory: dict[str, Any]) -> str:
    raw = module_memory.get(MODULE_MEMORY_KEY_INPUT_GUARD_RESPONSE) or ""
    if not isinstance(raw, str):
        raw = str(raw)
    match = re.search(r"Classification:\s*(\w+)", raw, re.IGNORECASE)
    if not match:
        return "normal"
    return match.group(1).strip().lower()


def _count_words(text: str) -> int:
    return len([w for w in (text or "").split() if w.strip()])


def _retry_instruction(classification: str) -> str:
    return (
        f"Input guard classified this response as {classification}. "
        "Do NOT call ask_followup. Call ask_retry with the user's response and "
        f"classification='{classification}' to re-ask the current question."
    )


def _evaluate_normal_response(
    *,
    duration_sec: float | None,
    word_count: int,
    min_seconds: float,
    min_words: int,
) -> str:
    duration_ok = duration_sec is not None and duration_sec >= min_seconds
    words_ok = word_count >= min_words

    if duration_ok and words_ok:
        duration_display = f"{duration_sec:.1f}" if duration_sec is not None else "unknown"
        return (
            f"The user spoke for {duration_display} seconds (at least {int(min_seconds)} seconds required) "
            f"and {word_count} words (at least {min_words} required). "
            "Do not ask for more speaking time. Respond to their answer and proceed by calling "
            "next_question or next_section as appropriate."
        )

    failures: list[str] = []
    if not duration_ok:
        if duration_sec is None:
            failures.append("no speaking duration was recorded for this turn")
        else:
            failures.append(
                f"spoke {duration_sec:.1f}s (< {int(min_seconds)}s required)"
            )
    if not words_ok:
        failures.append(f"{word_count} words (< {min_words} required)")

    detail = "; ".join(failures)
    return (
        f"The response did not meet language assessment minimums ({detail}). "
        "Call the ask_followup tool to ask an appropriate follow-up question that encourages "
        "the candidate to speak more."
    )


def make_check_user_speaking_duration_tool(
    module_memory: dict[str, Any],
    global_memory: dict[str, Any] | None = None,
    min_seconds: float = MIN_SPEAKING_DURATION_SECONDS_LANGUAGE,
    min_words: int = MIN_SPEAKING_WORD_COUNT_LANGUAGE,
) -> Any:
    @loopback_tool
    async def check_user_speaking_duration(ctx) -> str:
        """
        Call this tool only when input_guard classification is normal, before responding or calling other tools.

        If classification is off_topic, injection, or silence_timeout, do not call this tool — call ask_retry first.

        When classification is normal, this tool checks minimum speaking duration (25 seconds) and minimum
        word count (50 words). If either check fails, call ask_followup; if both pass, proceed to
        next_question or next_section.
        """
        args: dict[str, Any] = {}
        env, tool_call_id = get_langfuse_tool_context(ctx, "check_user_speaking_duration", args)
        t_tool = time.perf_counter()

        classification = _parse_guard_classification(module_memory)
        if classification in _NON_NORMAL_CLASSIFICATIONS:
            result = _retry_instruction(classification)
            log_tool_called("check_user_speaking_duration", args, result)
            finalize_tool_langfuse_usage(module_memory, t_tool, env=env, tool_call_id=tool_call_id)
            return result

        utterance = ""
        if global_memory and isinstance(global_memory, dict):
            utterance = (global_memory.get(KEY_LAST_USER_UTTERANCE) or "").strip()
        word_count = _count_words(utterance)

        duration_sec: float | None = None
        raw_duration = module_memory.get(KEY_LAST_USER_SPEAK_DURATION_SEC)
        if raw_duration is not None:
            try:
                duration_sec = float(raw_duration)
            except (TypeError, ValueError):
                duration_sec = None

        result = _evaluate_normal_response(
            duration_sec=duration_sec,
            word_count=word_count,
            min_seconds=min_seconds,
            min_words=min_words,
        )
        log_tool_called("check_user_speaking_duration", args, result)
        finalize_tool_langfuse_usage(module_memory, t_tool, env=env, tool_call_id=tool_call_id)
        return result

    return check_user_speaking_duration
