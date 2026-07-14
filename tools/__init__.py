"""Interview loopback tools, shared helpers (``_common``), and registry in ``tools_wrapper_config``.

Lazy exports so ``import tools.tools_wrapper_config`` does not eagerly import every tool module.
"""

from __future__ import annotations

import importlib
from typing import Any

__all__ = [
    "MODULE_MEMORY_KEY_INPUT_GUARD_RESPONSE",
    "MODULE_MEMORY_KEY_LAST_TOOL_LLM_USAGE",
    "MODULE_MEMORY_KEY_TOOL_PROMPT_TYPE",
    "MODULE_MEMORY_KEY_TOOL_PROMPT_VARS",
    "MIN_SPEAKING_DURATION_SECONDS_LANGUAGE",
    "MIN_SPEAKING_WORD_COUNT_LANGUAGE",
    "TOOL_TYPE_GENERATIVE_FOLLOWUP",
    "TOOL_TYPE_RETRY",
    "TOOL_TYPE_SELECTIVE_FOLLOWUP",
    "compile_connector_retry_prompt_to_markdown",
    "compile_connector_retry_system_prompt_markdown",
    "compile_followup_prompt_to_markdown",
    "compile_followup_system_prompt_markdown",
    "compile_retry_prompt_to_markdown",
    "compile_retry_system_prompt_markdown",
    "compiled_to_messages",
    "make_ask_followup_tool",
    "make_ask_retry_tool",
    "make_check_user_speaking_duration_tool",
    "make_q_and_a_accept_question_tool",
    "make_store_candidate_info_tool",
    "make_store_flow_routing_tool",
]

_COMMON_ATTRS = frozenset(
    {
        "MODULE_MEMORY_KEY_INPUT_GUARD_RESPONSE",
        "MODULE_MEMORY_KEY_LAST_TOOL_LLM_USAGE",
        "MODULE_MEMORY_KEY_TOOL_PROMPT_TYPE",
        "MODULE_MEMORY_KEY_TOOL_PROMPT_VARS",
        "TOOL_TYPE_GENERATIVE_FOLLOWUP",
        "TOOL_TYPE_RETRY",
        "TOOL_TYPE_SELECTIVE_FOLLOWUP",
        "compile_connector_retry_prompt_to_markdown",
        "compile_connector_retry_system_prompt_markdown",
        "compile_followup_prompt_to_markdown",
        "compile_followup_system_prompt_markdown",
        "compile_retry_prompt_to_markdown",
        "compile_retry_system_prompt_markdown",
        "compiled_to_messages",
    }
)


def __getattr__(name: str) -> Any:
    if name in _COMMON_ATTRS:
        _c = importlib.import_module("tools._common")
        return getattr(_c, name)
    if name == "make_ask_followup_tool":
        return getattr(importlib.import_module("tools.ask_followup"), "make_ask_followup_tool")
    if name == "make_ask_retry_tool":
        return getattr(importlib.import_module("tools.ask_retry"), "make_ask_retry_tool")
    if name == "make_q_and_a_accept_question_tool":
        return getattr(
            importlib.import_module("tools.accept_candidate_question"),
            "make_q_and_a_accept_question_tool",
        )
    if name == "MIN_SPEAKING_DURATION_SECONDS_LANGUAGE":
        return getattr(
            importlib.import_module("tools.check_user_speaking_duration"),
            "MIN_SPEAKING_DURATION_SECONDS_LANGUAGE",
        )
    if name == "MIN_SPEAKING_WORD_COUNT_LANGUAGE":
        return getattr(
            importlib.import_module("tools.check_user_speaking_duration"),
            "MIN_SPEAKING_WORD_COUNT_LANGUAGE",
        )
    if name == "make_check_user_speaking_duration_tool":
        return getattr(
            importlib.import_module("tools.check_user_speaking_duration"),
            "make_check_user_speaking_duration_tool",
        )
    if name == "make_store_candidate_info_tool":
        return getattr(
            importlib.import_module("tools.store_candidate_info"),
            "make_store_candidate_info_tool",
        )
    if name == "make_store_flow_routing_tool":
        return getattr(
            importlib.import_module("tools.store_flow_routing"),
            "make_store_flow_routing_tool",
        )
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
