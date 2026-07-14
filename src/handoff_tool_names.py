"""
Stable names for section/question handoff tools: ``next_question_<qid>`` / ``next_section_<nid>``.

Suffixes are sanitized for OpenAI-style function names (letters, digits, underscore).
Recognition helpers accept legacy bare ``next_question`` / ``next_section`` too.
"""

from __future__ import annotations

import re

_NON_TOOL_SAFE = re.compile(r"[^a-zA-Z0-9_]+")


def sanitize_id_for_tool_suffix(part: str) -> str:
    s = (part or "").strip()
    if not s:
        return ""
    s = _NON_TOOL_SAFE.sub("_", s)
    return s.strip("_") or ""


def next_question_tool_name(next_question_id: str) -> str:
    suf = sanitize_id_for_tool_suffix(next_question_id)
    return f"next_question_{suf}" if suf else "next_question"


def next_section_tool_name(next_node_id: str) -> str:
    suf = sanitize_id_for_tool_suffix(next_node_id)
    return f"next_section_{suf}" if suf else "next_section"


def is_next_question_handoff_tool(name: str) -> bool:
    n = (name or "").strip()
    return n == "next_question" or n.startswith("next_question_")


def is_next_section_handoff_tool(name: str) -> bool:
    n = (name or "").strip()
    return n == "next_section" or n.startswith("next_section_")


def is_handoff_tool_name(name: str) -> bool:
    return is_next_question_handoff_tool(name) or is_next_section_handoff_tool(name)
