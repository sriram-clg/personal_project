"""
Structured logging for interview flow steps: user turns, agent turns,
tool calls, and global memory initialization/updates.
Uses a dedicated logger "flow" so logs can be filtered or forwarded.

Set FLOW_LOGGER_ENABLED=False to disable (reduces in-call latency by avoiding
sync file I/O on every event).
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any

# Disabled by default to avoid sync file I/O on the hot path (flow.log).
FLOW_LOGGER_ENABLED = os.getenv("FLOW_LOGGER_ENABLED", "false").lower() in ("true", "1", "yes")

_FLOW_LOGGER = logging.getLogger("flow")
if not FLOW_LOGGER_ENABLED:
    _FLOW_LOGGER.setLevel(logging.CRITICAL)


def _safe_payload(obj: Any) -> Any:
    """Convert to JSON-serializable form; avoid logging huge or non-serializable data."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, dict):
        return {k: _safe_payload(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_safe_payload(x) for x in obj]
    return str(obj)


def log_user_turn(user_text: str, *, classification: str | None = None, source: str = "agent") -> None:
    """Log when the user/candidate speaks and what they said."""
    payload = {"step": "user_turn", "user_text": (user_text or "").strip(), "source": source}
    if classification is not None:
        payload["classification"] = classification
    _FLOW_LOGGER.info("flow_step: %s", json.dumps(payload, default=str))


def log_agent_turn(agent_text: str, *, source: str = "agent") -> None:
    """Log when the agent speaks and what it said."""
    payload = {"step": "agent_turn", "agent_text": (agent_text or "").strip(), "source": source}
    _FLOW_LOGGER.info("flow_step: %s", json.dumps(payload, default=str))



def log_agent_transition(
    from_agent: str,
    to_agent: str,
    *,
    trigger: str = "unknown",
) -> None:
    """Log when control transfers from one agent to another."""
    payload = {
        "step": "agent_transition",
        "from": from_agent,
        "to": to_agent,
        "trigger": trigger,
    }
    _FLOW_LOGGER.info("flow_step: %s", json.dumps(payload, default=str))

def log_tool_called(tool_name: str, args: dict[str, Any], result: str) -> None:
    """Log when a tool is invoked: name, arguments, and result."""
    payload = {
        "step": "tool_called",
        "tool_name": tool_name,
        "args": _safe_payload(args),
        "result": (result or "").strip()[:500],
    }
    _FLOW_LOGGER.info("flow_step: %s", json.dumps(payload, default=str))


def log_global_memory_initialized(
    candidate_intro_keys: list[str] | None = None,
) -> None:
    """Log when global memory is created (company_context, agent_capabilities, candidate_intro_info)."""
    payload = {
        "step": "global_memory_initialized",
        "candidate_intro_keys": candidate_intro_keys or [],
    }
    _FLOW_LOGGER.info("flow_step: %s", json.dumps(payload, default=str))


def log_module_memory_initialized(
    followup_count_max: int,
    retry_count_max: int,
    *,
    has_question_params: bool = False,
) -> None:
    """Log when module memory is created for a question agent (followup/retry counts and maxes)."""
    payload = {
        "step": "module_memory_initialized",
        "followup_count_max": followup_count_max,
        "retry_count_max": retry_count_max,
        "has_question_params": has_question_params,
    }
    _FLOW_LOGGER.info("flow_step: %s", json.dumps(payload, default=str))


def log_global_memory_updated(
    update_type: str,
    key: str,
    *,
    previous_value: Any = None,
    new_value: Any = None,
    extra: dict[str, Any] | None = None,
) -> None:
    """Log when global memory is updated (candidate_intro_info via store_candidate_info)."""
    payload = {
        "step": "global_memory_updated",
        "update_type": update_type,
        "key": key,
        "previous_value": _safe_payload(previous_value),
        "new_value": _safe_payload(new_value),
    }
    if extra:
        payload["extra"] = _safe_payload(extra)
    _FLOW_LOGGER.info("flow_step: %s", json.dumps(payload, default=str))


def log_module_memory_updated(
    key: str,
    *,
    previous_value: Any = None,
    new_value: Any = None,
) -> None:
    """Log when module memory is updated (followup_count or retry_count)."""
    payload = {
        "step": "module_memory_updated",
        "key": key,
        "previous_value": _safe_payload(previous_value),
        "new_value": _safe_payload(new_value),
    }
    _FLOW_LOGGER.info("flow_step: %s", json.dumps(payload, default=str))


def dump_conv_history_to_log(event: Any) -> None:
    """
    No-op: conv_history.log dump disabled to avoid unnecessary file I/O.
    """
    pass
