"""
Extract LiteLLM / Line usage from an inner LlmAgent for Langfuse traces.

Kept separate from ``guarded_llm_agent`` so ``agents.connector_agent`` can import it
without creating an import cycle (connector → wrappers → guarded → agents.input_guard →
agents package → connector).
"""

from __future__ import annotations

from typing import Any

from src.llm_usage_capture import get_accumulated_agent_llm_usage
from src.logging.langfuse_tracing import is_agent_chat_invoked_this_turn


def _agent_usage_from_inner(inner_agent: Any, env: Any) -> dict[str, Any] | None:
    """Build llm_usage dict for Langfuse ``agent_turn`` spans.

    Source of truth: usage merged on ``env`` from LiteLLM stream chunks captured by
    ``accumulate_agent_llm_usage_from_chunk`` during ``_UsageCaptureStreamWrapper``
    (same turn only). No ``_last_response``, inferred ``completion_cost``, or
    duration-only payloads. ``inner_agent`` is unused; kept for call-site compatibility.
    """
    del inner_agent
    if env is None or not is_agent_chat_invoked_this_turn(env):
        return None
    accumulated = get_accumulated_agent_llm_usage(env)
    if not accumulated:
        return None
    out = dict(accumulated)
    has_usage = (
        out.get("input_tokens") is not None
        or out.get("output_tokens") is not None
        or out.get("cost") is not None
    )
    return out if has_usage else None
