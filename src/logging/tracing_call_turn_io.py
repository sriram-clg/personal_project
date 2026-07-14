"""Shared ``call_turn`` input/output payloads for Langfuse and Braintrust."""

from __future__ import annotations

from typing import Any

from src.logging.tracing_node_type import enrich_global_memory_for_trace, enrich_io_dict


def call_turn_input_payload(
    user_message: str,
    agent_name: str,
    *,
    env: Any | None = None,
    global_memory: dict[str, Any] | None = None,
    include_user_message: bool = True,
) -> dict[str, Any]:
    um = (user_message or "").strip()
    an = (agent_name or "").strip()
    payload: dict[str, Any] = {
        "agent_name": an,
        "input": um,
    }
    if include_user_message:
        payload["user_message"] = um
    return enrich_io_dict(payload, env=env, global_memory=global_memory, agent_name=an)


def call_turn_output_payload(
    response: str,
    agent_name: str,
    *,
    env: Any | None = None,
    global_memory: dict[str, Any] | None = None,
    module_memory: dict[str, Any] | None = None,
    classification: str | None = None,
    classification_reason: str | None = None,
    interrupted: bool = False,
    duration_ms: float | None = None,
    **extra: Any,
) -> dict[str, Any]:
    r = (response or "").strip()
    an = (agent_name or "").strip()
    gm = enrich_global_memory_for_trace(global_memory, an, env=env)
    out: dict[str, Any] = {
        "agent_response": r,
        "response": r,
        "agent_name": an,
        "global_memory": gm,
        "module_memory": dict(module_memory) if module_memory else {},
    }
    if classification is not None:
        out["classification"] = classification
    if classification_reason is not None:
        out["classification_reason"] = classification_reason
    if interrupted:
        out["interrupted"] = True
    if duration_ms is not None:
        out["duration_ms"] = duration_ms
    out.update(extra)
    return enrich_io_dict(out, env=env, global_memory=gm, agent_name=an)
