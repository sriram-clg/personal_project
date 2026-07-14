"""Shared call_turn output shaping for Langfuse and Braintrust reconciliation."""

from __future__ import annotations

from src.logging.tracing_eval_context import (
    KEY_EVAL_CONTEXT,
    KEY_SCORER_DATA,
)


def strip_internal_trace_output_keys(output: dict[str, Any]) -> dict[str, Any]:
    """Remove in-process keys (e.g. ``_tts_finalized``) before sending output to observability backends."""
    return {k: v for k, v in output.items() if not str(k).startswith("_")}


def snapshot_call_turn_fields_from_output(
    output: dict[str, Any],
    *,
    normalize_agent_name: Any,
) -> dict[str, Any]:
    """Persist turn metadata so reconciliation can restore the full ``call_turn`` output shape."""
    fields: dict[str, Any] = {
        "agent_name": normalize_agent_name(output.get("agent_name")),
        "node_type": (output.get("node_type") or "").strip() if output.get("node_type") is not None else "",
        "global_memory": (
            dict(output["global_memory"])
            if isinstance(output.get("global_memory"), dict)
            else {}
        ),
        "module_memory": (
            dict(output["module_memory"])
            if isinstance(output.get("module_memory"), dict)
            else {}
        ),
    }
    if output.get("classification") is not None:
        fields["classification"] = output["classification"]
    if output.get("classification_reason") is not None:
        fields["classification_reason"] = output["classification_reason"]
    if output.get("duration_ms") is not None:
        fields["duration_ms"] = output["duration_ms"]
    if "conversation_history" in output:
        fields["conversation_history"] = output.get("conversation_history") or ""
    for key in (KEY_EVAL_CONTEXT, KEY_SCORER_DATA):
        if key in output:
            fields[key] = output[key]
    return fields


def merge_call_turn_output(
    stored: dict[str, Any] | None,
    fields: dict[str, Any] | None,
    *,
    response: str,
    streamed: str,
    truncated: bool,
    normalize_agent_name: Any,
) -> dict[str, Any]:
    base = strip_internal_trace_output_keys(dict(stored or {}))
    ctx = dict(fields or {})
    base_agent = normalize_agent_name(base.get("agent_name"))
    ctx_agent = normalize_agent_name(ctx.get("agent_name"))
    out: dict[str, Any] = {
        "response": response,
        "agent_name": normalize_agent_name(base_agent or ctx_agent),
        "node_type": (
            (ctx.get("node_type") or base.get("node_type") or "").strip()
            if (ctx.get("node_type") or base.get("node_type"))
            else ""
        ),
        "global_memory": (
            dict(ctx["global_memory"])
            if isinstance(ctx.get("global_memory"), dict)
            else dict(base["global_memory"])
            if isinstance(base.get("global_memory"), dict)
            else {}
        ),
        "module_memory": (
            dict(ctx["module_memory"])
            if isinstance(ctx.get("module_memory"), dict)
            else dict(base["module_memory"])
            if isinstance(base.get("module_memory"), dict)
            else {}
        ),
    }
    for key in ("classification", "classification_reason", "duration_ms", "conversation_history"):
        val = ctx[key] if key in ctx else base.get(key)
        if val is not None:
            out[key] = val
    for key in (KEY_EVAL_CONTEXT, KEY_SCORER_DATA):
        val = ctx[key] if key in ctx else base.get(key)
        if val is not None:
            out[key] = val
    if truncated or base.get("interrupted"):
        out["interrupted"] = True
    if truncated and streamed and response != streamed:
        out["llm_streamed_response"] = streamed
    return out
