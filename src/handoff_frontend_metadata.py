"""Build ``AgentSendCustom`` metadata for frontend section handoffs."""

from __future__ import annotations

from typing import Any

from wrappers.branch_dispatch_agent import BranchDispatchAgent


def frontend_meta_for_agent(agent: Any) -> dict[str, Any]:
    """Resolve ``mode`` / ``payload`` from the handoff target agent wrapper chain."""
    cur = agent
    seen: set[int] = set()
    while cur is not None:
        cid = id(cur)
        if cid in seen:
            break
        seen.add(cid)
        mode = getattr(cur, "_frontend_mode", None)
        if isinstance(mode, str) and mode.strip():
            payload = getattr(cur, "_frontend_payload", None)
            return {"mode": mode.strip(), "payload": payload if isinstance(payload, dict) else None}
        cur = getattr(cur, "_inner", None)
    return {"mode": "interview", "payload": None}


def build_frontend_handoff_metadata(
    handoff_target: Any | None,
    *,
    next_node_id: str = "",
    next_question_id: str = "",
) -> dict[str, Any]:
    """
    Metadata for ``metadata.type == "agent_handoff"`` (see ``docs/FRONTEND_AGENT_SEND_CUSTOM.md``).

    Resolves branch targets at call time so ``flow_routing`` is applied when the handoff tool runs.
    """
    target = handoff_target
    next_nid = (next_node_id or "").strip()
    next_qid = (next_question_id or "").strip()
    if isinstance(handoff_target, BranchDispatchAgent):
        target = handoff_target.get_resolved_agent()
        next_nid = (handoff_target.get_resolved_target_node_id() or next_nid).strip()
        next_qid = ""
    next_frontend = frontend_meta_for_agent(target)
    meta: dict[str, Any] = {
        "type": "agent_handoff",
        "node_id": next_nid,
        "question_id": next_qid,
        "frontend_mode": next_frontend.get("mode") or "interview",
    }
    payload = next_frontend.get("payload")
    if isinstance(payload, dict) and payload:
        meta["frontend"] = payload
    return meta
