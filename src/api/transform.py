"""
Transform a FlowForge config dict into the format expected by Cartetia's
load_company_config() / _parse_node() / EdgeConfig.from_dict().

FlowForge and Cartetia use different field names and structures for the same
data. This transform is applied at the API boundary (in router.py) so that
the rest of the Cartetia codebase never needs to know about FlowForge's format.

Called only when a config arrives via POST /api/config/load.
The existing company_configs/company_config2.json file is never passed through this transform.
"""

from __future__ import annotations
from typing import Any


# Module types that map to Cartetia's "connector" node type.
# Everything else is a "module" node type.
_CONNECTOR_MODULE_TYPES = {
    "company_introduction",
    "section_introduction",
    "section_conclusion",
    "interview_conclusion",
}


def flowforge_to_cartetia(raw: dict[str, Any]) -> dict[str, Any]:
    """
    Convert a FlowForge config dict to the Cartetia config format.
    Returns a new dict — does not mutate the input.
    Raises ValueError with a descriptive message if a required field is missing
    or a value cannot be mapped.
    """
    out: dict[str, Any] = {}

    # ── Scalar fields ──────────────────────────────────────────────────────
    out["flow_id"] = raw.get("flow_id", "")
    out["version"] = raw.get("version", "")

    # ── start_node: FlowForge sends an object, Cartetia wants a string ────
    # FlowForge: start_node: { "node_id": "x", "connects_to": "y" }
    # Cartetia:  start_node: "x"
    start = raw.get("start_node")
    if isinstance(start, dict):
        out["start_node"] = start.get("node_id", "")
    elif isinstance(start, str):
        out["start_node"] = start  # already a string (e.g. native Cartetia config)
    else:
        raise ValueError(
            f"start_node must be a string or object with node_id, got: {type(start).__name__}"
        )

    # ── end_node: FlowForge sends an array, Cartetia wants a string ───────
    # FlowForge: end_node: [ { "node_id": "x", "exit_type": "completed" } ]
    # Cartetia:  end_node: "x"
    end = raw.get("end_node")
    if isinstance(end, list):
        if not end:
            raise ValueError("end_node array is empty")
        out["end_node"] = end[0].get("node_id", "")
    elif isinstance(end, str):
        out["end_node"] = end  # already a string
    else:
        raise ValueError(
            f"end_node must be a string or array, got: {type(end).__name__}"
        )

    # ── company_context: FlowForge does not produce this field ────────────
    # Use whatever is in the FlowForge config if present (e.g. user added it),
    # otherwise default to an empty dict. Cartetia reads it safely with .get()
    # so an empty dict causes no crash — it just means the agent prompt will
    # not include company/role context. FlowForge should ideally include this.
    out["company_context"] = raw.get("company_context") or {}

    # ── agent_capabilities: FlowForge uses agent_name at top level ─────────
    # FlowForge: agent_name: "SIA"
    # Cartetia:  agent_capabilities: { "persona": "You are SIA...", "languages": [...] }
    existing_caps = raw.get("agent_capabilities")
    if existing_caps and isinstance(existing_caps, dict):
        # Config already has agent_capabilities (e.g. came from Cartetia originally)
        out["agent_capabilities"] = existing_caps
    else:
        agent_name = raw.get("agent_name") or "the AI interviewer"
        out["agent_capabilities"] = {
            "languages": ["en-US"],
            "persona": (
                f"You are {agent_name}, a professional AI interviewer. "
                "Guide candidates through the interview with warmth and clarity."
            ),
        }

    # ── nodes ──────────────────────────────────────────────────────────────
    nodes_raw = raw.get("nodes") or {}
    out["nodes"] = {}
    for node_id, node in nodes_raw.items():
        out["nodes"][node_id] = _transform_node(node_id, node)

    # ── edges ──────────────────────────────────────────────────────────────
    # FlowForge: { "from_node": "x", "to_node": "y", "edge_id": "...", "label": "...", "decision_points": [...] }
    # Cartetia:  { "from": "x", "to": "y", "decision_points": [...] }
    edges_raw = raw.get("edges") or []
    out["edges"] = [_transform_edge(e) for e in edges_raw]

    return out


def _transform_node(node_id: str, node: dict[str, Any]) -> dict[str, Any]:
    """
    Transform one FlowForge node into a Cartetia node dict.

    FlowForge node shape:
      {
        node_id: str,
        node_name: str,          ← display name (e.g. "Knockout Screening")
        module_name: str,        ← module TYPE (e.g. "knock_out", "section_introduction")
        questions: { ... },      ← at top level, not inside config{}
        script: str | None,      ← connector spoken text
      }

    Cartetia node shape (connector):
      {
        module_name: str,        ← display name for agent prompt
        type: "connector",
        module_type: str,        ← the type string
        delivery: { content: str, delivery_mode: str }
      }

    Cartetia node shape (module):
      {
        module_name: str,        ← display name for agent prompt
        type: "module",
        module_type: str,        ← the type string
        config: { content_standard: str, questions: { ... }, faq: null }
      }
    """
    # module_name in FlowForge is the TYPE (e.g. "knock_out")
    # node_name in FlowForge is the DISPLAY NAME (e.g. "Knockout Screening")
    module_type = node.get("module_name") or ""   # FlowForge's module_name is actually the type
    display_name = node.get("node_name") or module_type  # FlowForge's node_name is the display name

    is_connector = module_type in _CONNECTOR_MODULE_TYPES

    if is_connector:
        # Connector nodes: deliver a fixed spoken message then hand off
        # FlowForge stores this in node.script
        # Cartetia expects it in delivery.content
        script = node.get("script") or ""
        delivery_mode = node.get("delivery_mode") or "stylistic"
        return {
            "module_name": display_name,
            "type": "connector",
            "module_type": module_type,
            "delivery": {
                "content": script,
                "delivery_mode": delivery_mode,
            },
        }
    else:
        # Module nodes: ask a sequence of questions
        # FlowForge stores questions at top level: node.questions = { qid: {...} }
        # Cartetia expects them wrapped: node.config.questions = { qid: {...} }
        questions_raw = node.get("questions") or {}
        return {
            "module_name": display_name,
            "type": "module",
            "module_type": module_type,
            "config": {
                "content_standard": node.get("content_standard") or "custom",
                "questions": questions_raw,
                "faq": node.get("faq") or None,
            },
        }


def _transform_edge(edge: dict[str, Any]) -> dict[str, Any]:
    """
    Transform one FlowForge edge into a Cartetia edge dict.

    FlowForge: { "edge_id": "...", "from_node": "x", "to_node": "y", "label": "...", "decision_points": [...] }
    Cartetia:  { "from": "x", "to": "y", "decision_points": [...] }

    decision_points format is identical between FlowForge and Cartetia — no change needed.
    """
    from_node = edge.get("from_node") or edge.get("from")
    to_node = edge.get("to_node") or edge.get("to")

    if not from_node:
        raise ValueError(f"Edge is missing 'from_node' (or 'from'): {edge}")
    if not to_node:
        raise ValueError(f"Edge is missing 'to_node' (or 'to'): {edge}")

    return {
        "from": from_node,
        "to": to_node,
        "decision_points": edge.get("decision_points") or [],
    }
