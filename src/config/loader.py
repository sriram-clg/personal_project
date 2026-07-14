"""Load company_config.json and parse into typed FlowConfig and node types."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .types import (
    CompanyConfig,
    FlowConfig,
    NodeConfig,
    ConnectorNode,
    ModuleNode,
    EdgeConfig,
)


def _parse_node(node_id: str, raw: dict[str, Any]) -> NodeConfig:
    module_name = raw.get("module_name", "")
    node_type = raw.get("type", "connector")
    module_type = raw.get("module_type", "")

    if node_type == "connector":
        return ConnectorNode(
            node_id=node_id,
            module_name=module_name,
            type=node_type,
            module_type=module_type,
            delivery=raw.get("delivery", {}),
        )
    if node_type == "module":
        return ModuleNode(
            node_id=node_id,
            module_name=module_name,
            type=node_type,
            module_type=module_type,
            config=raw.get("config", {}),
        )
    raise ValueError(f"Unknown node type: {node_type!r} for node {node_id!r}")


def load_company_config(path: str | Path) -> "CompanyConfig":
    """Load and parse company_config.json; return CompanyConfig with FlowConfig and raw dict."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")

    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    nodes_raw = data.get("nodes", {})
    nodes: dict[str, NodeConfig] = {}
    for nid, nraw in nodes_raw.items():
        nodes[nid] = _parse_node(nid, nraw)

    edges = [EdgeConfig.from_dict(e) for e in data.get("edges", [])]

    flow = FlowConfig(
        flow_id=data.get("flow_id", ""),
        version=data.get("version", ""),
        company_context=data.get("company_context", {}),
        agent_capabilities=data.get("agent_capabilities", {}),
        nodes=nodes,
        edges=edges,
        start_node=data.get("start_node", ""),
        end_node=data.get("end_node", ""),
    )

    return CompanyConfig(flow=flow, raw=data)
