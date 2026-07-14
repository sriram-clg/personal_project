"""Typed structures for company_config.json (nodes, edges, flow)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Union

BranchConditionScalar = Union[int, str]


@dataclass
class FlowConfig:
    """Top-level flow: flow_id, version, company_context, agent_capabilities, nodes, edges."""

    flow_id: str
    version: str
    company_context: dict[str, Any]
    agent_capabilities: dict[str, Any]
    nodes: dict[str, "NodeConfig"]
    edges: list["EdgeConfig"]
    start_node: str
    end_node: str


@dataclass
class NodeConfig:
    """Base node: module_name, type (connector | module), module_type."""

    node_id: str
    module_name: str
    type: str  # "connector" | "module"
    module_type: str


@dataclass
class ConnectorNode(NodeConfig):
    """Connector node: fixed delivery content (spoken once)."""

    delivery: dict[str, Any]  # content, delivery_mode


@dataclass
class ModuleNode(NodeConfig):
    """Module node: config with questions dict; one agent per question, shared system prompt."""

    config: dict[str, Any]  # content_standard, questions, optional faq


# Keys that are always decision-point metadata, not question conditions
DECISION_POINT_RESERVED_KEYS = frozenset({"content", "label", "evaluation"})


@dataclass
class DecisionPoint:
    """
    One branch: optional conditions (question_id -> int or str token), content, label.
    Int values: screening (0/1) or numeric branch codes. Str values: canonical branch tokens
    for multi-way routing (must match flow_routing store).
    """

    content: list[str]  # question ids to trigger in next module, or [] for connector/complete
    label: str  # e.g. DEFAULT, QUALIFIED_PATH, DISQUALIFIED_PATH, COMPLETED_PATH
    conditions: dict[str, BranchConditionScalar] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "DecisionPoint":
        content = d.get("content") or []
        label = d.get("label", "DEFAULT")
        conditions: dict[str, BranchConditionScalar] = {}

        def _add_condition(key: str, value: Any) -> None:
            if isinstance(value, bool):
                return
            if isinstance(value, int):
                conditions[key] = value
            elif isinstance(value, str) and value.strip():
                try:
                    conditions[key] = int(value.strip(), 10)
                except ValueError:
                    conditions[key] = value.strip()

        eval_block = d.get("evaluation")
        if isinstance(eval_block, dict):
            for raw_key, value in eval_block.items():
                key = str(raw_key).strip()
                if not key:
                    continue
                _add_condition(key, value)

        for key, value in d.items():
            if key in DECISION_POINT_RESERVED_KEYS:
                continue
            k = str(key).strip()
            if not k:
                continue
            _add_condition(k, value)

        return cls(content=content, label=label, conditions=conditions)


@dataclass
class BranchRoutingConfig:
    """Metadata for multi-edge branch: routing dict key and ordered branch scalars (parallel to candidates)."""

    routing_key: str
    branch_values: list[BranchConditionScalar]
    target_node_ids: list[str]  # to_node per branch, for debugging / session metadata


@dataclass
class EdgeConfig:
    """Edge: from node -> to node, with decision_points for routing."""

    from_node: str
    to_node: str
    decision_points: list[DecisionPoint] = field(default_factory=list)
    routing_label: str | None = None
    routing_aliases: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "EdgeConfig":
        rl = d.get("routing_label")
        if rl is None or (isinstance(rl, str) and not rl.strip()):
            routing_label: str | None = None
        else:
            routing_label = str(rl).strip()
        raw_aliases = d.get("routing_aliases")
        if raw_aliases is None:
            routing_aliases: list[str] = []
        elif isinstance(raw_aliases, str):
            routing_aliases = [raw_aliases.strip()] if raw_aliases.strip() else []
        else:
            routing_aliases = [str(a).strip() for a in raw_aliases if a and str(a).strip()]
        return cls(
            from_node=d["from"],
            to_node=d["to"],
            decision_points=[DecisionPoint.from_dict(dp) for dp in d.get("decision_points", [])],
            routing_label=routing_label,
            routing_aliases=routing_aliases,
        )


@dataclass
class CompanyConfig:
    """Holds parsed flow and raw JSON for any extra fields."""

    flow: FlowConfig
    raw: dict[str, Any]
