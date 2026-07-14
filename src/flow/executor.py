"""
Flow execution: traverse nodes in order per edges; start_node -> ... -> end_node.
Provides which node we're on, whether it's connector vs module, and which question ids to run.
"""

from __future__ import annotations

from typing import Any

from src.config.types import (
    CompanyConfig,
    FlowConfig,
    ConnectorNode,
    ModuleNode,
    EdgeConfig,
)
from src.flow.decision import resolve_decision_point


def get_edges_by_from(flow: FlowConfig) -> dict[str, EdgeConfig]:
    """Map from_node -> edge (we assume one edge per from_node for simplicity; else take first)."""
    by_from: dict[str, EdgeConfig] = {}
    for e in flow.edges:
        by_from[e.from_node] = e
    return by_from


def get_ordered_node_ids(flow: FlowConfig) -> list[str]:
    """Return node ids in traversal order: start -> ... -> end following edges."""
    order: list[str] = []
    by_from = get_edges_by_from(flow)
    current = flow.start_node
    seen = set()
    while current and current not in seen:
        seen.add(current)
        order.append(current)
        if current == flow.end_node:
            break
        edge = by_from.get(current)
        if not edge:
            break
        current = edge.to_node
    return order


class FlowExecutor:
    """
    Executes the flow: knows current node index, current node, and for modules
    which question ids to run (from edges' decision_points). Caller passes
    screening_results when leaving a screening module so the next edge can be resolved.
    """

    def __init__(self, config: CompanyConfig):
        self.config = config
        self.flow = config.flow
        self._order = get_ordered_node_ids(self.flow)
        self._by_from = get_edges_by_from(self.flow)
        self._current_index = 0
        self._screening_results: dict[str, int] = {}

    def current_node_id(self) -> str | None:
        if 0 <= self._current_index < len(self._order):
            return self._order[self._current_index]
        return None

    def current_node(self) -> ConnectorNode | ModuleNode | None:
        nid = self.current_node_id()
        if nid is None:
            return None
        return self.flow.nodes.get(nid)

    def is_connector(self) -> bool:
        n = self.current_node()
        return isinstance(n, ConnectorNode)

    def is_module(self) -> bool:
        n = self.current_node()
        return isinstance(n, ModuleNode)

    def current_question_ids(self) -> list[str]:
        """
        For the current module, return the list of question ids to run in order.
        For connector nodes, returns [].
        Decision point is resolved using the edge FROM the previous node TO current.
        """
        nid = self.current_node_id()
        if nid is None:
            return []
        node = self.flow.nodes.get(nid)
        if not isinstance(node, ModuleNode):
            return []
        # Find edge that points TO this node
        from_node = None
        for e in self.flow.edges:
            if e.to_node == nid:
                from_node = e.from_node
                edge = e
                break
        else:
            # No incoming edge: use all questions in module (e.g. start module)
            qs = (node.config or {}).get("questions") or {}
            return list(qs.keys())
        return resolve_decision_point(edge, self._screening_results)

    def set_screening_results(self, results: dict[str, int]) -> None:
        """Update screening/knock-out results (question_id -> 0/1) for decision point resolution."""
        self._screening_results.update(results)

    def advance(self) -> bool:
        """Move to next node. Returns True if there is a next node."""
        self._current_index += 1
        return self.current_node_id() is not None

    def at_end(self) -> bool:
        return self.current_node_id() == self.flow.end_node


def get_next_questions_for_edge(
    flow: FlowConfig,
    from_node_id: str,
    to_node_id: str,
    screening_results: dict[str, int] | None,
) -> list[str]:
    """Helper: get question ids for the next module given an edge and screening results."""
    for e in flow.edges:
        if e.from_node == from_node_id and e.to_node == to_node_id:
            return resolve_decision_point(e, screening_results or {})
    return []
