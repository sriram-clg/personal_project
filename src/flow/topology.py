"""
Flow topology: multi-edge (branch) grouping and traversals that do not collapse to one edge per from.
"""

from __future__ import annotations

from collections import deque

from src.config.types import ConnectorNode, FlowConfig, ModuleNode, EdgeConfig


def edges_by_from_list(flow: FlowConfig) -> dict[str, list[EdgeConfig]]:
    """All outgoing edges per from_node (preserves JSON order within each list)."""
    out: dict[str, list[EdgeConfig]] = {}
    for e in flow.edges:
        out.setdefault(e.from_node, []).append(e)
    return out


def bfs_visited_node_ids(flow: FlowConfig) -> list[str]:
    """Reachable node ids from start_node (BFS), for structure text and first-module discovery."""
    by_from = edges_by_from_list(flow)
    seen: list[str] = []
    hit: set[str] = set()
    q: deque[str] = deque([flow.start_node])
    while q:
        nid = q.popleft()
        if nid in hit:
            continue
        hit.add(nid)
        seen.append(nid)
        for e in by_from.get(nid, []):
            if e.to_node not in hit:
                q.append(e.to_node)
    return seen


def first_module_node_id_in_flow(flow: FlowConfig) -> str | None:
    for nid in bfs_visited_node_ids(flow):
        n = flow.nodes.get(nid)
        if isinstance(n, ModuleNode):
            return nid
    return None


def first_connector_node_id_in_flow(flow: FlowConfig) -> str | None:
    for nid in bfs_visited_node_ids(flow):
        n = flow.nodes.get(nid)
        if isinstance(n, ConnectorNode):
            return nid
    return None


def connector_ids_on_path_to_first_module(flow: FlowConfig) -> tuple[str, ...]:
    """Ordered connector node ids from ``start_node`` along a single-edge path until a module.

    At each step, if the current node has exactly one outgoing edge, follow it. Stops at the
    first ``ModuleNode``, at a missing node, or when there are zero or multiple outgoing edges.
    Used so Langfuse connector-intro ``call_turn`` traces fire for every pre-module connector (e.g. company
    intro then section intro) in graph order, not only the flow root.
    """
    by_from = edges_by_from_list(flow)
    out_ids: list[str] = []
    cur: str | None = flow.start_node
    visited: set[str] = set()
    while cur and cur not in visited:
        visited.add(cur)
        node = flow.nodes.get(cur)
        if node is None:
            break
        if isinstance(node, ModuleNode):
            break
        if isinstance(node, ConnectorNode):
            out_ids.append(cur)
        outs = by_from.get(cur, [])
        if len(outs) != 1:
            break
        cur = outs[0].to_node
    return tuple(out_ids)


def edges_into_node(flow: FlowConfig, to_nid: str) -> list[EdgeConfig]:
    """All edges whose ``to_node`` is ``to_nid`` (order as in ``flow.edges``)."""
    return [e for e in flow.edges if e.to_node == to_nid]


def collect_consecutive_connector_chain_ids_above(flow: FlowConfig, module_nid: str) -> tuple[str, ...]:
    """
    Walk upward from ``module_nid`` while each step has exactly one incoming edge
    and the parent is a ``ConnectorNode``.

    Returns connector ids in **speak order** (outer / closer to flow root first, then toward the module).
    """
    chain_nearest_to_root_last: list[str] = []
    cur = (module_nid or "").strip()
    if not cur:
        return ()
    while True:
        ins = edges_into_node(flow, cur)
        if len(ins) != 1:
            break
        parent = ins[0].from_node
        pn = flow.nodes.get(parent)
        if not isinstance(pn, ConnectorNode):
            break
        chain_nearest_to_root_last.append(parent)
        cur = parent
    chain_nearest_to_root_last.reverse()
    return tuple(chain_nearest_to_root_last)


def merge_connector_delivery_contents(parts: list[str]) -> str:
    """Join non-empty connector delivery fragments for TTS (single merged block)."""
    bits = [p.strip() for p in parts if isinstance(p, str) and p.strip()]
    return "\n\n".join(bits)


def first_module_node_after(flow: FlowConfig, start_nid: str) -> ModuleNode | None:
    """First ``ModuleNode`` reached from ``start_nid``, skipping only connector hops on a single edge path."""
    nid = skip_connectors_forward(flow, start_nid)
    n = flow.nodes.get(nid)
    return n if isinstance(n, ModuleNode) else None


def connector_precedes_role_play_module(flow: FlowConfig, connector_nid: str) -> bool:
    """True when this connector has one outgoing edge and the first module after it is ``role_play``."""
    outs = edges_by_from_list(flow).get((connector_nid or "").strip(), [])
    if len(outs) != 1:
        return False
    mod = first_module_node_after(flow, outs[0].to_node)
    return mod is not None and mod.module_type == "role_play"


def skip_connectors_forward(flow: FlowConfig, start_nid: str) -> str:
    """
    From ``start_nid``, follow the unique outgoing edge through zero or more ``ConnectorNode``s.
    Stops at the first non-connector, at a connector with zero or multiple outgoing edges, or on cycle.

    Used for ``next_section_*`` tool suffixes and persisted ``node_id`` so handoffs skip
    connector-only hops that no longer have dedicated agents.
    """
    by_from = edges_by_from_list(flow)
    cur = (start_nid or "").strip()
    if not cur:
        return cur
    seen: set[str] = set()
    while cur not in seen:
        seen.add(cur)
        n = flow.nodes.get(cur)
        outs = list(by_from.get(cur, []))
        if not isinstance(n, ConnectorNode):
            return cur
        if len(outs) != 1:
            return cur
        cur = outs[0].to_node
    return cur
