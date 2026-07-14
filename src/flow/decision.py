"""
Resolve which decision point applies (e.g. QUALIFIED_PATH vs DISQUALIFIED_PATH)
based on LLM/screening outcomes, and return the consequent question list for the next module.

Branch helpers support multi-edge flows: one or more routing keys (AND match against flow_routing);
values may be int (legacy) or str tokens.
"""

from __future__ import annotations

import logging
from typing import Any, Literal

from src.config.types import BranchConditionScalar, EdgeConfig, DecisionPoint

logger = logging.getLogger(__name__)
_FLOW_BRANCH = "[FlowBranch]"

_INT_SENTINEL = 10**9


def normalize_branch_token(value: Any) -> str:
    """Single canonical form for comparing branch string tokens and user/tool input."""
    if value is None:
        return ""
    t = str(value).strip().lower().replace("_", " ")
    return " ".join(t.split())


def _edge_routing_key_set(edge: EdgeConfig) -> frozenset[str]:
    """Union of condition keys across all decision_points on the edge."""
    keys: set[str] = set()
    for dp in edge.decision_points:
        keys.update(dp.conditions.keys())
    return frozenset(keys)


def routing_keys_from_edges(edges: list[EdgeConfig]) -> tuple[str, ...]:
    """
    All parallel branch edges must share the same set of condition keys (evaluation dimensions).
    Returns sorted tuple for stable ordering.
    """
    if not edges:
        raise ValueError("No edges in branch group.")
    sets = [_edge_routing_key_set(e) for e in edges]
    if any(len(s) == 0 for s in sets):
        raise ValueError("Branch edge missing routing conditions in decision_points.")
    first = sets[0]
    for i, s in enumerate(sets[1:], start=1):
        if s != first:
            raise ValueError(
                f"Inconsistent routing keys across branch edges: first edge has {sorted(first)!r}, "
                f"edge {i} ({edges[i].to_node!r}) has {sorted(s)!r}; "
                "all parallel edges must use the same evaluation key set."
            )
    return tuple(sorted(first))


def routing_key_from_edges(edges: list[EdgeConfig]) -> str:
    """
    Backward-compatible single-key accessor. Raises if the fan-out uses multiple routing keys;
    use ``routing_keys_from_edges`` instead.
    """
    rks = routing_keys_from_edges(edges)
    if len(rks) != 1:
        raise ValueError(
            f"Branch uses multiple routing keys {list(rks)!r}; use routing_keys_from_edges instead."
        )
    return rks[0]


def branch_condition_value(edge: EdgeConfig, routing_key: str) -> BranchConditionScalar | None:
    """Scalar branch value on ``routing_key`` for this edge, or None if unset."""
    for dp in edge.decision_points:
        if routing_key in dp.conditions:
            return dp.conditions[routing_key]
    return None


def branch_value_kind_for_edges(edges: list[EdgeConfig], routing_key: str) -> Literal["int", "str"]:
    """
    All non-missing branch values for ``routing_key`` must share the same kind (int or str).
    """
    kinds: set[str] = set()
    for e in edges:
        v = branch_condition_value(e, routing_key)
        if v is None:
            continue
        kinds.add("int" if isinstance(v, int) else "str")
    if not kinds:
        raise ValueError(f"No branch condition values for routing_key {routing_key!r} on edges.")
    if len(kinds) > 1:
        raise ValueError(
            f"Mixed int and str branch values for routing_key {routing_key!r}; use one kind per fan-out."
        )
    return "int" if kinds == {"int"} else "str"


def order_branch_edges(
    edges: list[EdgeConfig],
    routing_keys: tuple[str, ...] | str,
) -> list[EdgeConfig]:
    """
    Stable order: lexicographic tuple over per-key sort keys (int numeric, str normalized), then to_node.
    """
    rks = (routing_keys,) if isinstance(routing_keys, str) else tuple(routing_keys)
    if not rks:
        return list(edges)

    kinds = [branch_value_kind_for_edges(edges, k) for k in rks]

    def sort_key(e: EdgeConfig) -> tuple:
        parts: list = []
        for k, kind in zip(rks, kinds):
            v = branch_condition_value(e, k)
            if kind == "int":
                iv = int(v) if isinstance(v, int) else _INT_SENTINEL
                parts.append((0, iv))
            else:
                sv = normalize_branch_token(v) if v is not None else "\xff"
                parts.append((1, sv))
        flat: list = []
        for p in parts:
            flat.extend(p)
        return (*flat, e.to_node)

    return sorted(edges, key=sort_key)


def primary_branch_value(edge: EdgeConfig, routing_key: str) -> int:
    """
    Int branch code for this edge, or sentinel if unset or value is a string token.
    Prefer ``branch_condition_value`` when str tokens are used.
    """
    v = branch_condition_value(edge, routing_key)
    if isinstance(v, int):
        return v
    return _INT_SENTINEL


def _coerce_stored_int(raw: Any) -> int | None:
    try:
        return int(raw) if raw is not None else None
    except (TypeError, ValueError):
        return None


def _edge_matches_routing(
    e: EdgeConfig,
    routing_keys: tuple[str, ...],
    kinds: list[Literal["int", "str"]],
    routing_results: dict[str, Any],
) -> bool:
    """True if stored flow_routing matches this edge's expected values for every key (AND)."""
    for k, kind in zip(routing_keys, kinds):
        ev = branch_condition_value(e, k)
        raw = routing_results.get(k)
        if kind == "int":
            if not isinstance(ev, int):
                return False
            val = _coerce_stored_int(raw)
            if val is None or val != ev:
                return False
        else:
            if not isinstance(ev, str):
                return False
            if raw is None or (isinstance(raw, str) and not raw.strip()):
                return False
            if normalize_branch_token(raw) != normalize_branch_token(ev):
                return False
    return True


def resolve_branch_index(
    ordered_edges: list[EdgeConfig],
    routing_keys: tuple[str, ...] | str,
    routing_results: dict[str, Any] | None,
) -> int:
    """
    Map global/module routing store to index into ``ordered_edges`` / parallel candidate agents.
    AND semantics: every key in ``routing_keys`` must match the edge's condition for that key.
    """
    routing_results = routing_results or {}
    rks = (routing_keys,) if isinstance(routing_keys, str) else tuple(routing_keys)
    if not rks:
        logger.warning("%s resolve_branch_index empty routing_keys -> fallback 0", _FLOW_BRANCH)
        return 0

    kinds = [branch_value_kind_for_edges(ordered_edges, k) for k in rks]
    snapshot = {k: routing_results.get(k) for k in rks}

    for i, e in enumerate(ordered_edges):
        if _edge_matches_routing(e, rks, kinds, routing_results):
            logger.info(
                "%s resolve_branch_index routing_keys=%r snapshot=%r matched edge_index=%s to_node=%s",
                _FLOW_BRANCH,
                list(rks),
                snapshot,
                i,
                e.to_node,
            )
            return i

    logger.warning(
        "%s resolve_branch_index routing_keys=%r snapshot=%r no_matching_edge among %s -> fallback 0",
        _FLOW_BRANCH,
        list(rks),
        snapshot,
        [
            (
                e.to_node,
                {k: branch_condition_value(e, k) for k in rks},
            )
            for e in ordered_edges
        ],
    )
    return 0


def resolve_decision_point(
    edge: EdgeConfig,
    screening_results: dict[str, int] | None,
) -> list[str]:
    """
    Pick the first matching decision point on the edge.
    screening_results: question_id -> 0 (fail) or 1 (pass), from screening/knock_out module.
    Returns the 'content' list (question ids to run in next module) for that decision point.
    """
    screening_results = screening_results or {}
    for dp in edge.decision_points:
        if _matches(dp, screening_results):
            return list(dp.content)

    if edge.decision_points:
        return list(edge.decision_points[0].content)
    return []


def _coerce_condition_val(raw: Any) -> int | None:
    if raw is None:
        return None
    if isinstance(raw, bool):
        return int(raw)
    if isinstance(raw, int):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            return int(raw.strip(), 10)
        except ValueError:
            return None
    return None


def _matches(dp: DecisionPoint, results: dict[str, int]) -> bool:
    """True if this decision point's conditions match screening_results (int conditions only)."""
    if not dp.conditions:
        return True
    for question_id, expected in dp.conditions.items():
        if isinstance(expected, str):
            continue
        got = _coerce_condition_val(results.get(question_id))
        if got != int(expected):
            return False
    return True
