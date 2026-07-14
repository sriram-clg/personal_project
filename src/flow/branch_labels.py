"""
Build label → branch_code maps (int mode) and synonym → canonical token maps (str mode)
for ``store_flow_routing``, from edge ``decision_points`` and ``routing_label`` /
``routing_aliases``.
"""

from __future__ import annotations

import logging
from typing import Literal

from src.config.types import FlowConfig
from src.flow.decision import (
    branch_condition_value,
    branch_value_kind_for_edges,
    normalize_branch_token,
    order_branch_edges,
    routing_keys_from_edges,
)
from src.flow.topology import edges_by_from_list

logger = logging.getLogger(__name__)


def _norm_variants(raw: str) -> set[str]:
    """Normalization keys for fuzzy label match (spacing / underscore)."""
    s = (raw or "").strip()
    if not s:
        return set()
    lower = s.lower()
    collapsed_space = " ".join(lower.split())
    unders = collapsed_space.replace(" ", "_")
    spaced = unders.replace("_", " ")
    return {collapsed_space, unders, spaced} - {""}


def _iter_branch_groups_for_routing_key(flow: FlowConfig, routing_key: str):
    """Yield ``outs`` for every multi-edge fan-out whose routing key set includes ``routing_key``."""
    rk = (routing_key or "").strip()
    if not rk:
        return
    by_from = edges_by_from_list(flow)
    for _from_nid, outs in by_from.items():
        if len(outs) < 2:
            continue
        try:
            group_keys = routing_keys_from_edges(outs)
        except ValueError:
            continue
        if rk not in group_keys:
            continue
        yield outs


def edges_group_for_routing_key(flow: FlowConfig, routing_key: str) -> list | None:
    """First multi-edge fan-out whose canonical routing key equals ``routing_key``."""
    for outs in _iter_branch_groups_for_routing_key(flow, routing_key):
        return list(outs)
    return None


def routing_mode_for_key(flow: FlowConfig, routing_key: str) -> Literal["int", "str"] | None:
    """``int`` / ``str`` for a branch group with this key, or ``None`` if none found."""
    outs = edges_group_for_routing_key(flow, routing_key)
    if not outs:
        return None
    try:
        return branch_value_kind_for_edges(outs, routing_key.strip())
    except ValueError:
        return None


def register_label_aliases(mapping: dict[str, int], raw: str, code: int) -> None:
    """Add all normalized forms of ``raw`` -> ``code`` to ``mapping``."""
    for v in _norm_variants(raw):
        if v in mapping and mapping[v] != code:
            logger.warning(
                "branch label map: duplicate normalized label %r maps to %s and %s (later wins)",
                v,
                mapping[v],
                code,
            )
        mapping[v] = code


def register_str_aliases(mapping: dict[str, str], raw: str, canonical_norm: str) -> None:
    """Map every normalized variant of ``raw`` to the canonical normalized token."""
    for v in _norm_variants(raw):
        if v in mapping and mapping[v] != canonical_norm:
            logger.warning(
                "branch token map: duplicate normalized label %r maps to %r and %r (later wins)",
                v,
                mapping[v],
                canonical_norm,
            )
        mapping[v] = canonical_norm


def build_label_to_code_map(flow: FlowConfig, routing_key: str) -> dict[str, int]:
    """
    For int-mode fan-outs only: map ``routing_label`` / ``routing_aliases`` to each edge's
    integer ``branch_condition_value``. Merges every matching fan-out in the flow.
    """
    rk = (routing_key or "").strip()
    if not rk:
        return {}
    out: dict[str, int] = {}
    for outs in _iter_branch_groups_for_routing_key(flow, rk):
        try:
            if branch_value_kind_for_edges(outs, rk) != "int":
                continue
        except ValueError:
            continue
        for e in outs:
            code = branch_condition_value(e, rk)
            if not isinstance(code, int):
                continue
            if e.routing_label:
                register_label_aliases(out, e.routing_label, code)
            for alias in e.routing_aliases:
                register_label_aliases(out, alias, code)
    return out


def build_str_synonym_to_canonical(flow: FlowConfig, routing_key: str) -> dict[str, str]:
    """
    For str-mode fan-outs: normalized alias -> normalized canonical token (from edge condition).
    Merges every matching fan-out in the flow.
    """
    rk = (routing_key or "").strip()
    if not rk:
        return {}
    out: dict[str, str] = {}
    for outs in _iter_branch_groups_for_routing_key(flow, rk):
        try:
            if branch_value_kind_for_edges(outs, rk) != "str":
                continue
        except ValueError:
            continue
        for e in outs:
            cv = branch_condition_value(e, rk)
            if not isinstance(cv, str):
                continue
            canon = normalize_branch_token(cv)
            if not canon:
                continue
            register_str_aliases(out, cv, canon)
            if e.routing_label:
                register_str_aliases(out, e.routing_label, canon)
            for alias in e.routing_aliases:
                register_str_aliases(out, alias, canon)
        # Same order as BranchDispatchAgent / langfuse_factory so "1","2","3" match spoken options.
        try:
            rks_tpl = routing_keys_from_edges(outs)
            ordered_edges = order_branch_edges(outs, rks_tpl)
        except ValueError:
            ordered_edges = list(outs)
        for idx, e in enumerate(ordered_edges, start=1):
            cv = branch_condition_value(e, rk)
            if not isinstance(cv, str):
                continue
            canon = normalize_branch_token(cv)
            if not canon:
                continue
            register_str_aliases(out, str(idx), canon)
    return out


def format_branch_choice_hint(flow: FlowConfig, routing_key: str) -> str:
    """Short human-readable list for tool / prompt text (int or str mode)."""
    rk = (routing_key or "").strip()
    if not rk:
        return ""
    for outs in _iter_branch_groups_for_routing_key(flow, rk):
        try:
            kind = branch_value_kind_for_edges(outs, rk)
        except ValueError:
            return ""
        parts: list[str] = []
        if kind == "int":
            for e in outs:
                code = branch_condition_value(e, rk)
                if not isinstance(code, int):
                    continue
                label = (e.routing_label or "").strip() or e.to_node
                parts.append(f"{label!r} -> {code}")
        else:
            for e in outs:
                cv = branch_condition_value(e, rk)
                if not isinstance(cv, str):
                    continue
                canon = normalize_branch_token(cv)
                label = (e.routing_label or "").strip() or cv or e.to_node
                parts.append(f"{label!r} -> {canon!r}")
        return "; ".join(parts)
    return ""


def resolve_label_to_code(label_map: dict[str, int], raw: str | None) -> int | None:
    """Return branch code if ``raw`` matches any normalized variant, else None."""
    if raw is None or not str(raw).strip():
        return None
    for v in _norm_variants(str(raw)):
        if v in label_map:
            return label_map[v]
    return None


def resolve_str_branch_token(synonym_map: dict[str, str], raw: str | None) -> str | None:
    """Return canonical normalized token if ``raw`` matches a variant key, else None."""
    if raw is None or not str(raw).strip():
        return None
    for v in _norm_variants(str(raw)):
        if v in synonym_map:
            return synonym_map[v]
    return None


def branch_choice_doc_hint(label_map: dict[str, int], formatted_hint: str) -> str:
    if not label_map:
        return "Integer branch_code from the flow edges for this routing key."
    base = formatted_hint or ", ".join(sorted({f"{k!r}" for k in label_map.keys()}))
    return (
        f"Preferred: pass branch_label using one of the configured names (match is case-insensitive; "
        f"spaces/underscores equivalent). Mapping: {base}. "
        f"Alternatively pass branch_code as the integer code."
    )


def str_branch_choice_doc_hint(formatted_hint: str) -> str:
    base = formatted_hint or "configured branch tokens from the flow edges"
    return (
        f"Pass branch_condition (or branch_label) as one of the configured branch tokens or aliases "
        f"(case-insensitive; spaces and underscores equivalent). Choices: {base}."
    )
