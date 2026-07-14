"""
Trim flow JSON when resuming mid-module: drop completed question ids from edges and
from the module's config.questions so the agent factory builds a chain from the
resume question onward.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


def _edge_to_node(edge: dict[str, Any]) -> str | None:
    v = edge.get("to")
    if v is None:
        v = edge.get("to_node")
    return str(v) if v is not None else None


def _canonical_question_order(config: dict[str, Any], module_node_id: str) -> list[str] | None:
    """Order from first incoming edge with non-empty string content, else questions dict keys."""
    edges = config.get("edges")
    if not isinstance(edges, list):
        return None
    for e in edges:
        if not isinstance(e, dict):
            continue
        if _edge_to_node(e) != module_node_id:
            continue
        for dp in e.get("decision_points") or []:
            if not isinstance(dp, dict):
                continue
            content = dp.get("content")
            if not isinstance(content, list) or not content:
                continue
            if not all(isinstance(x, str) and x.strip() for x in content):
                continue
            return list(content)
    nodes = config.get("nodes")
    if not isinstance(nodes, dict):
        return None
    mod = nodes.get(module_node_id)
    if not isinstance(mod, dict):
        return None
    cfg = mod.get("config") or {}
    if not isinstance(cfg, dict):
        return None
    qs = cfg.get("questions")
    if isinstance(qs, dict) and qs:
        return list(qs.keys())
    return None


def trim_flow_config_for_resume_module_questions(
    config: dict[str, Any],
    module_node_id: str,
    resume_question_id: str,
) -> None:
    """
    Mutate config in place: keep only resume_question_id and later questions (canonical order).
    Trims decision_points[].content on edges targeting this module and rebuilds
    nodes[module_node_id].config.questions to the suffix.

    If resume_question_id is unknown or the module has no questions, logs and returns
    without changes.
    """
    rid = (resume_question_id or "").strip()
    if not rid:
        return

    nodes = config.get("nodes")
    if not isinstance(nodes, dict):
        logger.warning("resume trim: config has no nodes")
        return
    mod = nodes.get(module_node_id)
    if not isinstance(mod, dict):
        logger.warning("resume trim: module node %r missing", module_node_id)
        return
    cfg = mod.get("config") or {}
    if not isinstance(cfg, dict):
        logger.warning("resume trim: module %r has no config", module_node_id)
        return
    orig_questions = cfg.get("questions")
    if not isinstance(orig_questions, dict) or not orig_questions:
        logger.warning("resume trim: module %r has no questions", module_node_id)
        return

    canonical = _canonical_question_order(config, module_node_id)
    if not canonical:
        logger.warning("resume trim: could not resolve canonical order for %r", module_node_id)
        return

    if rid not in canonical:
        logger.warning(
            "resume trim: question_id %r not in canonical order for %r, skipping trim",
            rid,
            module_node_id,
        )
        return

    idx = canonical.index(rid)
    suffix = canonical[idx:]
    qkey_set = set(orig_questions.keys())

    edges = config.get("edges")
    if isinstance(edges, list):
        for e in edges:
            if not isinstance(e, dict):
                continue
            if _edge_to_node(e) != module_node_id:
                continue
            for dp in e.get("decision_points") or []:
                if not isinstance(dp, dict):
                    continue
                c = dp.get("content")
                if not isinstance(c, list) or not c:
                    continue
                if not all(isinstance(x, str) and x in qkey_set for x in c):
                    continue
                keep = set(c)
                dp["content"] = [q for q in suffix if q in keep]

    new_questions: dict[str, Any] = {}
    for k in suffix:
        if k in orig_questions:
            new_questions[k] = orig_questions[k]
    cfg["questions"] = new_questions
