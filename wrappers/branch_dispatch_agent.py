"""
Single handoff target for multi-branch module exits: reads KEY_FLOW_ROUTING from global memory
and forwards process() to the chosen candidate agent (one handoff target object for the module chain).
"""

from __future__ import annotations

import logging
from typing import Any, AsyncIterator

from src.config.types import BranchConditionScalar, EdgeConfig
from src.flow.decision import branch_condition_value, resolve_branch_index
from src.memory import KEY_FLOW_ROUTING

logger = logging.getLogger(__name__)

# Greppable prefix for branch dispatch tracing
_FLOW_BRANCH = "[FlowBranch]"


def _agent_label(agent: Any) -> str:
    if agent is None:
        return "None"
    name = getattr(agent, "_agent_name", None)
    if isinstance(name, str) and name.strip():
        return name.strip()
    return type(agent).__name__


def _event_label(event: Any) -> str:
    return type(event).__name__ if event is not None else "None"


class BranchDispatchAgent:
    """
    ``candidates[i]`` aligns with ``ordered_edges[i]`` (same order as sorted branch dimensions).
    ``routing_keys`` may contain multiple keys; all must match stored ``flow_routing`` (AND).
    """

    def __init__(
        self,
        candidates: list[Any],
        *,
        routing_keys: tuple[str, ...],
        global_memory: dict[str, Any],
        ordered_edges: list[EdgeConfig],
        fallback_index: int = 0,
    ) -> None:
        self._candidates = list(candidates)
        self._routing_keys = tuple(routing_keys)
        self._global_memory = global_memory
        self._ordered_edges = list(ordered_edges)
        self._fallback_index = fallback_index
        self._agent_name = "branch_dispatch"
        self._system_prompt = ""
        self._chosen_once: Any | None = None
        self._process_invocation = 0
        self._last_resolved_index: int | None = None

        branches = []
        for i, e in enumerate(self._ordered_edges):
            sig = {k: branch_condition_value(e, k) for k in self._routing_keys}
            branches.append(
                {
                    "index": i,
                    "branch_signature": sig,
                    "to_node": e.to_node,
                    "candidate": _agent_label(self._candidates[i] if i < len(self._candidates) else None),
                }
            )
        fr_preview: dict[str, Any] = {}
        if isinstance(global_memory.get(KEY_FLOW_ROUTING), dict):
            try:
                fr_preview = dict(global_memory[KEY_FLOW_ROUTING])
            except Exception:
                fr_preview = {"_error": "could_not_copy_flow_routing"}

        logger.info(
            "%s BranchDispatchAgent.__init__ id=%s routing_keys=%r num_candidates=%s branches=%s "
            "global_memory.flow_routing_at_build=%s",
            _FLOW_BRANCH,
            id(self),
            list(self._routing_keys),
            len(self._candidates),
            branches,
            fr_preview,
        )

    def branch_values(self) -> list[dict[str, BranchConditionScalar | None]]:
        return [
            {k: branch_condition_value(e, k) for k in self._routing_keys} for e in self._ordered_edges
        ]

    def _routing_blob(self) -> dict[str, Any]:
        gm = self._global_memory
        blob = gm.get(KEY_FLOW_ROUTING)
        if not isinstance(blob, dict):
            blob = {}
            gm[KEY_FLOW_ROUTING] = blob
        return blob

    def get_resolved_index(self) -> int:
        if not self._candidates:
            logger.warning("%s get_resolved_index id=%s no candidates -> 0", _FLOW_BRANCH, id(self))
            return 0
        blob = self._routing_blob()
        try:
            blob_snapshot = dict(blob)
        except Exception:
            blob_snapshot = {"_repr": repr(blob)}
        snapshot = {k: blob.get(k) for k in self._routing_keys}
        idx_raw = resolve_branch_index(self._ordered_edges, self._routing_keys, blob)
        idx = max(0, min(idx_raw, len(self._candidates) - 1))

        missing = [k for k in self._routing_keys if snapshot.get(k) is None]
        mismatch_hint = ""
        if missing and blob_snapshot:
            mismatch_hint = (
                f" LOOKUP_MISS: missing or null values for routing_keys {missing!r}; "
                f"expected_keys={list(self._routing_keys)!r} snapshot={snapshot!r} "
                f"keys_present={list(blob_snapshot.keys())!r}."
            )
        elif missing and not blob_snapshot:
            mismatch_hint = " empty_flow_routing — store_flow_routing may not have run before handoff; fallback index 0."

        logger.info(
            "%s get_resolved_index id=%s routing_keys=%r routing_snapshot=%r resolve_branch_index=%s "
            "clamped_index=%s full_flow_routing_snapshot=%s%s",
            _FLOW_BRANCH,
            id(self),
            list(self._routing_keys),
            snapshot,
            idx_raw,
            idx,
            blob_snapshot,
            mismatch_hint,
        )
        self._last_resolved_index = idx
        return idx

    def get_resolved_agent(self) -> Any:
        if not self._candidates:
            return None
        idx = self.get_resolved_index()
        ag = self._candidates[idx]
        logger.info(
            "%s get_resolved_agent id=%s index=%s chosen=%s",
            _FLOW_BRANCH,
            id(self),
            idx,
            _agent_label(ag),
        )
        return ag

    def get_resolved_target_node_id(self) -> str:
        i = self.get_resolved_index()
        if 0 <= i < len(self._ordered_edges):
            nid = self._ordered_edges[i].to_node
            logger.info(
                "%s get_resolved_target_node_id id=%s index=%s to_node=%s",
                _FLOW_BRANCH,
                id(self),
                i,
                nid,
            )
            return nid
        logger.warning("%s get_resolved_target_node_id id=%s index=%s out_of_range", _FLOW_BRANCH, id(self), i)
        return ""

    async def process(self, env: Any, event: Any) -> AsyncIterator[Any]:
        self._process_invocation += 1
        inv = self._process_invocation
        evt = _event_label(event)

        if self._chosen_once is None:
            logger.info(
                "%s process id=%s invocation=%s event=%s phase=first_resolve (locking chosen child)",
                _FLOW_BRANCH,
                id(self),
                inv,
                evt,
            )
            self._chosen_once = self.get_resolved_agent()
            if self._chosen_once is None:
                logger.error(
                    "%s process id=%s invocation=%s no resolved agent for routing_keys=%s",
                    _FLOW_BRANCH,
                    id(self),
                    inv,
                    list(self._routing_keys),
                )
                return
            logger.info(
                "%s process id=%s invocation=%s locked index=%s forwarding_to=%s",
                _FLOW_BRANCH,
                id(self),
                inv,
                self._last_resolved_index,
                _agent_label(self._chosen_once),
            )
        else:
            logger.debug(
                "%s process id=%s invocation=%s event=%s phase=forward (sticky=%s)",
                _FLOW_BRANCH,
                id(self),
                inv,
                evt,
                _agent_label(self._chosen_once),
            )

        assert self._chosen_once is not None
        out_count = 0
        async for out in self._chosen_once.process(env, event):
            out_count += 1
            yield out
        if out_count == 0:
            logger.debug(
                "%s process id=%s invocation=%s event=%s yielded_no_outputs_from_child",
                _FLOW_BRANCH,
                id(self),
                inv,
                evt,
            )
