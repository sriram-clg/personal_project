"""Loopback tool: persist branch routing (int code or string token) to global (and optional module) memory."""

from __future__ import annotations

import logging
import time
from typing import Annotated, Any, Literal

from line.llm_agent import loopback_tool

from src.flow.branch_labels import resolve_label_to_code, resolve_str_branch_token
from src.logging.flow_logger import log_global_memory_updated, log_module_memory_updated, log_tool_called
from src.memory import KEY_FLOW_ROUTING
from tools._common import finalize_tool_langfuse_usage

logger = logging.getLogger(__name__)
_FLOW_BRANCH = "[FlowBranch]"


def _parse_branch_code_int(raw: Any) -> int | None:
    """Coerce tool ``branch_code`` (int, numeric str, or bool) for routing storage."""
    if raw is None:
        return None
    if isinstance(raw, bool):
        return int(raw)
    if isinstance(raw, int):
        return raw
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return None
        try:
            return int(s, 10)
        except ValueError:
            return None
    return None


def make_store_flow_routing_tool(
    global_memory: dict[str, Any],
    module_memory: dict[str, Any] | None = None,
    default_key: str | None = None,
    *,
    routing_mode: Literal["int", "str"] = "int",
    label_to_code: dict[str, int] | None = None,
    str_synonym_to_canonical: dict[str, str] | None = None,
    branch_choice_doc: str | None = None,
    rubrics_snippet: str | None = None,
) -> Any:
    """
    Store a branch value under ``KEY_FLOW_ROUTING[key]`` in global memory.
    Integer mode: ``branch_code`` or ``branch_label`` resolved via ``label_to_code``.
    String mode: ``branch_condition``, ``branch_label``, or numeric ``branch_code`` (1-based index
    along ordered branch edges, same as int routing) resolved via synonym map; stores the normalized
    canonical token from the flow edges.
    """
    label_map = dict(label_to_code or {})
    str_map = dict(str_synonym_to_canonical or {})
    rubrics_extra = (rubrics_snippet or "").strip()
    rubrics_block = f"\n\nRubric guidance for this question:\n{rubrics_extra}" if rubrics_extra else ""

    if routing_mode == "str":
        doc_label = (
            branch_choice_doc
            or "Optional alias: same as branch_condition when using a configured routing_label / routing_aliases."
        )
        doc_condition = (
            (branch_choice_doc or "Canonical branch token from the flow for this routing key.")
            + rubrics_block
        )
        doc_code = "Not used for string-token branch flows; use branch_condition or branch_label."
    else:
        doc_label = (
            branch_choice_doc
            or "Optional: branch name from flow edge routing_label / routing_aliases "
            "(case-insensitive; spaces and underscores equivalent)."
        )
        doc_condition = "Not used for integer branch flows; use branch_label or branch_code." + rubrics_block
        doc_code = (
            "Integer branch code from edge decision_points for this routing key. "
            "Use when omitting branch_label, or when no routing_label is configured on edges."
        ) + rubrics_block

    @loopback_tool
    async def store_flow_routing(
        ctx,
        routing_key: Annotated[
            str | None,
            "REQUIRED BEHAVIOR: If this tool is available, call it immediately after the user answers. "
            "This tool records the routing decision used for branching. "
            "routing_key is optional (default is preconfigured for this question). "
            "If provided, it should match the graph key / KO_* question id.",
        ] = None,
        branch_label: Annotated[str | None, doc_label] = None,
        branch_condition: Annotated[str | None, doc_condition] = None,
        branch_code: Annotated[Any, doc_code] = 0,
    ) -> str:
        """
        REQUIRED: Call this tool exactly once per routing question, immediately after the user answers.
        It stores a single canonical branch value into global memory for downstream BranchDispatchAgent routing.
        """
        t_tool = time.perf_counter()
        canonical = (default_key or "").strip() or None
        llm_key = (routing_key or "").strip() or None
        keys_to_write: list[str] = []
        if canonical:
            keys_to_write.append(canonical)
        if llm_key and llm_key not in keys_to_write:
            keys_to_write.append(llm_key)
        if not keys_to_write:
            msg = "store_flow_routing: routing_key is required (or configure default_key on tool factory)."
            log_tool_called(
                "store_flow_routing",
                {
                    "routing_key": routing_key,
                    "branch_label": branch_label,
                    "branch_condition": branch_condition,
                    "branch_code": branch_code,
                },
                msg,
            )
            finalize_tool_langfuse_usage(global_memory, t_tool)
            return msg

        primary = keys_to_write[0]
        bl_raw = (branch_label or "").strip()
        bc_raw = (branch_condition or "").strip()

        if routing_mode == "str":
            if not str_map:
                msg = (
                    "store_flow_routing: string-token routing is configured but no synonym map was built "
                    "from flow edges; check decision_points and that question_id matches graph routing keys."
                )
                log_tool_called(
                    "store_flow_routing",
                    {"routing_key": primary, "branch_condition": bc_raw or None, "branch_label": bl_raw or None},
                    msg,
                )
                finalize_tool_langfuse_usage(global_memory, t_tool)
                return msg
            # Try condition, label, then numeric branch_code (maps via order_branch_edges aliases "1","2",…).
            parsed_idx = _parse_branch_code_int(branch_code)
            str_candidates: list[str] = []
            if bc_raw:
                str_candidates.append(bc_raw)
            if bl_raw:
                str_candidates.append(bl_raw)
            # Avoid treating schema default branch_code=0 as a str-token hint when no text args are set.
            if parsed_idx is not None and (parsed_idx != 0 or bc_raw or bl_raw):
                str_candidates.append(str(parsed_idx))
            token: str | None = None
            matched_raw: str | None = None
            for cand in str_candidates:
                if not cand:
                    continue
                token = resolve_str_branch_token(str_map, cand)
                if token is not None:
                    matched_raw = cand
                    break
            if token is None:
                if not str_candidates:
                    msg = (
                        "store_flow_routing: pass branch_condition, branch_label, or a non-zero numeric "
                        "branch_code matching a configured branch for this routing key."
                    )
                else:
                    sample = sorted(set(str_map.values()))[:24]
                    tried = [x for x in str_candidates if x]
                    msg = (
                        f"store_flow_routing: unknown branch token(s) {tried!r}. "
                        f"Allowed canonical tokens include: {sample!r}."
                    )
                log_tool_called(
                    "store_flow_routing",
                    {"routing_key": primary, "branch_condition": bc_raw or None, "branch_label": bl_raw or None},
                    msg,
                )
                finalize_tool_langfuse_usage(global_memory, t_tool)
                return msg
            stored_value: int | str = token
            if parsed_idx is not None and matched_raw == str(parsed_idx):
                logger.info(
                    "%s store_flow_routing str mode matched numeric branch_code=%r -> token=%r routing_key=%r",
                    _FLOW_BRANCH,
                    parsed_idx,
                    token,
                    primary,
                )
            elif bc_raw and bl_raw and matched_raw == bl_raw and bc_raw != bl_raw:
                logger.info(
                    "%s store_flow_routing str mode matched branch_label after branch_condition miss "
                    "routing_key=%r matched=%r",
                    _FLOW_BRANCH,
                    primary,
                    token,
                )
        else:
            parsed = _parse_branch_code_int(branch_code)
            code: int | None = None
            resolved_from_label: int | None = None
            if bl_raw and label_map:
                resolved_from_label = resolve_label_to_code(label_map, bl_raw)
                if resolved_from_label is not None:
                    code = int(resolved_from_label)

            if code is None:
                if parsed is None:
                    if bl_raw:
                        msg = (
                            "store_flow_routing: could not map branch_label to a branch code "
                            f"({bl_raw!r}) and branch_code is missing or not an integer. "
                            "Pass branch_code matching edge decision_points for this routing key."
                        )
                        if label_map:
                            sample = sorted(set(label_map.keys()))[:24]
                            msg += f" Configured labels include: {sample!r}."
                    else:
                        msg = f"store_flow_routing: invalid branch_code {branch_code!r}."
                    log_tool_called(
                        "store_flow_routing",
                        {
                            "routing_key": keys_to_write[0],
                            "branch_label": bl_raw or None,
                            "branch_code": branch_code,
                        },
                        msg,
                    )
                    finalize_tool_langfuse_usage(global_memory, t_tool)
                    return msg
                code = parsed
                if bl_raw and resolved_from_label is None:
                    logger.info(
                        "%s store_flow_routing int mode using branch_code=%s (label unresolved or no label map; "
                        "branch_label=%r primary_key=%r)",
                        _FLOW_BRANCH,
                        code,
                        bl_raw,
                        primary,
                    )
            stored_value = code

        store = global_memory.get(KEY_FLOW_ROUTING)
        if not isinstance(store, dict):
            store = {}
            global_memory[KEY_FLOW_ROUTING] = store
        prev_primary = store.get(primary)
        for k in keys_to_write:
            store[k] = stored_value
        try:
            full_routing = dict(store)
        except Exception:
            full_routing = {"_error": "could_not_copy"}
        logger.info(
            "%s store_flow_routing wrote keys=%s stored_value=%r branch_label_input=%r branch_condition_input=%r "
            "primary=%r llm_routing_key=%r default_key_config=%r routing_mode=%s full_flow_routing_after=%s",
            _FLOW_BRANCH,
            keys_to_write,
            stored_value,
            bl_raw or None,
            bc_raw or None,
            primary,
            llm_key,
            default_key,
            routing_mode,
            full_routing,
        )
        log_global_memory_updated(
            "flow_routing",
            primary,
            previous_value=prev_primary,
            new_value=stored_value,
        )
        if module_memory is not None and isinstance(module_memory, dict):
            mprev_primary = module_memory.get(primary)
            for k in keys_to_write:
                module_memory[k] = stored_value
            log_module_memory_updated(
                primary,
                previous_value=mprev_primary,
                new_value=stored_value,
            )
        msg = f"Recorded branch {primary}={stored_value!r} for downstream routing."
        log_tool_called(
            "store_flow_routing",
            {
                "routing_key": primary,
                "stored_value": stored_value,
                "branch_label": bl_raw or None,
                "branch_condition": bc_raw or None,
                "branch_code": branch_code if routing_mode == "int" else None,
                "keys_written": keys_to_write,
                "routing_mode": routing_mode,
            },
            msg,
        )
        finalize_tool_langfuse_usage(global_memory, t_tool)
        return msg

    return store_flow_routing
