"""
Serialize event.history for MongoDB storage. Minimal conversion only—preserve structure for recovery.
Supports merged HistoryEvent list (Line SDK) for handoff conv_history dump/restore.
"""

from __future__ import annotations

import dataclasses
import logging
from typing import Any

logger = logging.getLogger(__name__)

# Lazy import to avoid pulling line.events at module load if not needed
_HISTORY_EVENT_TYPE_MAP: dict[str, type] | None = None


def _get_history_event_type_map() -> dict[str, type]:
    """Build map from event type string to Pydantic model (HistoryEvent types from line.events)."""
    global _HISTORY_EVENT_TYPE_MAP
    if _HISTORY_EVENT_TYPE_MAP is not None:
        return _HISTORY_EVENT_TYPE_MAP
    from line.events import (
        AgentDtmfSent,
        AgentHandedOff,
        AgentTextSent,
        AgentToolCalled,
        AgentToolReturned,
        AgentTurnEnded,
        AgentTurnStarted,
        CallEnded,
        CallStarted,
        CustomHistoryEntry,
        UserDtmfSent,
        UserTextSent,
        UserTurnEnded,
        UserTurnStarted,
    )
    try:
        from line.events import UserCustomSent
    except ImportError:
        UserCustomSent = None

    m: dict[str, type] = {
        "call_started": CallStarted,
        "call_ended": CallEnded,
        "agent_handed_off": AgentHandedOff,
        "user_turn_started": UserTurnStarted,
        "user_dtmf_sent": UserDtmfSent,
        "user_text_sent": UserTextSent,
        "user_turn_ended": UserTurnEnded,
        "agent_turn_started": AgentTurnStarted,
        "agent_text_sent": AgentTextSent,
        "agent_dtmf_sent": AgentDtmfSent,
        "agent_turn_ended": AgentTurnEnded,
        "agent_tool_called": AgentToolCalled,
        "agent_tool_returned": AgentToolReturned,
        "custom_history_entry": CustomHistoryEntry,
    }
    if UserCustomSent is not None:
        m["user_custom_sent"] = UserCustomSent
    _HISTORY_EVENT_TYPE_MAP = m
    return m


def _local_event_to_history_event(event: Any) -> Any:
    """Convert a local OutputEvent to HistoryEvent (AgentSendText -> AgentTextSent, etc.)."""
    from line.events import (
        AgentDtmfSent,
        AgentEndCall,
        AgentSendDtmf,
        AgentSendText,
        CallEnded,
        AgentTextSent,
    )
    if isinstance(event, AgentSendText):
        return AgentTextSent(content=event.text)
    if isinstance(event, AgentSendDtmf):
        return AgentDtmfSent(button=event.button)
    if isinstance(event, AgentEndCall):
        return CallEnded()
    from line.events import AgentToolCalled, AgentToolReturned, CustomHistoryEntry
    if isinstance(event, (AgentToolCalled, AgentToolReturned, CustomHistoryEntry)):
        return event
    return None


def build_full_history_for_storage(
    input_history: list[Any],
    local_history: list[tuple[str, Any]],
    current_event_id: str,
) -> list[Any]:
    """
    Merge input_history and local_history into a single list of HistoryEvent for storage.
    Unlike the SDK merge, we never drop "matchable" local events (AgentSendText etc.):
    we convert them to HistoryEvent so stored history includes all agent turns and tool calls.
    """
    from collections import defaultdict
    from line.events import (
        AgentSendText,
        AgentTextSent,
        AgentSendDtmf,
        AgentDtmfSent,
        AgentEndCall,
        CallEnded,
    )
    _INIT = "__init__"

    prior_local = [(eid, e) for eid, e in local_history if eid != current_event_id]
    current_local = [e for eid, e in local_history if eid == current_event_id]
    local_by_event_id: dict[str, list] = defaultdict(list)
    for eid, ev in prior_local:
        local_by_event_id[eid].append(ev)
    init_events = local_by_event_id.pop(_INIT, [])

    def flush_keep_all(q: list) -> list:
        out = []
        for e in q:
            h = _local_event_to_history_event(e)
            if h is not None:
                out.append(h)
        return out

    def concat_agent_send_text(slice_list: list) -> list:
        if not slice_list:
            return []
        out, cur = [], slice_list[0]
        for e in slice_list[1:]:
            if isinstance(cur, AgentSendText) and isinstance(e, AgentSendText):
                cur = AgentSendText(text=cur.text + e.text)
            else:
                out.append(cur)
                cur = e
        out.append(cur)
        return out

    def is_matchable_input(ev: Any) -> bool:
        return isinstance(ev, (AgentTextSent, AgentDtmfSent, CallEnded))

    def is_matchable_local(ev: Any) -> bool:
        return isinstance(ev, (AgentSendText, AgentSendDtmf, AgentEndCall))

    def try_match(local_ev: Any, inp_ev: Any) -> bool:
        if isinstance(local_ev, AgentSendText) and isinstance(inp_ev, AgentTextSent):
            return local_ev.text == inp_ev.content or local_ev.text.startswith(inp_ev.content)
        if isinstance(local_ev, AgentSendDtmf) and isinstance(inp_ev, AgentDtmfSent):
            return local_ev.button == inp_ev.button
        if isinstance(local_ev, AgentEndCall) and isinstance(inp_ev, CallEnded):
            return True
        return False

    def match_and_emit(input_evt: Any, q: list) -> tuple[list, list]:
        emitted = []
        rest = list(q)
        while rest:
            non_match = []
            while rest and not is_matchable_local(rest[0]):
                non_match.append(rest.pop(0))
            emitted.extend(flush_keep_all(non_match))
            if not rest:
                break
            head = rest.pop(0)
            if is_matchable_input(input_evt) and try_match(head, input_evt):
                emitted.append(input_evt)
                trailing = [e for e in rest if not is_matchable_local(e)]
                emitted.extend(flush_keep_all(trailing))
                rest = [e for e in rest if is_matchable_local(e)]
                return emitted, rest
            emitted.extend(flush_keep_all([head]))
        emitted.append(input_evt)
        return emitted, []

    result = list(flush_keep_all(init_events))
    queue = []
    for input_evt in input_history or []:
        eid = getattr(input_evt, "event_id", None)
        if eid and eid in local_by_event_id:
            result.extend(flush_keep_all(queue))
            queue = concat_agent_send_text(local_by_event_id[eid])
        if not is_matchable_input(input_evt):
            result.append(input_evt)
        else:
            emitted, queue = match_and_emit(input_evt, queue)
            result.extend(emitted)
    result.extend(flush_keep_all(queue))
    result.extend(flush_keep_all(current_local))
    return result


def merged_history_to_json_safe(merged: list[Any] | None) -> list[Any]:
    """
    Serialize merged HistoryEvent list (from list(agent.history)) to JSON-serializable list of dicts.
    Uses model_dump() for Pydantic models; falls back for other objects.
    """
    if merged is None or not isinstance(merged, list):
        return []
    out: list[Any] = []
    for item in merged:
        try:
            if hasattr(item, "model_dump"):
                d = item.model_dump()
                if isinstance(d, dict) and "history" in d:
                    d = {k: v for k, v in d.items() if k != "history"}
                out.append(d)
            else:
                out.append(_to_serializable(item))
        except Exception as e:
            logger.warning("merged_history_to_json_safe skip item %s: %s", type(item).__name__, e)
    return out


def conv_history_from_json(data: list[Any] | None) -> list[Any]:
    """
    Deserialize state["conv_history"] (list of dicts) back to List[HistoryEvent].
    Uses type discriminator to pick the correct Pydantic model. Returns empty list on error.
    """
    if data is None or not isinstance(data, list):
        return []
    type_map = _get_history_event_type_map()
    out: list[Any] = []
    for i, item in enumerate(item for item in data if isinstance(item, dict)):
        try:
            type_val = item.get("type")
            if not isinstance(type_val, str):
                continue
            cls = type_map.get(type_val)
            if cls is None:
                logger.debug("conv_history_from_json unknown type %r at index %d", type_val, i)
                continue
            d = dict(item)
            d.pop("history", None)
            out.append(cls.model_validate(d))
        except Exception as e:
            logger.warning("conv_history_from_json skip index %d: %s", i, e)
    return out


def _to_serializable(obj: Any) -> Any:
    """Convert to JSON-serializable form, preserving structure (dataclass -> dict, etc.)."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {k: _to_serializable(v) for k, v in dataclasses.asdict(obj).items()}
    if isinstance(obj, dict):
        return {k: _to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_serializable(item) for item in obj]
    if hasattr(obj, "__dict__") and not isinstance(obj, type):
        return _to_serializable(getattr(obj, "__dict__", obj))
    return str(obj)


def conv_history_to_json_safe(history: list[Any] | None) -> list[Any]:
    """Return event.history as a JSON-serializable list, structure unchanged."""
    if history is None or not isinstance(history, list):
        return []
    return [_to_serializable(item) for item in history]
