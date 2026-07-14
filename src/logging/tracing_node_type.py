"""Resolve ``node_type`` and trace cursor metadata from ``agent_name`` for observability I/O."""

from __future__ import annotations

from typing import Any

from src.memory import KEY_CURRENT_NODE_ID, KEY_CURRENT_QUESTION_ID

# Stored on shared ``global_memory`` at agent build time (``langfuse_factory``).
KEY_AGENT_NODE_TYPES = "_agent_node_types"
KEY_AGENT_TRACE_CURSORS = "_agent_trace_cursors"

# Copy on call-scoped env for span updates that do not carry ``global_memory``.
_ENV_KEY_AGENT_NODE_TYPES = "_trace_agent_node_types"
_ENV_KEY_AGENT_TRACE_CURSORS = "_trace_agent_trace_cursors"


def register_agent_trace_metadata(
    global_memory: dict[str, Any] | None,
    agent_name: str,
    *,
    node_type: str,
    node_id: str = "",
    question_id: str = "",
) -> None:
    """Register ``node_type`` and cursor keys for an agent's trace ``agent_name``."""
    an = (agent_name or "").strip()
    if not an or not isinstance(global_memory, dict):
        return
    nt = (node_type or "").strip()
    if nt:
        types = global_memory.get(KEY_AGENT_NODE_TYPES)
        if not isinstance(types, dict):
            types = {}
            global_memory[KEY_AGENT_NODE_TYPES] = types
        types[an] = nt
    nid = (node_id or an).strip()
    qid = (question_id or "").strip()
    if nid:
        cursors = global_memory.get(KEY_AGENT_TRACE_CURSORS)
        if not isinstance(cursors, dict):
            cursors = {}
            global_memory[KEY_AGENT_TRACE_CURSORS] = cursors
        cursors[an] = {"node_id": nid, "question_id": qid}


def find_global_memory_from_agent(agent: Any) -> dict[str, Any] | None:
    """Walk the agent chain and return the first shared ``global_memory`` dict."""
    cur: Any = agent
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        gm = getattr(cur, "_global_memory", None)
        if isinstance(gm, dict):
            return gm
        for attr in ("_next_agent", "_inner", "_llm_agent"):
            nxt = getattr(cur, attr, None)
            if nxt is not None:
                cur = nxt
                break
        else:
            break
    return None


def sync_trace_registry_env(env: Any, global_memory: dict[str, Any] | None) -> None:
    """Copy build-time registries from ``global_memory`` onto call-scoped ``env``."""
    if env is None or not isinstance(global_memory, dict):
        return
    types = global_memory.get(KEY_AGENT_NODE_TYPES)
    if isinstance(types, dict):
        _set_env(env, _ENV_KEY_AGENT_NODE_TYPES, types)
    cursors = global_memory.get(KEY_AGENT_TRACE_CURSORS)
    if isinstance(cursors, dict):
        _set_env(env, _ENV_KEY_AGENT_TRACE_CURSORS, cursors)


def _get(env: Any, key: str) -> Any:
    if env is None:
        return None
    if hasattr(env, "get") and callable(env.get):
        try:
            return env.get(key)
        except Exception:
            pass
    return getattr(env, key, None)


def _set_env(env: Any, key: str, value: Any) -> None:
    if env is None:
        return
    if hasattr(env, "__setitem__"):
        env[key] = value
    else:
        setattr(env, key, value)


def _node_types_registry(env: Any | None, global_memory: dict[str, Any] | None) -> dict[str, str]:
    if isinstance(global_memory, dict):
        raw = global_memory.get(KEY_AGENT_NODE_TYPES)
        if isinstance(raw, dict):
            return {str(k): str(v) for k, v in raw.items() if k and v}
    raw_env = _get(env, _ENV_KEY_AGENT_NODE_TYPES)
    if isinstance(raw_env, dict):
        return {str(k): str(v) for k, v in raw_env.items() if k and v}
    return {}


def _cursors_registry(env: Any | None, global_memory: dict[str, Any] | None) -> dict[str, dict[str, str]]:
    if isinstance(global_memory, dict):
        raw = global_memory.get(KEY_AGENT_TRACE_CURSORS)
        if isinstance(raw, dict):
            return {str(k): dict(v) for k, v in raw.items() if isinstance(v, dict) and k}
    raw_env = _get(env, _ENV_KEY_AGENT_TRACE_CURSORS)
    if isinstance(raw_env, dict):
        return {str(k): dict(v) for k, v in raw_env.items() if isinstance(v, dict) and k}
    return {}


def _agent_name_from_env(env: Any | None) -> str:
    for key in (
        "_bt_turn_receiving_agent_name",
        "_langfuse_turn_receiving_agent_name",
        "_bt_current_agent_name",
        "_langfuse_current_agent_name",
    ):
        val = _get(env, key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def resolve_node_type(
    agent_name: str | None,
    *,
    env: Any | None = None,
    global_memory: dict[str, Any] | None = None,
) -> str:
    """Return ``node_type`` for *agent_name* (module ``module_type`` or ``connector``)."""
    an = (agent_name or "").strip()
    if not an:
        an = _agent_name_from_env(env)
    if not an:
        return ""
    reg = _node_types_registry(env, global_memory)
    return (reg.get(an) or "").strip()


def enrich_io_dict(
    payload: Any,
    *,
    env: Any | None = None,
    global_memory: dict[str, Any] | None = None,
    agent_name: str | None = None,
) -> Any:
    """Add ``node_type`` to a trace/span input or output dict when missing."""
    if not isinstance(payload, dict):
        return payload
    out = dict(payload)
    if "node_type" in out and (out.get("node_type") or "").strip():
        return out
    gm = global_memory
    if gm is None and isinstance(out.get("global_memory"), dict):
        gm = out["global_memory"]
    an = (out.get("agent_name") or agent_name or _agent_name_from_env(env) or "").strip()
    nt = resolve_node_type(an, env=env, global_memory=gm)
    if nt:
        out["node_type"] = nt
    return out


def enrich_global_memory_for_trace(
    global_memory: dict[str, Any] | None,
    agent_name: str | None,
    *,
    env: Any | None = None,
) -> dict[str, Any]:
    """Ensure ``current_node_id`` / ``current_question_id`` are set for the first trace."""
    gm = dict(global_memory) if isinstance(global_memory, dict) else {}
    if (gm.get(KEY_CURRENT_NODE_ID) or "").strip():
        return gm
    an = (agent_name or "").strip()
    if not an:
        return gm
    cursors = _cursors_registry(env, gm)
    cursor = cursors.get(an)
    if not cursor:
        return gm
    nid = (cursor.get("node_id") or "").strip()
    if not nid:
        return gm
    gm[KEY_CURRENT_NODE_ID] = nid
    qid = (cursor.get("question_id") or "").strip()
    gm[KEY_CURRENT_QUESTION_ID] = qid or None
    return gm
