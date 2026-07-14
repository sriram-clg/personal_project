"""
Append LlmAgent LiteLLM stream usage (tokens, cost, model) to a JSON file for manual debugging.

Enable for Chat Simulator / local runs:

  LLM_AGENT_USAGE_JSON=1
  # or
  LLM_AGENT_USAGE_JSON=/path/to/llm_agent_litellm_usage.json

Default path (when set to 1/true/yes): ``<repo>/logs/llm_agent_litellm_usage.json``
"""

from __future__ import annotations

import json
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_FILE_LOCK = threading.Lock()
_DEFAULT_REL = Path("logs") / "llm_agent_litellm_usage.json"
_REPO_ROOT = Path(__file__).resolve().parents[2]


def llm_agent_usage_json_path() -> Path | None:
    """Resolved output path when logging is enabled, else ``None``."""
    raw = os.getenv("LLM_AGENT_USAGE_JSON", "").strip()
    if not raw:
        return None
    if raw.lower() in ("1", "true", "yes", "on"):
        return _REPO_ROOT / _DEFAULT_REL
    return Path(raw).expanduser()


def is_llm_agent_usage_json_enabled() -> bool:
    return llm_agent_usage_json_path() is not None


def _usage_raw_from_chunk(chunk: Any) -> dict[str, Any]:
    usage = getattr(chunk, "usage", None)
    if usage is None and isinstance(chunk, dict):
        usage = chunk.get("usage")
    if usage is None:
        return {}
    out: dict[str, Any] = {}
    for name in ("prompt_tokens", "completion_tokens", "total_tokens", "cost"):
        v = getattr(usage, name, None)
        if v is None and isinstance(usage, dict):
            v = usage.get(name)
        if v is not None:
            out[name] = v
    return out


def _finish_reason_from_chunk(chunk: Any) -> str | None:
    choices = getattr(chunk, "choices", None)
    if not choices and isinstance(chunk, dict):
        choices = chunk.get("choices")
    if not choices:
        return None
    first = choices[0]
    fr = getattr(first, "finish_reason", None)
    if fr is None and isinstance(first, dict):
        fr = first.get("finish_reason")
    return str(fr) if fr else None


def _llm_kwargs_from_stream(stream: Any) -> dict[str, Any] | None:
    cur: Any = stream
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        kw = getattr(cur, "_llm_kwargs_for_log", None)
        if isinstance(kw, dict) and kw:
            return dict(kw)
        cur = getattr(cur, "_inner", None)
    return None


def _session_id_from_env(env: Any) -> str | None:
    if env is None:
        return None
    try:
        sid = env.get("session_id") if hasattr(env, "get") else getattr(env, "session_id", None)
        return str(sid) if sid else None
    except Exception:
        return None


def _read_records_file(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError):
        return []
    if isinstance(data, list):
        return [r for r in data if isinstance(r, dict)]
    if isinstance(data, dict):
        recs = data.get("records")
        if isinstance(recs, list):
            return [r for r in recs if isinstance(r, dict)]
    return []


def _write_records_file(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": 1,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "records": records,
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=str)
        f.write("\n")
    tmp.replace(path)


def append_llm_agent_usage_record(
    *,
    agent: Any,
    env: Any,
    stream: Any,
    last_chunk: Any | None,
    usage: dict[str, Any] | None,
    stream_duration_ms: float | None,
) -> None:
    """Append one LlmAgent ``_llm.chat()`` stream record (no-op when env unset)."""
    path = llm_agent_usage_json_path()
    if path is None:
        return
    from src.logging.langfuse_tracing import _ENV_KEY_AGENT_ACCUMULATED_USAGE
    from src.logging.litellm_call_log import summarize_litellm_kwargs

    accumulated: dict[str, Any] | None = None
    if env is not None:
        try:
            raw = (
                env.get(_ENV_KEY_AGENT_ACCUMULATED_USAGE)
                if hasattr(env, "get")
                else getattr(env, _ENV_KEY_AGENT_ACCUMULATED_USAGE, None)
            )
            if isinstance(raw, dict) and raw:
                accumulated = dict(raw)
        except Exception:
            pass

    llm_kw = _llm_kwargs_from_stream(stream)
    record: dict[str, Any] = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "ts_unix": time.time(),
        "session_id": _session_id_from_env(env),
        "agent_name": getattr(agent, "_langfuse_agent_name", None) or getattr(agent, "name", None),
        "stream_duration_ms": stream_duration_ms,
        "finish_reason": _finish_reason_from_chunk(last_chunk) if last_chunk is not None else None,
        "litellm_request": summarize_litellm_kwargs(llm_kw) if llm_kw else None,
        "usage": usage,
        "usage_raw": _usage_raw_from_chunk(last_chunk) if last_chunk is not None else None,
        "accumulated_turn_usage": accumulated,
    }
    with _FILE_LOCK:
        try:
            records = _read_records_file(path)
            records.append(record)
            _write_records_file(path, records)
        except Exception:
            pass
