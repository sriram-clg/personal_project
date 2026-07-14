"""
In-memory store for the active flow config received from FlowForge.
Thread-safe via a simple lock. Falls back to None if no config has been loaded via API.
"""

from __future__ import annotations

import datetime
import threading
from pathlib import Path
from typing import Any

_lock = threading.Lock()
_active_config_path: Path | None = None
_active_config_raw: dict[str, Any] | None = None
_active_config_meta: dict[str, str] = {}


def set_config(raw: dict[str, Any], temp_path: Path) -> None:
    """Store a newly received config and the temp file path it was written to."""
    global _active_config_path, _active_config_raw, _active_config_meta
    with _lock:
        _active_config_path = temp_path
        _active_config_raw = raw
        _active_config_meta = {
            "flow_id": raw.get("flow_id", "unknown"),
            "version": raw.get("version", "unknown"),
            "loaded_at": datetime.datetime.utcnow().isoformat() + "Z",
        }


def get_config_path() -> Path | None:
    """Return the temp file path for the currently loaded config, or None."""
    with _lock:
        return _active_config_path


def get_config_raw() -> dict[str, Any] | None:
    """Return the currently loaded config JSON, or None if none loaded."""
    with _lock:
        return _active_config_raw


def get_status() -> dict[str, Any]:
    """Return metadata about the currently loaded config."""
    with _lock:
        if _active_config_path is None:
            return {"status": "no_config_loaded"}
        return {
            "status": "ready",
            **_active_config_meta,
            "config_path": str(_active_config_path),
        }


def clear() -> None:
    """Clear the active config (revert to file fallback)."""
    global _active_config_path, _active_config_raw, _active_config_meta
    with _lock:
        _active_config_path = None
        _active_config_raw = None
        _active_config_meta = {}
