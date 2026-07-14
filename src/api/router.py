"""
FastAPI router — config endpoints for FlowForge integration.

POST   /api/config/load   — receive config JSON from FlowForge, validate, store in memory
GET    /api/config/status  — return status of currently loaded config
DELETE /api/config         — clear loaded config, revert to file fallback
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse

from src.api import config_store
from src.api.transform import flowforge_to_cartetia
from src.frontend_errors import build_frontend_error_metadata

router = APIRouter(prefix="/api/config", tags=["config"])

REQUIRED_KEYS = {"flow_id", "nodes", "edges", "start_node", "end_node"}


def _validate_config(data: dict[str, Any]) -> list[str]:
    """Return a list of validation error strings. Empty list = valid."""
    errors = []
    missing = REQUIRED_KEYS - set(data.keys())
    if missing:
        errors.append(f"Missing required fields: {', '.join(sorted(missing))}")
    if not isinstance(data.get("nodes"), dict) or not data["nodes"]:
        errors.append("'nodes' must be a non-empty object")
    if not isinstance(data.get("edges"), list):
        errors.append("'edges' must be an array")
    start = data.get("start_node")
    if start and start not in data.get("nodes", {}):
        errors.append(f"start_node '{start}' not found in nodes")
    return errors


@router.post("/load")
async def load_config(request: Request) -> JSONResponse:
    """
    Accept a flow config JSON from FlowForge.
    Validates, writes to a temp file, and stores in the config store.
    The agent will use this config for all subsequent calls until cleared or replaced.
    """
    try:
        raw: dict[str, Any] = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Request body must be valid JSON")

    # Detect FlowForge format and transform to Cartetia format.
    # A FlowForge config uses from_node/to_node on edges (Cartetia uses from/to).
    # If any edge has from_node, the config came from FlowForge and needs transforming.
    edges = raw.get("edges") or []
    is_flowforge_format = any("from_node" in e for e in edges)
    if is_flowforge_format:
        try:
            raw = flowforge_to_cartetia(raw)
        except ValueError as e:
            fe = build_frontend_error_metadata(422, "config", "flow_config_validation_failed")
            raise HTTPException(
                status_code=422,
                detail={
                    "message": "Config transform failed",
                    "errors": [str(e)],
                    "frontend_error": fe,
                },
            )

    errors = _validate_config(raw)
    if errors:
        fe = build_frontend_error_metadata(422, "config", "flow_config_validation_failed")
        raise HTTPException(
            status_code=422,
            detail={
                "message": "Config validation failed",
                "errors": errors,
                "frontend_error": fe,
            },
        )

    tmp = tempfile.NamedTemporaryFile(
        mode="w",
        suffix=".json",
        prefix="cartetia_config_",
        delete=False,
        encoding="utf-8",
    )
    json.dump(raw, tmp, ensure_ascii=False, indent=2)
    tmp.close()
    tmp_path = Path(tmp.name)

    config_store.set_config(raw, tmp_path)

    status = config_store.get_status()
    return JSONResponse(
        status_code=200,
        content={
            "success": True,
            "message": f"Config loaded: {status['flow_id']} v{status['version']}",
            **status,
        },
    )


@router.get("/status")
async def get_status() -> JSONResponse:
    """Return the status of the currently loaded config."""
    return JSONResponse(content=config_store.get_status())


@router.get("/config")
async def get_config() -> JSONResponse:
    """Return the currently loaded flow config JSON (for Aria). 404 if none loaded."""
    raw = config_store.get_config_raw()
    if raw is None:
        raise HTTPException(status_code=404, detail="No config loaded")
    return JSONResponse(content=raw)


@router.delete("")
async def clear_config() -> JSONResponse:
    """Clear the in-memory config. Cartetia will revert to its file fallback."""
    config_store.clear()
    return JSONResponse(content={"success": True, "message": "Config cleared. Using file fallback."})
