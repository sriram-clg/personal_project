"""
Session management endpoints for Aria debug console integration.

Aria expects a REST API with:
  POST /sessions/start        — create a debug session
  POST /sessions/{id}/end     — end a session
  POST /sessions/{id}/respond — send text response
  POST /sessions/{id}/debug/* — debug controls (skip, force-edge, inject-score)
  GET  /health                — health check

Plus a WebSocket at:
  WS /sessions/{id}/ws-log    — real-time log event stream for Aria's debug UI

The actual voice interaction runs over the Cartesia Line SDK WebSocket.
These endpoints provide the REST + WS layer Aria needs to manage sessions and
display the debug UI.
"""

from __future__ import annotations

import asyncio
import json
import tempfile
import uuid
import datetime
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse

from src.api import config_store
from src.api.transform import flowforge_to_cartetia

router = APIRouter()

_sessions: dict[str, dict[str, Any]] = {}
_session_websockets: dict[str, list[WebSocket]] = {}


def _make_event(
    session_id: str,
    event_type: str,
    payload: dict[str, Any],
    *,
    node_id: str | None = None,
    question_id: str | None = None,
    level: str = "info",
    source: str = "cartetia",
) -> str:
    """Build a JSON log event string matching Aria's LogEvent interface."""
    event: dict[str, Any] = {
        "timestamp": datetime.datetime.utcnow().isoformat() + "Z",
        "level": level,
        "source": source,
        "event_type": event_type,
        "payload": payload,
        "session_id": session_id,
    }
    if node_id:
        event["node_id"] = node_id
    if question_id:
        event["question_id"] = question_id
    return json.dumps(event)


async def _broadcast(session_id: str, message: str) -> None:
    """Send a message to all WebSocket clients subscribed to a session."""
    clients = _session_websockets.get(session_id, [])
    for ws in clients[:]:
        try:
            await ws.send_text(message)
        except Exception:
            clients.remove(ws)


def _build_initial_events(session_id: str) -> list[str]:
    """
    Build the initial log events to send when a client connects.
    Uses the currently loaded config to determine the start node
    and its first question or script.
    """
    events: list[str] = []
    raw = config_store.get_config_raw()
    if not raw:
        return events

    events.append(_make_event(session_id, "session_started", {
        "flow_id": raw.get("flow_id", ""),
        "version": raw.get("version", ""),
    }))

    start_node_id = raw.get("start_node", "")
    if isinstance(start_node_id, dict):
        start_node_id = start_node_id.get("node_id", "")

    nodes = raw.get("nodes") or {}
    start_node = nodes.get(start_node_id) if start_node_id else None
    if not start_node:
        return events

    node_type = start_node.get("type", "")
    if node_type == "connector":
        script = (start_node.get("delivery") or {}).get("content", "")
        if not script:
            script = start_node.get("script", "")
        if script:
            events.append(_make_event(
                session_id, "question_asked",
                {"question_text": script},
                node_id=start_node_id,
            ))
    else:
        questions = start_node.get("config", {}).get("questions") or start_node.get("questions") or {}
        if questions:
            first_qid = next(iter(questions))
            q = questions[first_qid]
            q_text = q.get("question_text", "") or (q.get("content") or {}).get("question_text", "")
            if q_text:
                events.append(_make_event(
                    session_id, "question_asked",
                    {"question_text": q_text},
                    node_id=start_node_id,
                    question_id=first_qid,
                ))

    return events


@router.get("/health")
async def health() -> JSONResponse:
    return JSONResponse(content={"status": "ok", "timestamp": datetime.datetime.utcnow().isoformat() + "Z"})


@router.post("/sessions/start")
async def start_session(request: Request) -> JSONResponse:
    """
    Create a debug session. Aria sends { config, meta }.
    Returns session_id and ws_log_url for the log stream WebSocket.
    """
    body = await request.json()
    raw_config = body.get("config")
    meta = body.get("meta", {})

    if raw_config:
        edges = raw_config.get("edges") or []
        is_flowforge = any("from_node" in e for e in edges)
        if is_flowforge:
            raw_config = flowforge_to_cartetia(raw_config)

        tmp = tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", prefix="cartetia_session_",
            delete=False, encoding="utf-8",
        )
        json.dump(raw_config, tmp, ensure_ascii=False, indent=2)
        tmp.close()
        config_store.set_config(raw_config, Path(tmp.name))

    session_id = str(uuid.uuid4())
    _sessions[session_id] = {
        "status": "live",
        "flow_id": meta.get("flow_id") or (raw_config or {}).get("flow_id", ""),
        "started_at": datetime.datetime.utcnow().isoformat() + "Z",
        "config": raw_config,
    }

    ws_log_url = f"/ws/cartetia/sessions/{session_id}/ws-log"

    return JSONResponse(content={
        "session_id": session_id,
        "status": "live",
        "ws_log_url": ws_log_url,
    })


@router.websocket("/sessions/{session_id}/ws-log")
async def session_ws_log(websocket: WebSocket, session_id: str):
    """
    WebSocket endpoint for streaming log events to Aria's debug console.
    On connect, sends initial events (session_started + first question).
    Keeps the connection alive with periodic pings.
    """
    # #region agent log
    import json as _json_log
    _log_path = "/disk2/animesh/nextgen/.cursor/debug-b2834d.log"
    with open(_log_path, "a") as _f:
        _f.write(_json_log.dumps({"sessionId":"b2834d","location":"sessions.py:ws_connect","message":"WebSocket connect","data":{"session_id":session_id},"timestamp":datetime.datetime.utcnow().isoformat()}) + "\n")
    # #endregion
    await websocket.accept()

    if session_id not in _session_websockets:
        _session_websockets[session_id] = []
    _session_websockets[session_id].append(websocket)

    try:
        initial_events = _build_initial_events(session_id)
        # #region agent log
        with open(_log_path, "a") as _f:
            _f.write(_json_log.dumps({"sessionId":"b2834d","location":"sessions.py:ws_events","message":"Sending initial events","data":{"session_id":session_id,"num_events":len(initial_events),"event_types":[_json_log.loads(e).get("event_type","?") for e in initial_events],"config_raw_exists":config_store.get_config_raw() is not None,"start_node":str((config_store.get_config_raw() or {}).get("start_node","NONE"))[:100]},"timestamp":datetime.datetime.utcnow().isoformat()}) + "\n")
        # #endregion
        for evt in initial_events:
            await websocket.send_text(evt)
            await asyncio.sleep(0.1)

        while True:
            try:
                data = await asyncio.wait_for(websocket.receive_text(), timeout=30.0)
            except asyncio.TimeoutError:
                await websocket.send_text(json.dumps({"type": "ping"}))
                continue
    except WebSocketDisconnect:
        pass
    except Exception:
        pass
    finally:
        clients = _session_websockets.get(session_id, [])
        if websocket in clients:
            clients.remove(websocket)


@router.post("/sessions/{session_id}/end")
async def end_session(session_id: str) -> JSONResponse:
    if session_id in _sessions:
        _sessions[session_id]["status"] = "ended"
    await _broadcast(session_id, _make_event(session_id, "session_ended", {}))
    return JSONResponse(content={"session_id": session_id, "status": "ended"})


@router.post("/sessions/{session_id}/respond")
async def respond(session_id: str, request: Request) -> JSONResponse:
    body = await request.json()
    text = body.get("text", "")
    await _broadcast(session_id, _make_event(
        session_id, "response_received",
        {"raw_text": text, "latency_ms": 0},
    ))
    return JSONResponse(content={"session_id": session_id, "status": "ok"})


@router.post("/sessions/{session_id}/debug/skip")
async def debug_skip(session_id: str) -> JSONResponse:
    return JSONResponse(content={"session_id": session_id, "action": "skip", "status": "ok"})


@router.post("/sessions/{session_id}/debug/force-edge")
async def debug_force_edge(session_id: str, request: Request) -> JSONResponse:
    body = await request.json()
    return JSONResponse(content={
        "session_id": session_id,
        "action": "force-edge",
        "edge_label": body.get("edge_label"),
        "status": "ok",
    })


@router.post("/sessions/{session_id}/debug/inject-score")
async def debug_inject_score(session_id: str, request: Request) -> JSONResponse:
    body = await request.json()
    return JSONResponse(content={
        "session_id": session_id,
        "action": "inject-score",
        "score": body.get("score"),
        "status": "ok",
    })
