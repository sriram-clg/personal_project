"""
User turn text extraction for UserTurnEnded events.

Cartesia may emit UserTurnEnded after a short pause, then UserTurnStarted and more
speech. In that case ``UserTurnEnded.content`` only includes text since the last
``UserTurnStarted``; earlier ``UserTextSent`` entries remain in ``event.history``.
MongoDB-style logs show every fragment; Langfuse and guards must use the same
cumulative string so traces match the full user response.
"""

from __future__ import annotations

from typing import Any


def get_cumulative_user_text_from_turn_event(event: Any) -> str:
    """
    Return all user speech (and DTMF) since the agent last finished a turn, then this turn's content.

    Uses the last ``AgentTurnEnded`` in ``event.history`` as the primary boundary; if none,
    falls back to the last ``AgentTextSent``, then the last ``UserTurnStarted`` (text chat).
    """
    from line.events import (
        AgentTextSent,
        AgentTurnEnded,
        UserDtmfSent,
        UserTextSent,
        UserTurnEnded,
        UserTurnStarted,
    )

    hist = list(getattr(event, "history", None) or [])
    if hist and isinstance(hist[-1], UserTurnEnded):
        if getattr(hist[-1], "event_id", None) == getattr(event, "event_id", None):
            hist = hist[:-1]

    boundary = -1
    for i, ev in enumerate(hist):
        if isinstance(ev, AgentTurnEnded):
            boundary = i
    if boundary < 0:
        for i, ev in enumerate(hist):
            if isinstance(ev, AgentTextSent):
                boundary = i
    # Text chat / HTTP harness often has no AgentTurnEnded or AgentTextSent in history;
    # scope to the current user turn via the last UserTurnStarted (voice uses AgentTurnEnded above).
    if boundary < 0:
        for i, ev in enumerate(hist):
            if isinstance(ev, UserTurnStarted):
                boundary = i

    chunks: list[str] = []

    def _append_piece(piece: str) -> None:
        piece = piece.strip()
        if not piece:
            return
        if chunks and chunks[-1] == piece:
            return
        chunks.append(piece)

    def _append_from_content_only() -> None:
        for item in getattr(event, "content", None) or []:
            if isinstance(item, UserTextSent):
                _append_piece(getattr(item, "content", "") or "")
            elif isinstance(item, UserDtmfSent):
                _append_piece(getattr(item, "button", "") or "")

    # Text chat often has no AgentTurnEnded / AgentTextSent in history; avoid scanning the
    # full call transcript when we only have this turn's UserTurnEnded.content.
    if boundary < 0:
        _append_from_content_only()
        if chunks:
            return " ".join(chunks).strip()

    for ev in hist[boundary + 1 :]:
        if isinstance(ev, UserTextSent):
            _append_piece(getattr(ev, "content", "") or "")
        elif isinstance(ev, UserDtmfSent):
            _append_piece(getattr(ev, "button", "") or "")

    for item in getattr(event, "content", None) or []:
        if isinstance(item, UserTextSent):
            _append_piece(getattr(item, "content", "") or "")
        elif isinstance(item, UserDtmfSent):
            _append_piece(getattr(item, "button", "") or "")

    return " ".join(chunks).strip()
