"""
Server-side silence timeout: synthetic user turn so ``GuardedLlmAgent`` can run the inner
module LLM on ``silence_timeout`` (often via ``ask_retry`` when that tool exists).

The marker text is never shown to the candidate; ``GuardedLlmAgent`` strips it before the
inner ``LlmAgent`` sees the turn. ``RelevanceGatedAgent`` must still forward the
corresponding ``UserTurnEnded`` even when no partial transcripts were buffered.
"""

from __future__ import annotations

import logging
from typing import Any

from line.events import UserTextSent, UserTurnEnded

from src.user_turn_text import get_cumulative_user_text_from_turn_event

# Same namespace family as ``cartesia.litellm`` so deployments can tune level in one place.
silence_cartesia_log = logging.getLogger("cartesia.silence")


def silence_log_context(env: Any) -> str:
    """Short correlation string for log lines (session_id when present on env)."""
    if env is None:
        return "session_id=—"
    try:
        if hasattr(env, "get") and callable(getattr(env, "get", None)):
            sid = env.get("session_id")
            return f"session_id={sid!s}" if sid else "session_id=—"
        sid = getattr(env, "session_id", None)
        return f"session_id={sid!s}" if sid else "session_id=—"
    except Exception:
        return "session_id=—"

# Single-token marker for the synthetic silence user line (content + history UserTextSent).
CARTETIA_SILENCE_TIMEOUT_USER_TEXT = "__CARTETIA_NO_USER_RESPONSE__"

# Single-token marker for connector auto-handoff after intro. This is never shown to the candidate.
CONNECTOR_INTRO_AUTO_HANDOFF_USER_TEXT = "__CARTETIA_CONNECTOR_AUTO_HANDOFF__"


def is_silence_timeout_user_turn(event: Any) -> bool:
    """True when this turn is the server-injected silence marker (see :func:`build_synthetic_silence_user_turn_ended`)."""
    if not isinstance(event, UserTurnEnded):
        return False
    content = getattr(event, "content", None) or []
    if len(content) == 1 and isinstance(content[0], UserTextSent):
        if (getattr(content[0], "content", "") or "").strip() == CARTETIA_SILENCE_TIMEOUT_USER_TEXT:
            return True
    return get_cumulative_user_text_from_turn_event(event).strip() == CARTETIA_SILENCE_TIMEOUT_USER_TEXT


def build_synthetic_silence_user_turn_ended(anchor_event: Any) -> UserTurnEnded:
    """
    Build a ``UserTurnEnded`` that drives the inner ``LlmAgent`` (``ask_retry``, handoff, etc.).

    ``LlmAgent._set_input`` merges **only** ``event.history`` into chat state—not ``event.content``.
    The voice harness therefore lists ``UserTextSent`` inside ``history`` before ``UserTurnEnded``;
    we must do the same or ``_build_messages`` ends with an assistant message and the SDK skips
    generation ("conversation cannot end with assistant message").

    ``anchor_event`` is typically the ``AgentTurnEnded`` whose ``history`` is the post–agent-turn
    transcript (same as the harness passes on real user turns).
    """
    base = list(getattr(anchor_event, "history", None) or [])
    user_piece = UserTextSent(content=CARTETIA_SILENCE_TIMEOUT_USER_TEXT)
    full_history = base + [user_piece]
    content = [UserTextSent(content=CARTETIA_SILENCE_TIMEOUT_USER_TEXT)]
    try:
        return UserTurnEnded(content=content, history=full_history)
    except TypeError:
        return UserTurnEnded(content=content, history=full_history)


def build_synthetic_connector_intro_silence_user_turn_ended(anchor_event: Any) -> UserTurnEnded:
    """
    Build a ``UserTurnEnded`` used by ``AutoHandoffConnectorAgent`` to trigger a tool-based handoff
    after the connector intro finishes and the user stays silent briefly.

    Uses the same history/content pattern as :func:`build_synthetic_silence_user_turn_ended` so
    the inner ``LlmAgent`` can generate (tool call) even when the last real message was assistant text.
    """
    base = list(getattr(anchor_event, "history", None) or [])
    user_piece = UserTextSent(content=CONNECTOR_INTRO_AUTO_HANDOFF_USER_TEXT)
    full_history = base + [user_piece]
    content = [UserTextSent(content=CONNECTOR_INTRO_AUTO_HANDOFF_USER_TEXT)]
    try:
        return UserTurnEnded(content=content, history=full_history)
    except TypeError:
        return UserTurnEnded(content=content, history=full_history)


def find_guarded_llm_for_silence_handling(start: Any) -> Any | None:
    """
    Return a ``GuardedLlmAgent`` instance that is still active (not handed off), if any.

    Walks ``_inner``, ``_next_agent``, and ``_llm_agent`` to support connector / dispatch graphs.
    For ``BranchDispatchAgent``, follows the sticky ``_chosen_once`` child or ``get_resolved_agent()``
    (routing from global memory). We do **not** walk every ``_candidates`` entry: inactive branches
    still hold ``GuardedLlmAgent`` instances with ``_handed_off == False`` and would be wrong targets.
    If multiple matches are found (unusual), returns the first.
    """
    found: list[Any] = []
    visited: set[int] = set()

    def visit(agent: Any) -> None:
        if agent is None:
            return
        aid = id(agent)
        if aid in visited:
            return
        visited.add(aid)
        cls_name = getattr(agent, "__class__", type(agent)).__name__
        if cls_name == "BranchDispatchAgent":
            chosen = getattr(agent, "_chosen_once", None)
            if chosen is not None:
                visit(chosen)
            else:
                get_resolved = getattr(agent, "get_resolved_agent", None)
                if callable(get_resolved):
                    try:
                        resolved = get_resolved()
                    except Exception:
                        silence_cartesia_log.debug(
                            "silence_find_guarded branch_dispatch_get_resolved_failed %s",
                            silence_log_context(None),
                            exc_info=True,
                        )
                        resolved = None
                    else:
                        if resolved is not None:
                            visit(resolved)
        if cls_name == "GuardedLlmAgent" and not getattr(agent, "_handed_off", False):
            found.append(agent)
        for attr in ("_inner", "_next_agent", "_llm_agent"):
            visit(getattr(agent, attr, None))

    visit(start)
    return found[0] if found else None
