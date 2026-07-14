"""
DurationAwareAgent: wrapper that records UserTurnStarted/UserTurnEnded to compute
how long the user spoke, sets duration in env for downstream agents, and forwards
all events. Run filter includes AgentTurnEnded if missing so the wrapper sees it.
UserTurnStarted is cancel-only at the app level (not run_filter).

On ``AgentTurnEnded`` (harness: agent audio turn finished), yields
``LogMetric(name="agentstoppedspeaking", ...)`` when the Line SDK provides it.

Fallback: If UserTurnStarted is not delivered (e.g. SDK only uses it for cancel),
we use the last AgentTurnEnded time so duration = time since agent finished.
That approximates user speak duration when the user starts speaking right after
the agent; otherwise it may overestimate (pause before speaking) and we may
not trigger min_duration. We also try event.duration_sec / event.duration if set.
"""

from __future__ import annotations

import time
from typing import Any, AsyncIterator

from line.events import (
    AgentSendCustom,
    AgentTurnEnded,
    UserTurnEnded,
    UserTurnStarted,
)
try:
    from line.events import LogMetric
except ImportError:
    LogMetric = None  # type: ignore[misc, assignment]


def _get_duration_from_event(event: Any) -> float | None:
    """Try to read duration from the event if the SDK provides it."""
    for attr in ("duration_sec", "duration", "speech_duration_sec"):
        val = getattr(event, attr, None)
        if val is not None:
            try:
                f = float(val)
                if f >= 0:
                    return f
            except (TypeError, ValueError):
                pass
    return None


class DurationAwareAgent:
    """
    Wraps the root agent. On UserTurnStarted records time; on UserTurnEnded
    computes duration, sets env["last_user_speak_duration_sec"] and
    env["last_user_speak_duration_context"], then delegates to inner.
    """

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self._turn_start_time: float | None = None
        self._agent_turn_ended_time: float | None = None  # fallback when UserTurnStarted not received
        # Forward run_filter from inner so SDK routes same events; add AgentTurnEnded if missing
        inner_filter = list(getattr(inner, "run_filter", []))
        prefix: list[type] = []
        if AgentTurnEnded not in inner_filter:
            prefix.append(AgentTurnEnded)
        self.run_filter = prefix + inner_filter
        self.cancel_filter = getattr(inner, "cancel_filter", [])

    async def process(self, env: Any, event: Any) -> AsyncIterator[Any]:
        if isinstance(event, UserTurnStarted):
            self._turn_start_time = time.time()
            if LogMetric is not None:
                yield LogMetric(name="userstartedspeaking", value=float(time.time()))
            yield AgentSendCustom(
                metadata={"type": "agent_state", "state": "listening"}
            )
        elif isinstance(event, AgentTurnEnded):
            self._agent_turn_ended_time = time.time()
            if LogMetric is not None:
                yield LogMetric(name="agentstoppedspeaking", value=float(time.time()))

        if isinstance(event, UserTurnEnded):
            if LogMetric is not None:
                yield LogMetric(name="userstoppedspeaking", value=float(time.time()))
            yield AgentSendCustom(
                metadata={"type": "agent_state", "state": "thinking"}
            )
            duration: float | None = None
            if self._turn_start_time is not None:
                duration = time.time() - self._turn_start_time
                self._turn_start_time = None
            if duration is None:
                duration = _get_duration_from_event(event)
            if duration is None and self._agent_turn_ended_time is not None:
                # Fallback: time since agent finished (approximates user speak duration)
                duration = time.time() - self._agent_turn_ended_time
                self._agent_turn_ended_time = None
            if duration is not None:
                if hasattr(env, "__setitem__"):
                    env["last_user_speak_duration_sec"] = duration
                    env["last_user_speak_duration_context"] = (
                        f"The user spoke for approximately {duration:.1f} seconds."
                    )
                else:
                    setattr(env, "last_user_speak_duration_sec", duration)
                    setattr(
                        env,
                        "last_user_speak_duration_context",
                        f"The user spoke for approximately {duration:.1f} seconds.",
                    )

        async for output in self._inner.process(env, event):
            yield output
