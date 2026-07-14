"""
Minimal agent that emits a frontend_error custom on CallStarted (for get_agent build failures).
"""

from __future__ import annotations

from typing import Any, AsyncIterator

from line.events import CallEnded, CallStarted  # type: ignore

from src.frontend_errors import yield_frontend_error


class FrontendErrorOnlyAgent:
    """Yields frontend_error on CallStarted; ends call on CallEnded."""

    def __init__(
        self,
        code: int,
        component: str,
        failure_id: str,
        *,
        severity: str | None = None,
        suggested_action: str | None = None,
    ) -> None:
        self._code = code
        self._component = component
        self._failure_id = failure_id
        self._severity = severity
        self._suggested_action = suggested_action
        self._emitted = False

    async def process(self, env: Any, event: Any) -> AsyncIterator[Any]:
        if isinstance(event, CallStarted) and not self._emitted:
            self._emitted = True
            for ev in yield_frontend_error(
                self._code,
                self._component,
                self._failure_id,
                severity=self._severity,
                suggested_action=self._suggested_action,
            ):
                yield ev
        if isinstance(event, CallEnded):
            return
        # Swallow other events until call ends
        return
