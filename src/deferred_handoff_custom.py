"""
Schedule ``AgentSendCustom`` (``type: agent_handoff``) so the frontend switches after TTS,
without blocking the handoff tool's ``CallStarted`` / next-agent speech.

The call-scoped env (``SessionTracingWrapper``'s ``pe``) holds an ``asyncio.Queue``.
``main._SessionTracingWrapper`` drains ready items while forwarding agent output.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from typing import Any, AsyncIterator

from line.events import AgentSendCustom

logger = logging.getLogger(__name__)

ENV_KEY_QUEUE = "_deferred_agent_handoff_custom_queue"
ENV_KEY_PENDING = "_deferred_agent_handoff_pending"


def deferred_handoff_frontend_delay_sec() -> float:
    raw = (os.getenv("ACK_HANDOFF_FRONTEND_DELAY_SEC") or "4").strip()
    try:
        return max(0.0, float(raw))
    except ValueError:
        return 4.0


def _env_get(env: Any, key: str, default: Any = None) -> Any:
    if hasattr(env, "get"):
        return env.get(key, default)
    return getattr(env, key, default)


def _env_set(env: Any, key: str, value: Any) -> None:
    if hasattr(env, "__setitem__"):
        env[key] = value
    else:
        setattr(env, key, value)


def _handoff_queue(env: Any) -> asyncio.Queue[Any]:
    q = _env_get(env, ENV_KEY_QUEUE)
    if q is None:
        q = asyncio.Queue()
        _env_set(env, ENV_KEY_QUEUE, q)
    return q


def pending_deferred_handoff_customs(env: Any) -> int:
    """Number of handoff customs still waiting to be enqueued (sleep in progress)."""
    return int(_env_get(resolve_call_scoped_env(env), ENV_KEY_PENDING, 0) or 0)


def _pending_count(env: Any) -> int:
    return pending_deferred_handoff_customs(env)


def _incr_pending(env: Any) -> None:
    _env_set(env, ENV_KEY_PENDING, _pending_count(env) + 1)


def _decr_pending(env: Any) -> None:
    _env_set(env, ENV_KEY_PENDING, max(0, _pending_count(env) - 1))


def resolve_call_scoped_env(env: Any) -> Any:
    """Prefer Langfuse / call-scoped env when the tool only sees a TurnEnv shell."""
    if env is None:
        return env
    nested = _env_get(env, "_langfuse_env")
    if nested is not None:
        return nested
    return env


def schedule_deferred_agent_handoff_custom(
    env: Any,
    metadata: dict[str, Any],
    *,
    delay_sec: float | None = None,
) -> None:
    """
    Enqueue ``AgentSendCustom(metadata=...)`` after ``delay_sec`` (default 4s).
    Does not block the caller; ``main`` drains the queue while forwarding agent output.
    """
    if metadata.get("type") != "agent_handoff":
        return
    call_env = resolve_call_scoped_env(env)
    if call_env is None:
        logger.warning("schedule_deferred_agent_handoff_custom: no env; dropping handoff custom")
        return
    delay = deferred_handoff_frontend_delay_sec() if delay_sec is None else max(0.0, delay_sec)
    _incr_pending(call_env)

    async def _run() -> None:
        try:
            if delay > 0:
                await asyncio.sleep(delay)
            await _handoff_queue(call_env).put(AgentSendCustom(metadata=metadata))
        except Exception:
            logger.exception("deferred agent_handoff custom failed")
        finally:
            _decr_pending(call_env)

    asyncio.create_task(_run())


def drain_deferred_agent_handoff_customs_nowait(env: Any) -> list[Any]:
    """Return all handoff customs currently ready (non-blocking)."""
    call_env = resolve_call_scoped_env(env)
    if call_env is None:
        return []
    q = _handoff_queue(call_env)
    out: list[Any] = []
    while True:
        try:
            out.append(q.get_nowait())
        except asyncio.QueueEmpty:
            break
    return out


async def flush_deferred_agent_handoff_customs(
    env: Any,
    *,
    max_wait_sec: float = 6.0,
) -> AsyncIterator[Any]:
    """Yield deferred customs until the queue is empty and no pending schedules remain."""
    call_env = resolve_call_scoped_env(env)
    if call_env is None:
        return
    deadline = time.monotonic() + max_wait_sec
    while time.monotonic() < deadline:
        for item in drain_deferred_agent_handoff_customs_nowait(call_env):
            yield item
        if _pending_count(call_env) == 0 and _handoff_queue(call_env).empty():
            break
        await asyncio.sleep(0.05)
