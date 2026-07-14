"""
Opt-in / opt-out flags for dual observability backends.

``BRAINTRUST_TRACING`` and ``LANGFUSE_TRACING`` accept common truthy/falsey strings.
When unset, both backends are enabled (if their API keys / client init succeed).
Set to ``false`` to disable one platform while keeping the other.
"""

from __future__ import annotations

import os

_TRUTHY = frozenset({"1", "true", "yes", "on", "enabled"})
_FALSEY = frozenset({"0", "false", "no", "off", "disabled"})


def tracing_flag_enabled(env_var: str, *, default: bool = True) -> bool:
    """Return whether tracing for *env_var* is enabled."""
    raw = os.getenv(env_var)
    if raw is None:
        return default
    v = str(raw).strip().lower()
    if not v:
        return default
    if v in _FALSEY:
        return False
    if v in _TRUTHY:
        return True
    return default


def braintrust_tracing_enabled() -> bool:
    return tracing_flag_enabled("BRAINTRUST_TRACING", default=True)


def langfuse_tracing_enabled() -> bool:
    return tracing_flag_enabled("LANGFUSE_TRACING", default=True)
