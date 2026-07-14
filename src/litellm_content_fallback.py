"""
LiteLLM content-policy violations (e.g. jailbreak / safety filters).

When providers raise ``ContentPolicyViolationError``, the Line ``LlmAgent`` stream
otherwise propagates the exception and the call can end. Cartesia's recommended
pattern is to handle this in an agent wrapper and yield ``AgentSendText`` with a
fixed safe line (see https://docs.cartesia.ai/line/sdk/patterns — Guardrails).

Environment:
  CONTENT_POLICY_FALLBACK_MESSAGE — if set, always spoken on content-policy errors (skips Retry_Tool LLM).
  CONTENT_POLICY_FALLBACK_USE_RETRY_LLM — set to 0/false/no/off to skip Tools/Retry_Tool (injection) and use the default line only.
  Default spoken line when Retry_Tool is unavailable: "Please stick to the current question!".
"""

from __future__ import annotations

import os

_DEFAULT_FALLBACK = "Please stick to the current question!"


def get_content_policy_fallback_message() -> str:
    """User-visible / spoken line when the LLM refuses for content policy."""
    raw = (os.getenv("CONTENT_POLICY_FALLBACK_MESSAGE") or "").strip()
    return raw if raw else _DEFAULT_FALLBACK


def is_content_policy_violation(exc: BaseException) -> bool:
    """True if ``exc`` is LiteLLM's content policy violation (or a close match)."""
    try:
        from litellm.exceptions import ContentPolicyViolationError

        if isinstance(exc, ContentPolicyViolationError):
            return True
    except ImportError:
        pass
    name = type(exc).__name__
    if "ContentPolicy" in name or name == "ContentPolicyViolationError":
        return True
    low = str(exc).lower()
    return "content_policy" in low and "violation" in low
