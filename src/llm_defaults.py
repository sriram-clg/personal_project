"""Shared defaults for Line ``LlmAgent`` and other LiteLLM OpenAI-routed calls."""

from __future__ import annotations

import os

# Plain model id (no ``openai/`` prefix); normalized via :func:`litellm_openai_model`.
DEFAULT_LLM_MODEL = "gpt-5.4-mini"


def litellm_openai_model(val: str | None) -> str | None:
    """Strip optional outer quotes and ensure ``openai/`` prefix for LiteLLM."""
    if val is None:
        return None
    s = str(val).strip()
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        s = s[1:-1].strip()
    if not s:
        return None
    return s if s.startswith("openai/") else f"openai/{s}"


def resolve_main_llm_model(explicit: str | None = None) -> str:
    """Resolve the main interview ``LlmAgent`` model (env override, else :data:`DEFAULT_LLM_MODEL`)."""
    resolved = litellm_openai_model(explicit) or litellm_openai_model(os.getenv("OPENAI_MODEL"))
    if resolved:
        return resolved
    default = litellm_openai_model(DEFAULT_LLM_MODEL)
    assert default is not None
    return default
