"""
LLM-based classifier for candidate input: normal (on-topic), off-topic question, or prompt injection.
Used by GuardedLlmAgent to decide whether to pass through or inject a wrapper response.
Uses the same invocation path as the app's LLM agents (litellm) with the same .env keys
(OPENAI_API_KEY, OPENAI_ENDPOINT) and a smaller model (OPENAI_GUARD_MODEL, default gpt-4o-mini).
Model name is passed as-is: no openai/ or other prefix; the endpoint receives the exact model name.

Classifier prompt objects are fetched at agent build (Langfuse) and passed in:
- Default: ``prompt_obj`` (Guardrails_classifier_prompt) — variables: current_interview_question,
  user_text, end_call_tool_available.
- Role play (when ``role_play_scenario`` is non-empty): ``roleplay_prompt_obj``
  (Guardrails_classifier_role_play) — adds ``role_play_scenario`` with the same other variables.
The guard model is expected to output the classification label directly (``normal``, ``off_topic``,
or ``injection``), not JSON. Legacy JSON ``{"classification": "..."}`` is still accepted.
This module only compiles per turn (no Langfuse fetch on the hot path).
"""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Any, Literal, TypedDict

try:
    from typing import NotRequired
except ImportError:  # Python < 3.11
    from typing_extensions import NotRequired
import os

import litellm

from src.litellm_content_fallback import is_content_policy_violation
from tools._common import compiled_to_messages, messages_to_markdown

Classification = Literal["normal", "off_topic", "injection"]

_LANGFUSE_GUARD_PROMPT_MD = "_langfuse_guard_prompt_md"


def _set_guard_prompt_md_on_env(env: Any | None, messages: list[dict[str, str]]) -> None:
    """Store compiled guard chat as markdown on env for Langfuse input_guard_generation input."""
    if env is None or not messages:
        return
    try:
        env[_LANGFUSE_GUARD_PROMPT_MD] = messages_to_markdown(messages)
    except Exception:
        pass

logger = logging.getLogger(__name__)


class ClassificationResult(TypedDict):
    """Result of the guard classifier: classification type; reason is optional (not in LLM output)."""
    classification: str
    reason: NotRequired[str]

# Default temperature for guard classifier when GUARD_TEMPERATURE env is not set.
DEFAULT_GUARD_TEMPERATURE = 0.0

# Default small model for fast guard classification (plain model name, no prefix)
DEFAULT_GUARD_MODEL = "gpt-4o-mini"

_VALID_CLASSIFICATIONS = frozenset({"normal", "off_topic", "injection"})


def _parse_guard_classification_label(raw: str) -> str:
    """Parse guard LLM output: direct label first; fall back to legacy JSON or keyword match."""
    text = (raw or "").strip()
    if not text:
        return "normal"

    # Legacy: fenced JSON
    if "```" in text:
        for fence in ("```json", "```"):
            if fence in text:
                try:
                    inner = text.split(fence, 1)[1].split("```", 1)[0].strip()
                    data = json.loads(inner)
                    if isinstance(data, dict):
                        c = (data.get("classification") or "normal").strip().lower()
                        c = re.sub(r"[\s\-]+", "_", c)
                        if c in _VALID_CLASSIFICATIONS:
                            return c
                except (json.JSONDecodeError, TypeError, IndexError, ValueError):
                    pass
                break

    # Legacy: raw JSON object
    if text.lstrip().startswith("{"):
        try:
            data = json.loads(text)
            if isinstance(data, dict):
                c = (data.get("classification") or "normal").strip().lower()
                c = re.sub(r"[\s\-]+", "_", c)
                if c in _VALID_CLASSIFICATIONS:
                    return c
        except (json.JSONDecodeError, TypeError):
            pass

    # Primary: first line as label (normalize spaces/hyphens to underscores)
    first = text.splitlines()[0].strip().strip('`"\'').lower()
    unified = re.sub(r"[\s\-]+", "_", first)
    if unified in _VALID_CLASSIFICATIONS:
        return unified
    if unified in ("offtopic",):
        return "off_topic"
    if unified in ("prompt_injection", "promptinjection"):
        return "injection"

    m = re.search(r"\b(normal|off_topic|injection)\b", text.lower())
    if m:
        return m.group(1)
    return "normal"


def _compiled_to_text(compiled: Any) -> str:
    """Turn Langfuse compiled result (string or list of messages) into a single string.
    Used for returning prompt text to Langfuse span (e.g. input_guard_prompt).
    """
    if isinstance(compiled, str):
        return compiled.strip()
    if isinstance(compiled, list):
        parts = []
        for msg in compiled:
            content = msg.get("content") or ""
            if content:
                parts.append(content)
        return "\n\n".join(parts).strip() if parts else ""
    return str(compiled).strip()


def _compile_guard_prompt(
    prompt_obj: Any,
    roleplay_prompt_obj: Any | None,
    user_text: str,
    end_call_tool_available: bool,
    current_interview_question: str,
    role_play_scenario: str | None,
) -> Any:
    """Pick role-play vs default prompt and compile with the appropriate variables."""
    rp = (role_play_scenario or "").strip()
    if rp and roleplay_prompt_obj is not None:
        return roleplay_prompt_obj.compile(
            role_play_scenario=rp,
            current_interview_question=current_interview_question or "",
            user_text=user_text or "",
            end_call_tool_available="true" if end_call_tool_available else "false",
        )
    if rp and roleplay_prompt_obj is None:
        logger.warning(
            "role_play_scenario is set but roleplay_prompt_obj is missing; using default guard prompt"
        )
    return prompt_obj.compile(
        current_interview_question=current_interview_question or "",
        user_text=user_text or "",
        end_call_tool_available="true" if end_call_tool_available else "false",
    )


def get_guard_classify_system_prompt(
    prompt_obj: Any,
    user_text: str,
    end_call_tool_available: bool,
    current_interview_question: str = "",
    role_play_scenario: str | None = None,
    roleplay_prompt_obj: Any | None = None,
) -> str:
    """Compile prompt object(s) with variables; return single string for Langfuse input_guard span."""
    compiled = _compile_guard_prompt(
        prompt_obj,
        roleplay_prompt_obj,
        user_text,
        end_call_tool_available,
        current_interview_question,
        role_play_scenario,
    )
    return _compiled_to_text(compiled)


def _build_llm_usage_from_response(
    response: Any,
    model: str,
) -> dict[str, Any]:
    """Build llm_usage dict for Langfuse (tokens/cost). Caller sets ``duration_ms`` to full classify time."""
    usage_dict: dict[str, Any] = {"model": model}
    usage = getattr(response, "usage", None)
    if usage is not None:
        usage_dict["input_tokens"] = getattr(usage, "prompt_tokens", None) or (usage.get("prompt_tokens") if isinstance(usage, dict) else None)
        usage_dict["output_tokens"] = getattr(usage, "completion_tokens", None) or (usage.get("completion_tokens") if isinstance(usage, dict) else None)
    try:
        cost = litellm.completion_cost(completion_response=response)
        if cost is not None:
            usage_dict["cost"] = float(cost)
    except Exception:
        pass
    return usage_dict


async def classify_candidate_input_llm(
    prompt_obj: Any,
    user_text: str,
    model: str,
    api_key: str,
    api_base: str | None = None,
    end_call_tool_available: bool = False,
    current_interview_question: str = "",
    role_play_scenario: str | None = None,
    roleplay_prompt_obj: Any | None = None,
    env: Any | None = None,
) -> tuple[ClassificationResult, dict[str, Any] | None]:
    """
    Classify the candidate's message using a small LLM.
    ``prompt_obj`` and optional ``roleplay_prompt_obj`` must be Langfuse prompt objects (fetched at agent build).
    When ``role_play_scenario`` is non-empty and ``roleplay_prompt_obj`` is set, uses the role-play classifier prompt.
    Returns (result, llm_usage). result has "classification" (normal | off_topic | injection); "reason" is optional.
    The model should output the label as plain text; JSON is supported only for backward compatibility.
    """
    if not (user_text and user_text.strip()):
        return ({"classification": "normal", "reason": ""}, None)

    t_classify = time.perf_counter()
    compiled = _compile_guard_prompt(
        prompt_obj,
        roleplay_prompt_obj,
        user_text.strip(),
        end_call_tool_available,
        current_interview_question or "",
        role_play_scenario,
    )
    messages = compiled_to_messages(compiled)
    if not messages:
        messages = [
            {
                "role": "system",
                "content": get_guard_classify_system_prompt(
                    prompt_obj,
                    user_text.strip(),
                    end_call_tool_available=end_call_tool_available,
                    current_interview_question=current_interview_question or "",
                    role_play_scenario=role_play_scenario,
                    roleplay_prompt_obj=roleplay_prompt_obj,
                ),
            },
        ]
    _set_guard_prompt_md_on_env(env, messages)

    try:
        temperature = float(os.getenv("GUARD_TEMPERATURE", str(DEFAULT_GUARD_TEMPERATURE)))
    except (TypeError, ValueError):
        temperature = DEFAULT_GUARD_TEMPERATURE

    try:
        response = await litellm.acompletion(
            model=model,
            messages=messages,
            api_key=api_key,
            api_base=api_base,
            temperature=temperature,
            max_tokens=5,
        )
    except Exception as e:
        if is_content_policy_violation(e):
            logger.warning(
                "Guard classifier: LiteLLM content policy violation; classifying as injection. %s",
                e,
            )
            return ({"classification": "injection", "reason": "content_policy"}, None)
        raise
    llm_usage = _build_llm_usage_from_response(response, model)
    raw = (response.choices[0].message.content or "").strip()
    classification = _parse_guard_classification_label(raw)
    llm_usage["duration_ms"] = (time.perf_counter() - t_classify) * 1000.0
    return ({"classification": classification}, llm_usage)
