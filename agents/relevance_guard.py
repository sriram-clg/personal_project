"""
LLM-based relevance classifier for partial transcript batches.

Used by RelevanceGatedAgent to decide whether a batch of UserTextSent events should
be forwarded to the wrapped agent. Prompt objects are optional so the runtime can
fall back to a built-in prompt until Langfuse prompts are defined.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from typing import Any, Literal, TypedDict

import litellm

from src.litellm_content_fallback import is_content_policy_violation
from tools._common import compiled_to_messages

logger = logging.getLogger(__name__)

Classification = Literal["relevant", "ignore"]


class RelevanceClassificationResult(TypedDict):
    classification: str


DEFAULT_RELEVANCE_MODEL = "gpt-4o-mini"
DEFAULT_RELEVANCE_TEMPERATURE = 0.0

_DEFAULT_SYSTEM_PROMPT = (
    "You classify whether partial speech transcripts are relevant to an on-screen form helper. "
    "Return JSON only: {\"classification\":\"relevant\"} or {\"classification\":\"ignore\"}. "
    "Classify as relevant only when the user is clearly asking for help, clarification, or an answer "
    "about the current form or its visible fields. Ignore unrelated filler speech, dictation into the form, "
    "small talk, acknowledgements such as okay/got it/thanks, completion statements such as done/finished, "
    "mic checks, greetings, 'are you there', role-play talk, and ambiguous content that does not mention a form field or request help."
)

_HELP_REQUEST_PATTERNS = (
    "?",
    "what",
    "which",
    "how",
    "where",
    "do i",
    "should i",
    "can i",
    "could i",
    "have to",
    "need to",
    "am i supposed to",
    "fill",
    "enter",
    "write",
    "select",
    "choose",
    "put",
    "mention",
)

_FIELD_HELP_HINTS = (
    "field",
    "form",
    "page",
    "required",
    "mandatory",
    "qualification",
    "specialization",
    "specialisation",
    "degree",
    "experience",
    "city",
    "location",
    "notice period",
    "notice",
)

_IGNORE_PATTERNS = (
    "are you there",
    "mic testing",
    "testing one two three",
    "hello hello",
    "how may i help you today",
    "how can i help you today",
    "okay",
    "ok",
    "got it",
    "thank you",
    "thanks",
    "done",
    "finished",
    "completed",
    "let's continue",
    "lets continue",
)


def _compile_relevance_prompt(
    prompt_obj: Any | None,
    batch_text: str,
    *,
    node_id: str = "",
    question_id: str = "",
    frontend_context: dict[str, Any] | None = None,
) -> Any:
    if prompt_obj is None:
        return _DEFAULT_SYSTEM_PROMPT
    try:
        return prompt_obj.compile(
            partial_transcript=batch_text or "",
            node_id=node_id or "",
            question_id=question_id or "",
            frontend_context=json.dumps(frontend_context or {}, ensure_ascii=False),
        )
    except TypeError:
        return prompt_obj.compile(partial_transcript=batch_text or "")


def get_relevance_classify_system_prompt(
    prompt_obj: Any | None,
    batch_text: str,
    *,
    node_id: str = "",
    question_id: str = "",
    frontend_context: dict[str, Any] | None = None,
) -> str:
    compiled = _compile_relevance_prompt(
        prompt_obj,
        batch_text,
        node_id=node_id,
        question_id=question_id,
        frontend_context=frontend_context,
    )
    if isinstance(compiled, str):
        return compiled.strip() or _DEFAULT_SYSTEM_PROMPT
    if isinstance(compiled, list):
        parts = []
        for msg in compiled:
            content = (msg.get("content") or "").strip()
            if content:
                parts.append(content)
        return "\n\n".join(parts).strip() or _DEFAULT_SYSTEM_PROMPT
    return _DEFAULT_SYSTEM_PROMPT


def _build_llm_usage_from_response(response: Any, model: str, llm_duration_ms: float) -> dict[str, Any]:
    usage_dict: dict[str, Any] = {"llm_duration_ms": llm_duration_ms, "model": model}
    usage = getattr(response, "usage", None)
    if usage is not None:
        usage_dict["input_tokens"] = getattr(usage, "prompt_tokens", None) or (
            usage.get("prompt_tokens") if isinstance(usage, dict) else None
        )
        usage_dict["output_tokens"] = getattr(usage, "completion_tokens", None) or (
            usage.get("completion_tokens") if isinstance(usage, dict) else None
        )
    try:
        cost = litellm.completion_cost(completion_response=response)
        if cost is not None:
            usage_dict["cost"] = float(cost)
    except Exception:
        pass
    return usage_dict

def _normalize_text(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (value or "").lower()).strip()


def _tokenize_terms(value: str) -> set[str]:
    normalized = _normalize_text(value)
    if not normalized:
        return set()
    tokens = {normalized}
    for token in normalized.split():
        if len(token) >= 3:
            tokens.add(token)
    return tokens


def _frontend_terms(frontend_context: dict[str, Any] | None) -> set[str]:
    terms: set[str] = set(_FIELD_HELP_HINTS)
    if not frontend_context:
        return terms
    fields = frontend_context.get("fields")
    if not isinstance(fields, list):
        return terms
    for field in fields:
        if not isinstance(field, dict):
            continue
        for key in ("id", "label", "help_text", "placeholder"):
            value = field.get(key)
            if isinstance(value, str):
                terms.update(_tokenize_terms(value))
        options = field.get("options")
        if isinstance(options, list):
            for option in options:
                if isinstance(option, str):
                    terms.update(_tokenize_terms(option))
    return {term for term in terms if term}


def _contains_any(text: str, patterns: tuple[str, ...] | set[str]) -> bool:
    return any(pattern in text for pattern in patterns)


def _is_obvious_ignore(text: str) -> bool:
    if text in {"hi", "hello", "hey"}:
        return True
    if _contains_any(text, _IGNORE_PATTERNS):
        return True
    return False


def _has_help_signal(text: str) -> bool:
    return _contains_any(text, _HELP_REQUEST_PATTERNS)


def _has_frontend_reference(text: str, frontend_terms: set[str]) -> bool:
    return any(len(term) > 2 and term in text for term in frontend_terms)


def _heuristic_relevance_classification(
    batch_text: str,
    frontend_context: dict[str, Any] | None = None,
) -> Classification | None:
    text = _normalize_text(batch_text)
    if not text:
        return "ignore"
    if _is_obvious_ignore(text):
        return "ignore"

    frontend_terms = _frontend_terms(frontend_context)
    has_help_signal = _has_help_signal(text)
    has_frontend_reference = _has_frontend_reference(text, frontend_terms)

    if has_help_signal and has_frontend_reference:
        return "relevant"
    if "field" in text and has_help_signal:
        return "relevant"
    if has_frontend_reference and any(word in text for word in ("fill", "enter", "write", "select", "choose", "mention")):
        return "relevant"
    return None


async def classify_partial_transcript_relevance_llm(
    prompt_obj: Any | None,
    batch_text: str,
    *,
    model: str,
    api_key: str,
    api_base: str | None = None,
    node_id: str = "",
    question_id: str = "",
    frontend_context: dict[str, Any] | None = None,
) -> tuple[RelevanceClassificationResult, dict[str, Any] | None]:
    if not (batch_text and batch_text.strip()):
        return ({"classification": "ignore"}, None)

    heuristic = _heuristic_relevance_classification(batch_text.strip(), frontend_context)
    if heuristic is not None:
        return (
            {"classification": heuristic},
            {
                "llm_duration_ms": 0.0,
                "duration_ms": 0.0,
                "model": "heuristic",
            },
        )

    t_classify = time.perf_counter()
    compiled = _compile_relevance_prompt(
        prompt_obj,
        batch_text.strip(),
        node_id=node_id,
        question_id=question_id,
        frontend_context=frontend_context,
    )
    messages = compiled_to_messages(compiled)
    if not messages:
        messages = [
            {
                "role": "system",
                "content": get_relevance_classify_system_prompt(
                    prompt_obj,
                    batch_text.strip(),
                    node_id=node_id,
                    question_id=question_id,
                    frontend_context=frontend_context,
                ),
            },
        ]

    try:
        temperature = float(os.getenv("RELEVANCE_GUARD_TEMPERATURE", str(DEFAULT_RELEVANCE_TEMPERATURE)))
    except (TypeError, ValueError):
        temperature = DEFAULT_RELEVANCE_TEMPERATURE

    try:
        response = await litellm.acompletion(
            model=model or DEFAULT_RELEVANCE_MODEL,
            messages=messages,
            api_key=api_key,
            api_base=api_base,
            temperature=temperature,
            max_tokens=20,
        )
    except Exception as e:
        if is_content_policy_violation(e):
            logger.warning(
                "Relevance classifier: LiteLLM content policy violation; using ignore. %s",
                e,
            )
            return ({"classification": "ignore"}, None)
        raise
    llm_duration_ms = (time.perf_counter() - t_classify) * 1000.0
    llm_usage = _build_llm_usage_from_response(response, model or DEFAULT_RELEVANCE_MODEL, llm_duration_ms)
    raw = (response.choices[0].message.content or "").strip()
    try:
        text = raw
        if "```json" in text:
            text = text.split("```json", 1)[1].split("```", 1)[0].strip()
        elif "```" in text:
            text = text.split("```", 1)[1].rsplit("```", 1)[0].strip()
        data = json.loads(text)
        if isinstance(data, dict):
            classification = str(data.get("classification") or "ignore").strip().lower()
            if classification not in ("relevant", "ignore"):
                classification = "ignore"
            llm_usage["duration_ms"] = llm_duration_ms
            return ({"classification": classification}, llm_usage)
    except (json.JSONDecodeError, TypeError):
        pass
    m = re.search(r"\b(relevant|ignore)\b", raw.lower())
    if m:
        llm_usage["duration_ms"] = llm_duration_ms
        return ({"classification": m.group(1)}, llm_usage)
    llm_usage["duration_ms"] = llm_duration_ms
    return ({"classification": "ignore"}, llm_usage)
