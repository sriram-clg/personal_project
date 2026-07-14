"""
Intro paraphrase (question delivery): LiteLLM + Langfuse before the next question speaks.

Used from ``acknowledgement_agent_handoff`` (with the tool's ``acknowledgement`` text) and from
``AutoHandoffConnectorAgent`` before the first ``CallStarted`` on the following question when a
thin terminal connector still wraps the handoff (empty acknowledgement there).
Langfuse variables include ``acknowledgement``; transcript is always the full
interview transcript merge (``context_type`` fixed to ``full_transcript`` for template compatibility).
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from dataclasses import dataclass, replace
from typing import Any

import litellm

from line.events import AgentTextSent, UserTextSent
from line.llm_agent.config import LlmConfig

from src.llm_defaults import DEFAULT_LLM_MODEL
from src.memory import (
    KEY_FIRST_QUESTION_BODY_WITHOUT_CONNECTOR,
    KEY_INTERVIEW_TRANSCRIPT,
    KEY_KNOCKOUT_SECTION_TRANSCRIPT,
    KEY_LAST_USER_UTTERANCE,
    KEY_MERGED_CONNECTOR_DELIVERY,
    merged_event_to_interview_transcript,
)
from tools._common import build_tool_llm_usage, compiled_to_system_prompt_text, system_messages
from prompts.langfuse_prompts import LABEL_QUESTION_DELIVERY_AGENT
from src.logging.observability_tracing import (
    end_question_delivery_generation_span,
    start_question_delivery_generation_span,
)

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT_REFRAME_NOTE = (
    "\n\n[Question delivery]: The spoken line for this question was personalized. "
    "If the candidate refers to it, respond naturally and align with the underlying "
    "interview goal in the system instructions below."
)

QUESTION_DELIVERY_CONTEXT_FULL_TRANSCRIPT = "full_transcript"

# Must match ``langfuse_factory`` merged first-question introduction joiner.
_MERGED_INTRO_JOINER = "\n\n"


def _merged_connector_paraphrase_plan(
    static_intro: str,
    module_memory: dict[str, Any] | None,
    first_question_flag: bool,
) -> tuple[str, str] | None:
    """
    When the next agent's introduction is ``merged_connector + joiner + question_body`` (factory),
    return ``(merged_connector, question_body)`` so the delivery LLM can paraphrase only the question.
    Returns None if keys are missing or ``static_intro`` does not match the expected merged shape.
    """
    if not first_question_flag or not module_memory:
        return None
    merged = (module_memory.get(KEY_MERGED_CONNECTOR_DELIVERY) or "").strip()
    q_body = (module_memory.get(KEY_FIRST_QUESTION_BODY_WITHOUT_CONNECTOR) or "").strip()
    if not merged or not q_body:
        return None
    expected = f"{merged}{_MERGED_INTRO_JOINER}{q_body}".strip()
    static_s = (static_intro or "").strip()
    if static_s != expected:
        logger.debug(
            "intro_paraphrase: merged intro shape mismatch; paraphrasing full introduction. "
            "expected_len=%s static_len=%s",
            len(expected),
            len(static_s),
        )
        return None
    return (merged, q_body)


@dataclass(frozen=True)
class IntroParaphraseToolConfig:
    """Closed-over config for running intro paraphrase on a handoff / connector transition."""

    enabled: bool
    module_type_for_prompt: str
    question_delivery_prompt_obj: Any
    api_key: str
    api_base: str | None


def resolve_handoff_subject_for_intro_paraphrase(handoff_entry_agent: Any) -> Any:
    """
    When handing off into ``AutoHandoffConnectorAgent``, paraphrase applies to ``_next_agent``
    (the following module entry). Otherwise use the handoff entry root.
    """
    cls_name = getattr(handoff_entry_agent.__class__, "__name__", "")
    if cls_name == "AutoHandoffConnectorAgent":
        nxt = getattr(handoff_entry_agent, "_next_agent", None)
        if nxt is not None:
            return nxt
    return handoff_entry_agent


def find_guarded_llm_agent(start: Any) -> Any | None:
    cur: Any = start
    visited: set[int] = set()
    while cur is not None and id(cur) not in visited:
        visited.add(id(cur))
        if getattr(cur.__class__, "__name__", "") == "GuardedLlmAgent":
            return cur
        cur = getattr(cur, "_inner", None)
    return None


def find_llm_agent(start: Any) -> Any | None:
    cur: Any = start
    visited: set[int] = set()
    while cur is not None and id(cur) not in visited:
        visited.add(id(cur))
        if getattr(cur.__class__, "__name__", "") == "LlmAgent":
            return cur
        nxt = getattr(cur, "_inner", None)
        if nxt is None:
            nxt = getattr(cur, "_llm_agent", None)
        cur = nxt
    return None


def _replace_template_variables(text: str, variables: dict[str, str]) -> str:
    if not text:
        return text

    def replacer(match: re.Match[str]) -> str:
        key = match.group(1).strip()
        val = variables.get(key)
        if val is None:
            return ""
        return str(val)

    return re.sub(r"\{\{\s*([^}\s]+)\s*\}\}", replacer, text)


def compile_question_delivery_system_prompt(
    prompt_obj: Any,
    *,
    module_type: str,
    transcript: str,
    planned_question: str,
    first_question_flag: bool,
    acknowledgement: str,
) -> str:
    if prompt_obj is None:
        return ""
    tv = (transcript or "").strip() or "(empty)"
    pq = (planned_question or "").strip()
    mt = (module_type or "").strip() or "(unknown)"
    fq = "True" if first_question_flag else "False"
    ack = (acknowledgement or "").strip() or "(none)"

    string_vars = {
        "module_type": mt,
        "transcript": tv,
        "planned_question": pq,
        "question": pq,
        "context_type": QUESTION_DELIVERY_CONTEXT_FULL_TRANSCRIPT,
        "first_question_flag": fq,
        "acknowledgement": ack,
    }
    try:
        compiled = prompt_obj.compile(**string_vars)
    except Exception as e:
        logger.warning("intro_paraphrase: Langfuse compile failed: %s", e)
        return ""
    text = compiled_to_system_prompt_text(compiled)
    return _replace_template_variables(text, string_vars)


def _history_to_transcript_lines(history: Any) -> str:
    if not history or not isinstance(history, (list, tuple)):
        return ""
    lines: list[str] = []
    for ev in history:
        if isinstance(ev, UserTextSent):
            text = getattr(ev, "content", "") or ""
            lines.append(f'user: "{text}"')
        elif isinstance(ev, AgentTextSent):
            content = getattr(ev, "content", "") or ""
            lines.append(f'agent: "{content}"')
    return "\n".join(lines)


def _is_transcript_dialogue_line(s: str) -> bool:
    t = s.strip()
    if not t:
        return False
    if t.startswith("user:") or t.startswith("user@"):
        return True
    if t.startswith("agent:"):
        return True
    if ":" in t:
        head = t.split(":", 1)[0].strip()
        return bool(head) and head.lower() != "user"
    return False


def _dialogue_line_count(transcript: str) -> int:
    if not transcript or not transcript.strip():
        return 0
    return len(
        [line for line in transcript.splitlines() if _is_transcript_dialogue_line(line.rstrip())]
    )


def _best_transcript_for_intro_paraphrase(
    *,
    global_memory: dict[str, Any] | None,
    event: Any,
    guarded_inner: Any,
) -> str:
    llm = find_llm_agent(guarded_inner)
    merged_tx = ""
    if llm is not None:
        try:
            merged_tx = merged_event_to_interview_transcript(
                event, llm, global_memory=global_memory
            )
        except Exception:
            logger.exception("intro_paraphrase: merged_event_to_interview_transcript failed")
            merged_tx = ""
    gm_tx = (global_memory.get(KEY_INTERVIEW_TRANSCRIPT) or "").strip() if global_memory else ""
    hist_lines = _history_to_transcript_lines(getattr(event, "history", None)).strip()

    candidates: list[tuple[str, int]] = [
        (merged_tx, _dialogue_line_count(merged_tx)),
        (gm_tx, _dialogue_line_count(gm_tx)),
        (hist_lines, _dialogue_line_count(hist_lines)),
    ]
    best = max(candidates, key=lambda x: x[1])
    return (best[0] or "").strip()


def _last_user_content_in_transcript(transcript: str) -> str | None:
    last: str | None = None
    for line in (transcript or "").splitlines():
        ln = line.strip()
        payload: str | None = None
        if ln.startswith("user@"):
            rest = ln[5:]
            if ":" in rest:
                _, payload = rest.split(":", 1)
                payload = payload.strip()
        elif ln.startswith("user:"):
            payload = ln[5:].strip()
        else:
            continue
        if not payload:
            continue
        try:
            decoded = json.loads(payload)
            if isinstance(decoded, str):
                last = decoded
        except json.JSONDecodeError:
            if len(payload) >= 2 and payload[0] == '"' and payload[-1] == '"':
                last = payload[1:-1].replace('\\"', '"')
    return last


def _ensure_last_user_in_transcript(transcript: str, global_memory: dict[str, Any] | None) -> str:
    if not global_memory:
        return transcript
    u = global_memory.get(KEY_LAST_USER_UTTERANCE)
    if not isinstance(u, str) or not u.strip():
        return transcript
    u = u.strip()
    if _last_user_content_in_transcript(transcript) == u:
        return transcript
    line = f"user: {json.dumps(u)}"
    base = (transcript or "").rstrip()
    return f"{base}\n{line}" if base else line


def _delivery_llm_temperature() -> float:
    raw = os.getenv("DYNAMIC_INTRO_TEMPERATURE", "0")
    if raw is None or not str(raw).strip():
        return 0.0
    try:
        return float(str(raw).strip())
    except ValueError:
        return 0.0


def _delivery_llm_model() -> str:
    return (
        os.getenv("OPENAI_DYNAMIC_INTRO_MODEL")
        or os.getenv("OPENAI_MODEL")
        or DEFAULT_LLM_MODEL
    ).strip()


async def _run_question_delivery_llm(
    *,
    system_prompt: str,
    model: str,
    api_key: str,
    api_base: str | None,
    env: Any | None,
    agent_name: str,
) -> tuple[str | None, dict[str, Any] | None]:
    t0 = time.perf_counter()
    gen = start_question_delivery_generation_span(
        env,
        agent_name=agent_name,
        system_prompt=system_prompt,
        model=model,
        prompt_label=LABEL_QUESTION_DELIVERY_AGENT,
    )
    messages = system_messages(system_prompt)
    if not messages:
        return None, None
    try:
        response = await litellm.acompletion(
            model=model,
            messages=messages,
            api_key=api_key,
            api_base=api_base,
            temperature=_delivery_llm_temperature(),
        )
    except Exception as e:
        logger.exception("intro_paraphrase: delivery LLM failed: %s", e)
        duration_ms = (time.perf_counter() - t0) * 1000.0
        end_question_delivery_generation_span(
            gen,
            agent_name=agent_name,
            system_prompt=system_prompt,
            raw_output="",
            llm_usage=None,
            error=str(e),
            llm_duration_ms=duration_ms,
            prompt_label=LABEL_QUESTION_DELIVERY_AGENT,
            env=env,
        )
        return None, None

    duration_ms = (time.perf_counter() - t0) * 1000.0
    choice = ""
    try:
        choice = response.choices[0].message.content or ""
    except Exception:
        choice = str(response)

    usage = build_tool_llm_usage(response, model, llm_duration_ms=duration_ms)
    spoken = (choice or "").strip()
    end_question_delivery_generation_span(
        gen,
        agent_name=agent_name,
        system_prompt=system_prompt,
        raw_output=choice,
        llm_usage=usage,
        error=None,
        prompt_label=LABEL_QUESTION_DELIVERY_AGENT,
        env=env,
    )
    return (spoken if spoken else None, usage)


async def apply_intro_paraphrase_for_subject(
    *,
    subject_root: Any,
    global_memory: dict[str, Any] | None,
    module_memory: dict[str, Any] | None,
    base_system_prompt: str,
    static_intro: str,
    planned_question_text: str,
    module_type: str,
    first_question_flag: bool,
    acknowledgement: str,
    question_delivery_prompt_obj: Any,
    api_key: str,
    api_base: str | None,
    agent_name: str,
    env: Any,
    event: Any,
    merged_connector_prefix: str | None = None,
    baseline_question_for_reframe: str | None = None,
) -> None:
    guarded = find_guarded_llm_agent(subject_root)
    if guarded is None:
        logger.warning("intro_paraphrase: no GuardedLlmAgent under subject %s", type(subject_root).__name__)
        return

    transcript = _best_transcript_for_intro_paraphrase(
        global_memory=global_memory,
        event=event,
        guarded_inner=getattr(guarded, "_inner", None),
    )
    transcript = _ensure_last_user_in_transcript(transcript, global_memory)
    if global_memory is not None:
        global_memory[KEY_KNOCKOUT_SECTION_TRANSCRIPT] = transcript
    mm = module_memory if isinstance(module_memory, dict) else None
    if mm is not None:
        mm[KEY_KNOCKOUT_SECTION_TRANSCRIPT] = transcript

    pq = (planned_question_text or "").strip()
    system_prompt = compile_question_delivery_system_prompt(
        question_delivery_prompt_obj,
        module_type=module_type,
        transcript=transcript,
        planned_question=pq,
        first_question_flag=first_question_flag,
        acknowledgement=acknowledgement,
    )
    if not system_prompt or not api_key:
        return

    model = _delivery_llm_model()
    if not model:
        logger.warning(
            "intro_paraphrase: set OPENAI_DYNAMIC_INTRO_MODEL or OPENAI_MODEL for delivery LLM"
        )
        return

    spoken, _usage = await _run_question_delivery_llm(
        system_prompt=system_prompt,
        model=model,
        api_key=api_key,
        api_base=api_base,
        env=env,
        agent_name=agent_name,
    )

    llm = find_llm_agent(getattr(guarded, "_inner", None))
    if llm is None:
        logger.warning("intro_paraphrase: could not find LlmAgent under GuardedLlmAgent")
        return

    base_cfg: LlmConfig = getattr(llm, "_config", None)
    if base_cfg is None:
        return

    static = (static_intro or "").strip()
    new_intro = static
    new_system = base_system_prompt or ""

    if spoken:
        prefix = (merged_connector_prefix or "").strip()
        if prefix:
            new_intro = f"{prefix}{_MERGED_INTRO_JOINER}{spoken.strip()}".strip()
            base_q = (baseline_question_for_reframe or "").strip()
            if base_q and spoken.strip() != base_q:
                new_system = (base_system_prompt or "") + _SYSTEM_PROMPT_REFRAME_NOTE
        else:
            new_intro = spoken
            if spoken.strip() != static:
                new_system = (base_system_prompt or "") + _SYSTEM_PROMPT_REFRAME_NOTE

    full = replace(
        base_cfg,
        introduction=new_intro,
        system_prompt=new_system,
    )
    llm.set_config(full)

    if hasattr(guarded, "_system_prompt"):
        guarded._system_prompt = new_system  # type: ignore[attr-defined]
    if hasattr(guarded, "_current_question_intro"):
        guarded._current_question_intro = new_intro  # type: ignore[attr-defined]


async def apply_intro_paraphrase_from_tool_config(
    *,
    handoff_entry_agent: Any,
    acknowledgement: str,
    config: IntroParaphraseToolConfig,
    env: Any,
    event: Any,
) -> None:
    if not config.enabled:
        return
    subject = resolve_handoff_subject_for_intro_paraphrase(handoff_entry_agent)
    guarded = find_guarded_llm_agent(subject)
    if guarded is None:
        return
    gm = getattr(guarded, "_global_memory", None) if isinstance(getattr(guarded, "_global_memory", None), dict) else None
    mm = getattr(guarded, "_module_memory", None) if isinstance(getattr(guarded, "_module_memory", None), dict) else None
    inner = find_llm_agent(getattr(guarded, "_inner", None))
    base_sys = (getattr(guarded, "_system_prompt", None) or "").strip()
    if inner is not None:
        icfg = getattr(inner, "_config", None)
        if icfg is not None:
            base_sys = (getattr(icfg, "system_prompt", None) or base_sys or "").strip()
    static_intro = ""
    if inner is not None:
        icfg = getattr(inner, "_config", None)
        if icfg is not None:
            static_intro = (getattr(icfg, "introduction", None) or "").strip()
    first_flag = bool(getattr(guarded, "_intro_paraphrase_first_question", False))
    agent_name = (getattr(guarded, "_agent_name", None) or "").strip() or "intro_paraphrase"

    merged_plan = _merged_connector_paraphrase_plan(static_intro, mm, first_flag)
    planned = static_intro
    merged_prefix: str | None = None
    baseline_q: str | None = None
    if merged_plan is not None:
        merged_prefix, q_only = merged_plan
        planned = q_only
        baseline_q = q_only

    await apply_intro_paraphrase_for_subject(
        subject_root=subject,
        global_memory=gm,
        module_memory=mm,
        base_system_prompt=base_sys,
        static_intro=static_intro,
        planned_question_text=planned,
        module_type=(config.module_type_for_prompt or "").strip(),
        first_question_flag=first_flag,
        acknowledgement=acknowledgement,
        question_delivery_prompt_obj=config.question_delivery_prompt_obj,
        api_key=config.api_key,
        api_base=config.api_base,
        agent_name=agent_name,
        env=env,
        event=event,
        merged_connector_prefix=merged_prefix,
        baseline_question_for_reframe=baseline_q,
    )
