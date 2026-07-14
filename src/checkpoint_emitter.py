"""
Checkpoint emitter.

Called on every question handoff from GuardedLlmAgent. Builds the JSON payload
shape defined by the checkpoint spec (up to but not including followUps), and
POSTs it to the dummy API (or a real endpoint when CHECKPOINT_URL is set).
Errors are logged and swallowed so a bad checkpoint never breaks an interview.
"""

from __future__ import annotations

import logging
import os
import random
from datetime import datetime, timezone
from typing import Any

import httpx

logger = logging.getLogger(__name__)

# Where to POST. Defaults to the local dummy API on port 8100.
CHECKPOINT_URL = os.getenv("CHECKPOINT_URL", "http://localhost:8100/checkpoint")

# Spoken to the candidate while a checkpoint POST is still in-flight past
# the 5s soft budget. The pool is generated ONCE by an LLM at module import
# time (see _init_filler_pool below); ``get_filler_text()`` picks one at
# random each emission so consecutive slow POSTs don't repeat the same line.
# ``_FALLBACK_FILLER`` is the hardcoded line used when the LLM call fails
# or when ``CHECKPOINT_FILLER_LLM=0`` is set.
_FALLBACK_FILLER = (
    "Just a moment — the AI is analyzing your response, please hold on "
    "for a few seconds."
)

# Backward-compat alias. Reassigned to ``_FILLER_POOL[0]`` after successful
# LLM generation so existing code referencing ``WAIT_FILLER_TEXT`` (imports,
# logs) still sees a sensible representative line.
WAIT_FILLER_TEXT = _FALLBACK_FILLER

# Populated by ``_init_filler_pool``. Kept small (~5 lines) so ``is_filler_text``
# stays O(1) via ``_FILLER_LOOKUP``. Both the wrapper (which emits) and
# ``_flush()`` (which filters) read from these.
_FILLER_POOL: list[str] = [_FALLBACK_FILLER]
_FILLER_LOOKUP: set[str] = {_FALLBACK_FILLER}


def _generate_filler_pool(count: int = 5) -> list[str]:
    """Ask an LLM for a small pool of natural filler lines. Returns [] on failure."""
    try:
        import litellm
    except Exception as e:  # noqa: BLE001
        logger.warning("checkpoint filler: litellm unavailable (%s)", e)
        return []

    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    api_key = os.getenv("OPENAI_API_KEY") or None
    api_base = os.getenv("OPENAI_ENDPOINT") or None

    prompt = (
        "You are writing SHORT filler lines for a voice AI conducting a job interview.\n\n"
        "CONTEXT: The AI has just received the candidate's answer. There is a short "
        "processing delay (roughly 5-15 seconds) before the next question can be asked. "
        "During that delay we want to speak ONE short natural sentence — the kind a "
        "warm, kind human interviewer would say to bridge the silence — so the candidate "
        "doesn't hear awkward quiet.\n\n"
        "REQUIREMENTS:\n"
        "- Sound HUMAN, warm, and kind — not robotic\n"
        "- Do NOT ask any questions\n"
        "- Do NOT use words like 'processing', 'analyzing', 'AI', 'system', 'loading'\n"
        "- Do NOT apologize; a gentle acknowledgement is enough\n"
        "- 8 to 20 words per line\n"
        "- Vary the tone across the lines (warm, brisk, professional, gently casual)\n"
        "- No emojis, no quotation marks, no 'um'/'uh', no numbering, no bullet points\n\n"
        f"Produce exactly {count} distinct filler lines, one per line. Only the lines, "
        "no preamble, no numbering, no explanations."
    )

    try:
        resp = litellm.completion(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.9,
            max_tokens=400,
            api_key=api_key,
            api_base=api_base,
            timeout=15.0,
        )
        raw = (resp.choices[0].message.content or "").strip()
    except Exception as e:  # noqa: BLE001
        logger.warning("checkpoint filler: LLM call failed (%s)", e)
        return []

    lines: list[str] = []
    seen: set[str] = set()
    for ln in raw.splitlines():
        s = ln.strip()
        if not s:
            continue
        # Strip common list markers.
        s = s.lstrip("-*•").strip()
        # Strip "1.", "2)", etc.
        if s and s[0].isdigit():
            for sep in (".", ")"):
                if sep in s[:4]:
                    parts = s.split(sep, 1)
                    if parts[0].strip().isdigit():
                        s = parts[1].strip()
                        break
        s = s.strip('"').strip("'").strip()
        if not (5 < len(s) < 250):
            continue
        if s in seen:
            continue
        seen.add(s)
        lines.append(s)

    return lines[:count]


def _init_filler_pool() -> None:
    """Populate ``_FILLER_POOL`` at module import time. Silent fallback on failure."""
    global _FILLER_POOL, _FILLER_LOOKUP, WAIT_FILLER_TEXT
    pool = _generate_filler_pool()
    if pool:
        _FILLER_POOL = pool
        _FILLER_LOOKUP = set(pool)
        WAIT_FILLER_TEXT = pool[0]
        logger.info(
            "checkpoint filler pool ready: %d variants (sample=%r)",
            len(pool),
            pool[0][:80],
        )
    else:
        _FILLER_POOL = [_FALLBACK_FILLER]
        _FILLER_LOOKUP = {_FALLBACK_FILLER}
        WAIT_FILLER_TEXT = _FALLBACK_FILLER
        logger.info("checkpoint filler: using hardcoded fallback line")


# Gate so tests / dev servers can skip the ~2-5s LLM call at import time.
if os.getenv("CHECKPOINT_FILLER_LLM", "1") not in ("0", "false", "False", ""):
    _init_filler_pool()


def get_filler_text() -> str:
    """Return a random filler line from the LLM-generated pool."""
    if _FILLER_POOL:
        return random.choice(_FILLER_POOL)
    return _FALLBACK_FILLER


def is_filler_text(text: str | None) -> bool:
    """True if ``text`` (stripped) matches any known filler line."""
    if not text:
        return False
    s = text.strip()
    if not s:
        return False
    return s in _FILLER_LOOKUP or s == _FALLBACK_FILLER

# Dummy constants 
DUMMY_AGENT_ID = "cartesia.ai"
DUMMY_AGENT_VERSION = "1.1"
DUMMY_BLOCK_ID = 42
DUMMY_MODULE_ID = 7029
DUMMY_QUESTION_TYPE = 242

# Session-scoped accumulator of MAIN Q&A turns across a session's checkpoints.
# rawConversationDetails.turns is built ONLY from these, so follow-up
# exchanges live under questionResponses.followUps and are never duplicated
# into the turns audit trail. Keyed by amcatId (UUID per session).
_SESSION_MAIN_TURNS: dict[str, list[dict[str, Any]]] = {}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _event_ts_iso(evt: Any) -> str | None:
    """Best-effort: pull an ISO timestamp off a Line event object."""
    for attr in ("timestamp", "created_at", "time"):
        val = getattr(evt, attr, None)
        if val is None:
            continue
        if isinstance(val, datetime):
            return val.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
        if isinstance(val, (int, float)):
            return datetime.fromtimestamp(val, tz=timezone.utc).isoformat().replace("+00:00", "Z")
        if isinstance(val, str):
            return val
    return None

def _raw_conversation_details(
    history_slice: list[Any],
    event_ts_map: dict[str, str],
) -> dict[str, Any]:
    """Serialize this question's slice into readable turns with role, text, start, end."""
    from line.events import (
        AgentTextSent,
        AgentTurnEnded,
        AgentTurnStarted,
        UserTextSent,
        UserTurnEnded,
        UserTurnStarted,
    )

    turns: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None

    def _flush() -> None:
        nonlocal current
        if current and current["text"].strip():
            # Drop any filler-text agent turn so it never leaks into
            # rawConversationDetails.turns or _split_main_and_followups.
            # Matches every variant in the LLM-generated pool + the fallback.
            if not (
                current.get("role") == "agent"
                and is_filler_text(current["text"])
            ):
                turns.append(current)
        current = None

    for evt in history_slice:
        eid = getattr(evt, "event_id", "") or ""
        ts = event_ts_map.get(eid)

        if isinstance(evt, AgentTurnStarted):
            _flush()
            current = {"role": "agent", "text": "", "start": ts, "end": None}
        elif isinstance(evt, UserTurnStarted):
            _flush()
            current = {"role": "candidate", "text": "", "start": ts, "end": None}
        elif isinstance(evt, AgentTextSent):
            # Handle standalone AgentTextSent (chat mode has no AgentTurnStarted).
            if not current or current.get("role") != "agent":
                _flush()
                current = {"role": "agent", "text": "", "start": ts, "end": None}
            current["text"] += getattr(evt, "content", "") or ""
            current["end"] = ts
        elif isinstance(evt, UserTextSent):
            if not current or current.get("role") != "candidate":
                _flush()
                current = {"role": "candidate", "text": "", "start": ts, "end": None}
            current["text"] += getattr(evt, "content", "") or ""
            current["end"] = ts
        elif isinstance(evt, (AgentTurnEnded, UserTurnEnded)):
            if current is not None:
                current["end"] = ts
                _flush()

    _flush()
    return {"turns": turns}

def _split_main_and_followups(
    all_turns: list[dict[str, Any]],
    n_followups: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split a question's raw turns into (main_turns, followups_list).

    - main_turns: the FIRST agent turn + the FIRST candidate turn after it.
      Everything else is treated as follow-up material.
    - followups_list: subsequent (agent Q, candidate A) pairs, packaged one
      dict per pair. Capped at n_followups (the SDK's followup_count).
    """
    main_turns: list[dict[str, Any]] = []
    followups: list[dict[str, Any]] = []

    if not all_turns:
        return main_turns, followups

    idx = 0
    # First agent turn = main question
    while idx < len(all_turns) and all_turns[idx].get("role") != "agent":
        idx += 1
    if idx < len(all_turns):
        main_turns.append(all_turns[idx])
        idx += 1

    # First candidate turn after that = main answer
    while idx < len(all_turns) and all_turns[idx].get("role") != "candidate":
        idx += 1
    if idx < len(all_turns):
        main_turns.append(all_turns[idx])
        idx += 1

    # Remaining turns become follow-up pairs
    remaining = all_turns[idx:]
    i = 0
    while i < len(remaining) and len(followups) < n_followups:
        if remaining[i].get("role") == "agent":
            fu_q = remaining[i].get("text", "")
            fu_a = ""
            fu_start = None
            fu_end = None
            if i + 1 < len(remaining) and remaining[i + 1].get("role") == "candidate":
                fu_a = remaining[i + 1].get("text", "")
                fu_start = remaining[i + 1].get("start")
                fu_end = remaining[i + 1].get("end")
                i += 2
            else:
                i += 1
            followups.append({
                "followUpQuestion": fu_q,
                "followUpAnswer": fu_a,
                "startTime": fu_start,
                "endTime": fu_end,
            })
        else:
            # Stray candidate turn — skip
            i += 1

    return main_turns, followups

def build_checkpoint_payload(
    *,
    session_id: str,
    call_metadata: dict[str, Any] | None,
    node_id: str,
    question_id: str,
    module_type: str,
    module_memory: dict[str, Any] | None,
    global_memory: dict[str, Any] | None,
    question_history_slice: list[Any],
    event_ts_map: dict[str, str],
    input_guard_str: str | None,
    cumulative_history_slice: list[Any] | None = None,
) -> dict[str, Any]:
    """Shape everything into the JSON the boss specified.

    ``question_history_slice`` is scoped to THIS question only. It is split
    into a main (Q, A) pair + a list of follow-up pairs. Only the main pair
    is appended to the session-scoped audit trail used for
    ``rawConversationDetails.turns`` — follow-ups stay under
    ``questionResponses.followUps`` and never leak into ``turns``.

    ``cumulative_history_slice`` is accepted for backward compatibility but
    no longer used: the audit trail is now driven by the session-scoped
    main-turn accumulator so follow-up exchanges don't duplicate.
    """
    del cumulative_history_slice  # accepted for backward compat, unused

    session_call_id = None
    if isinstance(call_metadata, dict):
        session_call_id = call_metadata.get("id")

    # Per-question turns → drives the split into main answer + followUps.
    question_details = _raw_conversation_details(question_history_slice, event_ts_map)
    question_turns = question_details["turns"]

    # How many follow-ups did the SDK actually ask for this question?
    n_followups = 0
    if isinstance(module_memory, dict):
        try:
            n_followups = int(module_memory.get("followup_count") or 0)
        except (TypeError, ValueError):
            n_followups = 0

    main_turns, followups_list = _split_main_and_followups(question_turns, n_followups)

    # Append THIS question's main pair to the session-scoped audit trail so
    # rawConversationDetails.turns grows across checkpoints with only main
    # Q&A pairs — follow-ups stay under questionResponses.followUps only.
    session_key = str(session_id) if session_id else ""
    session_mains = _SESSION_MAIN_TURNS.setdefault(session_key, [])
    session_mains.extend(main_turns)
    cumulative_turns = list(session_mains)

    # answerResponse / startTime / endTime come from the MAIN candidate turn only.
    answer_text = ""
    start_iso: str | None = None
    end_iso: str | None = None
    for t in main_turns:
        if t.get("role") == "candidate":
            answer_text = t.get("text", "") or ""
            start_iso = t.get("start")
            end_iso = t.get("end")
            break

    q_key = f"{node_id}_{question_id}" if node_id else question_id
    return {
        "agentId": DUMMY_AGENT_ID,
        "agentVersion": DUMMY_AGENT_VERSION,
        "sentAt": _now_iso(),
        "routing": {
            "amcatId": session_id,
            "sessionCallId": session_call_id,
            "blockId": DUMMY_BLOCK_ID,
            "moduleId": DUMMY_MODULE_ID,
            "questionType": DUMMY_QUESTION_TYPE,
        },
        "rawConversationDetails": {"turns": cumulative_turns},
        "contextVariables": {
            "global_memory": dict(global_memory) if isinstance(global_memory, dict) else {},
            "module_memory": dict(module_memory) if isinstance(module_memory, dict) else {},
            "node_id": node_id,
            "question_id": question_id,
            "module_type": module_type,
        },
        "questionResponses": {
            q_key: {
                "responseData": {
                    "startTime": start_iso,
                    "endTime": end_iso,
                    "answerResponse": answer_text,
                    "answerResponseSummary": "",
                    "interpretedAnswer": input_guard_str or "",
                    "followUps": followups_list,
                }
            }
        },
        "criticalMatrix": {},
    }

async def emit_checkpoint(payload: dict[str, Any]) -> bool:
    """POST the payload. Return True on 2xx, False on non-2xx / exception.

    Timeout is generous (30s) because the wrapper owns the soft 5s / hard
    30s budget and races us against a spoken filler; we should not
    short-circuit the HTTP call before the wrapper's hard cap.
    """
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(CHECKPOINT_URL, json=payload)
            logger.info("checkpoint POST %s → %s", CHECKPOINT_URL, resp.status_code)
            return 200 <= resp.status_code < 300
    except Exception as exc:
        logger.warning("checkpoint POST failed: %s", exc)
        return False
