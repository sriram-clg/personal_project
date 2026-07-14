"""
GuardedLlmAgent: wraps an LlmAgent (question agent) and intercepts user input.
- Off-topic questions → tell candidate we'll take queries at the end, then re-ask current question.
- Prompt injection / rubric probing → default deflection response, then re-ask current question.
- Normal input → pass through to the inner agent (with user speaking duration prepended to the message).
In both guarded cases we pass the inner agent a synthetic message so it replies with the
wrapper response and re-invokes the question; no transition (no next_question/next_section).
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from dataclasses import replace
from datetime import datetime, timezone
from typing import Any, AsyncIterator

from line.llm_agent.config import LlmConfig

logger = logging.getLogger(__name__)
_FLOW_BRANCH = "[FlowBranch]"

# Shown to inner LLM when content-policy fallback fires and retry_count >= retry_count_max (no increment).
_CONTENT_POLICY_EXHAUSTED_HANDOFF_INSTRUCTION = (
    "Maximum retries hit! Immediately call next_question or next_section and handoff to the next agent."
)

from line.events import (
    AgentHandedOff,
    AgentSendCustom,
    AgentSendText,
    AgentTextSent,
    AgentToolCalled,
    AgentToolReturned,
    AgentTurnEnded,
    CallEnded,
    CallStarted,
    UserTurnEnded,
    UserTextSent,
)
try:
    from line.events import UserCustomSent
except ImportError:
    UserCustomSent = None
try:
    from line.events import LogMetric
except ImportError:
    LogMetric = None  # type: ignore[misc, assignment]
try:
    from line.events import AgentUpdateCall
except ImportError:
    AgentUpdateCall = None  # type: ignore[misc, assignment]

from voice_config import TTS_VOICE_ID
from agents.input_guard import (
    DEFAULT_GUARD_MODEL,
    classify_candidate_input_llm,
    get_guard_classify_system_prompt,
)
# Eager import so the LLM-generated filler pool is warmed at server startup,
# not at first-handoff time (which would add ~2-5s to the very handoff we're
# trying to smooth over with the filler).
import src.checkpoint_emitter  # noqa: F401
from src.memory import (
    KEY_CONTENT_POLICY_HANDOFF_INSTR_APPLIED,
    KEY_CURRENT_NODE_ID,
    KEY_CURRENT_QUESTION_ID,
    KEY_FLOW_ROUTING,
    KEY_INTERVIEW_TRANSCRIPT,
    KEY_LAST_AGENT_TEXT,
    KEY_LAST_USER_UTTERANCE,
    KEY_LAST_USER_SPEAK_DURATION_SEC,
    KEY_CONNECTOR_RETRY_COUNT,
    KEY_CONNECTOR_RETRY_COUNT_MAX,
    KEY_RETRY_COUNT,
    KEY_RETRY_COUNT_MAX,
    KEY_ROLE_PLAY_RETRY_COUNT,
    KEY_ROLE_PLAY_RETRY_COUNT_MAX,
    append_interview_transcript_turn,
    begin_role_play_user_turn,
    end_role_play_user_turn,
    increment_retry_count_on_content_policy_fallback,
    role_play_retries_exhausted,
    sync_interview_transcript_from_merged_history,
)


def _flow_routing_snapshot(global_memory: dict[str, Any] | None) -> dict[str, Any]:
    if not global_memory or not isinstance(global_memory, dict):
        return {}
    fr = global_memory.get(KEY_FLOW_ROUTING)
    return dict(fr) if isinstance(fr, dict) else {}


from src.cartetia_silence import is_silence_timeout_user_turn, silence_cartesia_log, silence_log_context
from src.handoff_tool_names import is_handoff_tool_name
from src.handoff_frontend_metadata import build_frontend_handoff_metadata, frontend_meta_for_agent
from src.logging.flow_logger import log_agent_turn, log_user_turn
from src.speech_text import join_speech_chunks
from src.user_turn_text import get_cumulative_user_text_from_turn_event
from tools import (
    MODULE_MEMORY_KEY_INPUT_GUARD_RESPONSE,
    MODULE_MEMORY_KEY_LAST_TOOL_LLM_USAGE,
    MODULE_MEMORY_KEY_TOOL_PROMPT_TYPE,
    MODULE_MEMORY_KEY_TOOL_PROMPT_VARS,
    TOOL_TYPE_GENERATIVE_FOLLOWUP,
    TOOL_TYPE_RETRY,
    TOOL_TYPE_SELECTIVE_FOLLOWUP,
    compile_followup_system_prompt_markdown,
    compile_retry_system_prompt_markdown,
)
from tools._common import (
    TOOL_TYPE_RETRY_CONNECTOR,
    agent_system_prompt_text,
    compile_connector_retry_system_prompt_markdown,
)
from src.db.serialize import build_full_history_for_storage, merged_history_to_json_safe
from src.db.sessions import update_session_state
from wrappers.branch_dispatch_agent import BranchDispatchAgent
from wrappers.llm_usage_from_inner import _agent_usage_from_inner
from src.frontend_errors import classify_llm_failure, yield_frontend_error
from src.litellm_content_fallback import get_content_policy_fallback_message, is_content_policy_violation
from tools.ask_retry import (
    content_policy_ask_retry_tool_args,
    content_policy_fallback_tool_name,
    execute_content_policy_module_tool,
    generate_injection_retry_spoken_line_with_ask_retry_span,
)
from prompts.langfuse_prompts import (
    LABEL_ACKNOWLEDGEMENT_INSTRUCTIONS,
    LABEL_GUARD_CLASSIFY,
    LABEL_GUARD_CLASSIFY_ROLE_PLAY,
    LABEL_TOOL_USAGE,
    label_for_tool_prompt_type,
    module_prompt_label,
)
from src.logging.observability_tracing import (
    SILENCE_TIMEOUT_TRACE_INPUT,
    abandon_open_agent_intro_trace,
    add_input_guard_span,
    add_tool_span,
    clear_langfuse_env_from_agent,
    conversation_history_from_agent,
    end_turn_trace,
    ensure_turn_trace_for_user_input,
    finish_agent_turn_trace,
    has_current_turn_trace,
    log_intro_trace,
    log_question_delivery_trace,
    record_agent_turn_started,
    stash_role_play_opening_trace_for_wait_flag,
    refresh_conversation_history_on_env,
    set_agent_prompt_labels_on_env,
    set_role_play_prompt_labels_on_env,
    start_input_guard_span,
    start_tool_span,
    start_turn_trace,
)


def _get_tool_prompt_for_span(self: Any, tool_name: str) -> dict[str, Any] | None:
    """If this was an ask_followup or ask_retry call, build tool_prompt dict from module_memory for add_tool_span.
    Returns dict with agent_id, tool_name, system_prompt or None. Pops keys from module_memory.
    """
    mem = getattr(self, "_module_memory", None)
    if not mem or not isinstance(mem, dict):
        return None
    tool_type = mem.get(MODULE_MEMORY_KEY_TOOL_PROMPT_TYPE)
    variables = mem.get(MODULE_MEMORY_KEY_TOOL_PROMPT_VARS)
    mem.pop(MODULE_MEMORY_KEY_TOOL_PROMPT_TYPE, None)
    mem.pop(MODULE_MEMORY_KEY_TOOL_PROMPT_VARS, None)
    if not isinstance(tool_type, str) or not tool_type.strip() or not isinstance(variables, dict) or not variables:
        return None
    agent_id = getattr(self, "_agent_name", "") or ""
    try:
        if tool_name == "ask_followup":
            if tool_type.strip() == TOOL_TYPE_GENERATIVE_FOLLOWUP:
                po = getattr(self, "_tool_generative_prompt_obj", None)
            elif tool_type.strip() == TOOL_TYPE_SELECTIVE_FOLLOWUP:
                po = getattr(self, "_tool_selective_prompt_obj", None)
            else:
                return None
            if po is None:
                return None
            prompt_md = compile_followup_system_prompt_markdown(tool_type.strip(), variables, po)
        elif tool_name == "ask_retry" and tool_type.strip() == TOOL_TYPE_RETRY:
            po = getattr(self, "_tool_retry_prompt_obj", None)
            if po is None:
                return None
            prompt_md = compile_retry_system_prompt_markdown(variables, po)
        elif tool_name == "ask_retry" and tool_type.strip() == TOOL_TYPE_RETRY_CONNECTOR:
            po = getattr(self, "_tool_connector_retry_prompt_obj", None)
            if po is None:
                return None
            prompt_md = compile_connector_retry_system_prompt_markdown(variables, po)
        else:
            return None
        if prompt_md:
            out: dict[str, Any] = {
                "agent_id": agent_id,
                "tool_name": tool_type.strip(),
                "system_prompt": prompt_md,
            }
            tpl = label_for_tool_prompt_type(tool_type.strip())
            if tpl:
                out["prompt_label"] = tpl
            return out
    except Exception:
        pass
    return None


def _get_env_duration(env: Any) -> float | None:
    """Read last_user_speak_duration_sec from env (set by DurationAwareAgent)."""
    if hasattr(env, "get") and callable(env.get):
        val = env.get("last_user_speak_duration_sec")
    else:
        val = getattr(env, "last_user_speak_duration_sec", None)
    if val is not None:
        try:
            return float(val)
        except (TypeError, ValueError):
            pass
    return None


def _get_last_agent_turn_from_history(event: Any) -> str:
    """Extract what the agent said in the previous turn from event.history.
    History is a list of past events; we take the last run of AgentTextSent as the previous agent turn.
    """
    history = getattr(event, "history", None)
    if not history or not isinstance(history, (list, tuple)):
        return ""
    parts: list[str] = []
    for past in reversed(history):
        if isinstance(past, AgentTextSent):
            content = getattr(past, "content", "") or ""
            if isinstance(content, str):
                parts.append(content)
            else:
                parts.append(str(content))
        elif parts:
            break
    return " ".join(reversed(parts)).strip()


def _create_modified_user_turn_ended(instruction: str, original_event: Any) -> Any:
    """Create a new UserTurnEnded with content = [UserTextSent(instruction)], preserving history."""
    new_content = [UserTextSent(content=instruction)]
    history = getattr(original_event, "history", None)
    try:
        return UserTurnEnded(content=new_content, history=history)
    except TypeError:
        return UserTurnEnded(content=new_content)


def _prepend_duration_to_event(env: Any, event: Any) -> Any:
    """If env has last_user_speak_duration_context, prepend it to the user message content."""
    if hasattr(env, "get") and callable(env.get):
        context = env.get("last_user_speak_duration_context")
    else:
        context = getattr(env, "last_user_speak_duration_context", None)
    if not context or not isinstance(context, str) or not context.strip():
        return event
    user_text = get_cumulative_user_text_from_turn_event(event)
    combined = f"{context.strip()}\n\n{user_text}" if user_text else context.strip()
    new_content = [UserTextSent(content=combined)]
    history = getattr(event, "history", None)
    try:
        return UserTurnEnded(content=new_content, history=history)
    except TypeError:
        return UserTurnEnded(content=new_content)


def _prepend_input_guard_to_event(event: Any, input_guard_response: str) -> Any:
    """Prepend input_guard response to the user message so the inner agent sees the classification."""
    if not input_guard_response or not isinstance(input_guard_response, str) or not input_guard_response.strip():
        return event
    user_text = get_cumulative_user_text_from_turn_event(event)
    combined = f"{input_guard_response.strip()}\n\n{user_text}" if user_text else input_guard_response.strip()
    new_content = [UserTextSent(content=combined)]
    history = getattr(event, "history", None)
    try:
        return UserTurnEnded(content=new_content, history=history)
    except TypeError:
        return UserTurnEnded(content=new_content)


class GuardedLlmAgent:
    """
    Wraps an LlmAgent. On UserTurnEnded, classifies the user message (input_guard).
    The input_guard response is stored in module_memory for the retry tool prompt.
    The inner agent always receives the turn; it may call ask_retry (which gets
    input_guard_response as a prompt variable) when appropriate.
    """

    run_filter = [CallStarted, AgentTurnEnded, UserTurnEnded] + (
        [UserCustomSent] if UserCustomSent is not None else []
    ) + [CallEnded]
    cancel_filter = []

    def __init__(
        self,
        inner_agent: Any,
        current_question_intro: str,
        guard_model: str,
        api_key: str,
        guard_prompt_obj: Any,
        tool_generative_prompt_obj: Any,
        tool_selective_prompt_obj: Any,
        tool_retry_prompt_obj: Any,
        guard_role_play_prompt_obj: Any | None = None,
        api_base: str | None = None,
        module_memory: dict[str, Any] | None = None,
        agent_name: str | None = None,
        next_agent: Any = None,
        tool_names: list[str] | None = None,
        global_memory: dict[str, Any] | None = None,
        system_prompt: str | None = None,
        node_id: str | None = None,
        question_id: str | None = None,
        retry_compute_fn: Any = None,
        next_node_id: str | None = None,
        next_question_id: str | None = None,
        module_type: str | None = None,
        role_play_scenario: str | None = None,
        custom_handoff_type: str | None = None,
        intro_paraphrase_first_question: bool = False,
        tts_voice_id: str | None = None,
        tool_connector_retry_prompt_obj: Any | None = None,
        emit_langfuse_merged_connector_intro: bool = False,
        merged_connector_intro_trace_text: str = "",
        langfuse_connector_instructions_label: str | None = None,
        langfuse_role_play_prompt_labels: dict[str, str] | None = None,
        role_play_opening_llm_usage: dict[str, Any] | None = None,
        role_play_opening_system_prompt: str | None = None,
        defer_role_play_opening_langfuse_trace: bool = False,
        information_available_to_agent: str = "",
    ) -> None:
        self._inner = inner_agent
        self._current_question_intro = (current_question_intro or "").strip()
        self._guard_model = guard_model or DEFAULT_GUARD_MODEL
        self._api_key = api_key
        self._api_base = api_base
        self._guard_prompt_obj = guard_prompt_obj
        self._guard_role_play_prompt_obj = guard_role_play_prompt_obj
        self._tool_generative_prompt_obj = tool_generative_prompt_obj
        self._tool_selective_prompt_obj = tool_selective_prompt_obj
        self._tool_retry_prompt_obj = tool_retry_prompt_obj
        self._tool_connector_retry_prompt_obj = tool_connector_retry_prompt_obj
        self._module_memory = module_memory
        self._agent_name = (agent_name or "").strip() or "guardrails"
        self._next_agent = next_agent
        self._next_agent_name = getattr(next_agent, "_agent_name", None) if next_agent else None
        self._handed_off = False
        self._tool_names = list(tool_names) if tool_names else []
        self._global_memory = global_memory
        self._system_prompt = system_prompt or ""
        self._next_agent_prompt = getattr(next_agent, "_system_prompt", None) if next_agent else None
        self._node_id = node_id or ""
        self._question_id = question_id or ""
        self._retry_compute_fn = retry_compute_fn
        self._next_node_id = (next_node_id or "").strip() if next_node_id else ""
        self._next_question_id = (next_question_id or "").strip() if next_question_id else ""
        self._module_type = (module_type or "").strip()
        self._role_play_scenario = (role_play_scenario or "").strip()
        self._custom_handoff_type = (custom_handoff_type or "").strip()
        self._frontend_mode = "interview"
        self._frontend_payload = None
        self._intro_paraphrase_first_question = bool(intro_paraphrase_first_question)
        self._tts_voice_id = (tts_voice_id or "").strip() or None
        self._tts_voice_applied = False
        self._tts_restore_emitted = False
        self._emit_langfuse_merged_connector_intro = bool(emit_langfuse_merged_connector_intro)
        self._merged_connector_intro_trace_text = (merged_connector_intro_trace_text or "").strip()
        rp_labels = (
            {k: v.strip() for k, v in langfuse_role_play_prompt_labels.items() if isinstance(v, str) and v.strip()}
            if langfuse_role_play_prompt_labels
            else None
        )
        self._langfuse_role_play_prompt_labels = rp_labels or None
        self._role_play_opening_llm_usage = (
            dict(role_play_opening_llm_usage) if role_play_opening_llm_usage else None
        )
        self._role_play_opening_system_prompt = (role_play_opening_system_prompt or "").strip()
        self._defer_role_play_opening_langfuse_trace = bool(defer_role_play_opening_langfuse_trace)
        self._information_available_to_agent = (information_available_to_agent or "").strip()
        if self._module_type == "role_play" and self._langfuse_role_play_prompt_labels:
            self._langfuse_prompt_label = (
                self._langfuse_role_play_prompt_labels.get("prompt_label")
                or module_prompt_label("role_play")
            )
            self._langfuse_tool_usage_label = None
            self._langfuse_acknowledgement_instructions_label = None
            self._langfuse_connector_instructions_label = None
        else: 
            self._langfuse_prompt_label = module_prompt_label(self._module_type)
            self._langfuse_tool_usage_label = LABEL_TOOL_USAGE
            self._langfuse_acknowledgement_instructions_label = LABEL_ACKNOWLEDGEMENT_INSTRUCTIONS
            cil = (langfuse_connector_instructions_label or "").strip()
            self._langfuse_connector_instructions_label = cil or None
        # ── Checkpoint state (per-question POST to dummy API) ──
        # ``_event_ts`` timestamps every event we've seen so ``_flush()`` can
        # attach start/end times to each turn in ``rawConversationDetails``.
        self._event_ts: dict[str, str] = {}
        # Event-id anchor: ids already present in ``event.history`` when this
        # wrapper first ran. Used to drop prior-question events from this
        # question's slice.
        self._known_event_ids_at_start: set[str] | None = None
        # Content-fingerprint anchor: agent-text CONTENTS emitted before this
        # wrapper started. Necessary because local-derived AgentTextSent
        # events (see ``src/db/serialize.py::_local_event_to_history_event``)
        # get fresh random event_ids on every rebuild, so event-id filtering
        # alone leaks prior questions' agent text into this window. Agent
        # openings/followups are unique per question so content matching is
        # safe here (we do NOT content-filter user text).
        self._known_agent_text_content_at_start: set[str] | None = None
        # Whether process() has already merged event.history event_ids into
        # the anchor. See the augment-on-first-call block in process().
        self._anchor_augmented_from_history: bool = False
        # Positional boundary anchor: event_id of the harness event that
        # triggered the PREVIOUS wrapper's handoff (typically that wrapper's
        # ``UserTurnEnded``). Non-AgentTextSent events keep stable event_ids
        # across SDK reprocessing (see
        # ``line.voice_agent_app._get_processed_history``: only AgentTextSent
        # gets fresh ids on each rebuild). Finding this boundary id inside
        # ``merged`` and slicing after it gives this question's window
        # WITHOUT relying on the fragile fingerprint filters (which miss
        # coalesced multi-turn AgentTextSent events, e.g. connector intro +
        # Q1 opening merged into one event).
        self._boundary_event_id: str | None = None

    def _guard_prompt_label(self) -> str:
        if self._module_type == "role_play" and self._role_play_scenario:
            return LABEL_GUARD_CLASSIFY_ROLE_PLAY
        return LABEL_GUARD_CLASSIFY

    def _bind_langfuse_to_inner(self, env: Any) -> None:
        """Attach Langfuse env and prompt labels for agent_turn / input_guard spans."""
        from src.llm_usage_capture import bind_langfuse_to_llm_agent

        bind_langfuse_to_llm_agent(
            self._inner,
            env,
            agent_name=self._agent_name or "",
            prompt_preview=self._system_prompt or "",
            prompt_label=self._langfuse_prompt_label,
            tool_usage_label=self._langfuse_tool_usage_label,
            acknowledgement_instructions_label=self._langfuse_acknowledgement_instructions_label,
            connector_instructions_label=self._langfuse_connector_instructions_label,
            role_play_prompt_labels=self._langfuse_role_play_prompt_labels,
        )
        set_role_play_prompt_labels_on_env(env, self._langfuse_role_play_prompt_labels)
        set_agent_prompt_labels_on_env(
            env,
            prompt_label=self._langfuse_prompt_label,
            tool_usage_label=self._langfuse_tool_usage_label,
            acknowledgement_instructions_label=self._langfuse_acknowledgement_instructions_label,
            connector_instructions_label=self._langfuse_connector_instructions_label,
        )

    def _langfuse_intro_trace_labels(self) -> dict[str, str]:
        """Prompt label metadata for merged-connector intro ``call_turn`` spans."""
        if self._langfuse_role_play_prompt_labels:
            return dict(self._langfuse_role_play_prompt_labels)
        out: dict[str, str] = {}
        if self._langfuse_prompt_label:
            out["prompt_label"] = self._langfuse_prompt_label
        if self._langfuse_tool_usage_label:
            out["tool_usage_label"] = self._langfuse_tool_usage_label
        if self._langfuse_acknowledgement_instructions_label:
            out["acknowledgement_instructions_label"] = self._langfuse_acknowledgement_instructions_label
        if self._langfuse_connector_instructions_label:
            out["connector_instructions_label"] = self._langfuse_connector_instructions_label
        return out

    def _had_tts_voice_override(self) -> bool:
        return self._tts_voice_id is not None

    def _maybe_log_merged_connector_intro_trace(self, env: Any) -> None:
        """Langfuse ``call_turn`` for the first question when merged connector + question are spoken together."""
        if not self._emit_langfuse_merged_connector_intro:
            return
        intro_only = (self._merged_connector_intro_trace_text or "").strip()
        if not intro_only:
            return
        if has_current_turn_trace(env):
            abandon_open_agent_intro_trace(env)
            return
        try:
            snap = self._memory_snapshot()
            conv_hist: str | None = None
            gm = self._global_memory
            if isinstance(gm, dict):
                tx = (gm.get(KEY_INTERVIEW_TRANSCRIPT) or "").strip()
                if tx:
                    conv_hist = tx
            intro_labels = self._langfuse_intro_trace_labels()
            log_intro_trace(
                env,
                intro_only,
                agent_name=self._agent_name,
                system_prompt=self._system_prompt or "",
                llm_usage=None,
                conversation_history=conv_hist,
                global_memory=snap.get("global_memory"),
                module_memory=snap.get("module_memory"),
                role_play_prompt_labels=(
                    intro_labels if self._langfuse_role_play_prompt_labels else None
                ),
                prompt_label=intro_labels.get("prompt_label"),
                tool_usage_label=intro_labels.get("tool_usage_label"),
                acknowledgement_instructions_label=intro_labels.get(
                    "acknowledgement_instructions_label"
                ),
                connector_instructions_label=intro_labels.get("connector_instructions_label"),
            )
        except Exception:
            logger.debug("merged connector intro trace skipped", exc_info=True)

    def _maybe_log_role_play_opening_trace(self, env: Any) -> None:
        """Langfuse ``call_turn`` for role-play static ``introduction`` (build-time opener LLM)."""
        if self._module_type != "role_play":
            return
        intro = (self._current_question_intro or "").strip()
        if not intro:
            return
        if has_current_turn_trace(env):
            return
        try:
            snap = self._memory_snapshot()
            conv_hist: str | None = None
            gm = self._global_memory
            if isinstance(gm, dict):
                tx = (gm.get(KEY_INTERVIEW_TRANSCRIPT) or "").strip()
                if tx:
                    conv_hist = tx
            intro_labels = self._langfuse_intro_trace_labels()
            rp_labels = (
                intro_labels if self._langfuse_role_play_prompt_labels else None
            )
            if self._defer_role_play_opening_langfuse_trace:
                stash_role_play_opening_trace_for_wait_flag(
                    env,
                    intro_text=intro,
                    agent_name=self._agent_name,
                    llm_usage=self._role_play_opening_llm_usage,
                    system_prompt=self._role_play_opening_system_prompt or None,
                    role_play_prompt_labels=rp_labels,
                    prompt_label=intro_labels.get("prompt_label"),
                )
                return
            log_question_delivery_trace(
                env,
                intro,
                agent_name=self._agent_name,
                conversation_history=conv_hist,
                llm_usage=self._role_play_opening_llm_usage,
                system_prompt=self._role_play_opening_system_prompt or None,
                global_memory=snap.get("global_memory"),
                module_memory=snap.get("module_memory"),
                role_play_prompt_labels=rp_labels,
                prompt_label=intro_labels.get("prompt_label"),
            )
        except Exception:
            logger.debug("role_play opening intro trace skipped", exc_info=True)

    async def _maybe_yield_tts_apply_for_call_started(self) -> AsyncIterator[Any]:
        """Emit Cartesia update_call once before first inner speech for this question agent."""
        if self._tts_voice_applied or not self._had_tts_voice_override() or AgentUpdateCall is None:
            return
        self._tts_voice_applied = True
        yield AgentUpdateCall(voice_id=self._tts_voice_id)

    async def _maybe_emit_tts_restore(self) -> AsyncIterator[Any]:
        """Reset TTS to global default once when handing off away from an overridden voice."""
        if self._tts_restore_emitted or not self._had_tts_voice_override() or AgentUpdateCall is None:
            return
        self._tts_restore_emitted = True
        yield AgentUpdateCall(voice_id=TTS_VOICE_ID)

    async def _maybe_emit_tts_restore_on_handoff(self) -> AsyncIterator[Any]:
        """
        Restore default TTS when leaving a module with a voice override.

        Role-play skips this: ``acknowledgement_agent_handoff`` restores default voice
        immediately before the next agent's ``CallStarted`` so the acknowledgement can
        stay on the role-play voice.
        """
        if self._module_type == "role_play":
            return
        async for u in self._maybe_emit_tts_restore():
            yield u

    def _effective_handoff_target(self) -> Any:
        """BranchDispatchAgent resolves to the real next agent using global flow_routing."""
        na = self._next_agent
        if isinstance(na, BranchDispatchAgent):
            eff = na.get_resolved_agent()
            logger.info(
                "%s GuardedLlmAgent._effective_handoff_target agent_name=%s dispatch_id=%s "
                "flow_routing=%s resolved_child=%s",
                _FLOW_BRANCH,
                self._agent_name,
                id(na),
                _flow_routing_snapshot(self._global_memory),
                getattr(eff, "_agent_name", type(eff).__name__),
            )
            return eff
        return na

    def _retries_exhausted(self) -> bool:
        mm = self._module_memory if isinstance(self._module_memory, dict) else None
        if mm is None:
            return False

        def _at_max(count_key: str, max_key: str) -> bool:
            try:
                c = int(mm.get(count_key)) if mm.get(count_key) is not None else 0
            except (TypeError, ValueError):
                c = 0
            try:
                m = int(mm.get(max_key)) if mm.get(max_key) is not None else 0
            except (TypeError, ValueError):
                m = 0
            return m > 0 and c >= m

        return _at_max(KEY_RETRY_COUNT, KEY_RETRY_COUNT_MAX) or _at_max(
            KEY_CONNECTOR_RETRY_COUNT, KEY_CONNECTOR_RETRY_COUNT_MAX
        )

    def _yield_end_call_retry_exhaustion_error(self) -> Any:
        for ev in yield_frontend_error(410, "session", "retry_exhaustion"):
            yield ev

    def _yield_terminal_llm_error(self, exc: BaseException) -> Any:
        code, failure_id = classify_llm_failure(exc)
        for ev in yield_frontend_error(code, "llm", failure_id, force_stream=True):
            yield ev

    def _handoff_tool_span_output_extra(self, tool_name: str) -> dict[str, Any]:
        """Langfuse tool span output fields for ``next_question_*`` / ``next_section_*`` handoffs."""
        if not is_handoff_tool_name(tool_name):
            return {}
        text = agent_system_prompt_text(self._effective_handoff_target())
        return {"handoff_target_system_prompt": text} if text else {}

    def _is_handoff(self, out: Any) -> bool:
        if isinstance(out, AgentHandedOff):
            return True
        if isinstance(out, AgentToolCalled):
            return is_handoff_tool_name(getattr(out, "tool_name", "") or "")
        return False

    def _prepare_langfuse_for_handoff_tool_call(self, env: Any, out: Any) -> dict[str, Any] | None:
        """Open the Langfuse tool observation when the SDK signals a handoff via ``AgentToolCalled``."""
        if not isinstance(out, AgentToolCalled):
            return None
        tool_name = getattr(out, "tool_name", "") or ""
        tool_call_id = getattr(out, "tool_call_id", "") or ""
        tool_args = getattr(out, "tool_args", {}) or {}
        start_tool_span(
            env,
            tool_call_id=tool_call_id,
            tool_name=tool_name or "unknown",
            tool_args=tool_args,
        )
        return {"type": "tool_call", "tool_name": tool_name, "tool_args": tool_args}

    def _custom_handoff_requested(self, event: Any) -> bool:
        if not self._custom_handoff_type or UserCustomSent is None or not isinstance(event, UserCustomSent):
            return False
        meta = getattr(event, "metadata", None) or {}
        if not isinstance(meta, dict):
            return False
        return str(meta.get("type") or "").strip() == self._custom_handoff_type

    def _frontend_meta_for_agent(self, agent: Any) -> dict[str, Any]:
        return frontend_meta_for_agent(agent)

    def _handoff_metadata(self) -> dict[str, Any]:
        meta = build_frontend_handoff_metadata(
            self._next_agent,
            next_node_id=self._next_node_id or "",
            next_question_id=self._next_question_id or "",
        )
        if isinstance(self._next_agent, BranchDispatchAgent):
            logger.info(
                "%s GuardedLlmAgent._handoff_metadata agent_name=%s dispatch_id=%s meta=%s flow_routing=%s",
                _FLOW_BRANCH,
                self._agent_name,
                id(self._next_agent),
                meta,
                _flow_routing_snapshot(self._global_memory),
            )
        return meta

    def _memory_snapshot(self) -> dict[str, Any]:
        """Snapshot of module and global memory for Langfuse metadata."""
        out: dict[str, Any] = {}
        if self._module_memory is not None:
            try:
                out["module_memory"] = dict(self._module_memory)
            except Exception:
                out["module_memory"] = {}
        else:
            out["module_memory"] = {}
        if self._global_memory is not None:
            try:
                out["global_memory"] = dict(self._global_memory)
            except Exception:
                out["global_memory"] = {}
        else:
            out["global_memory"] = {}
        return out

    def _align_global_memory_cursor_for_handoff(self) -> None:
        """After handoff, ``global_memory`` still has the previous agent's cursor from turn start.

        Langfuse ``end_turn_trace`` uses ``agent_name`` of the responding (next) agent while
        ``_memory_snapshot`` copies the shared ``global_memory`` — align cursor keys so traces
        match the agent that actually spoke.
        """
        if not self._handed_off or self._next_agent is None:
            return
        gm = self._global_memory
        if not isinstance(gm, dict):
            return
        tgt = self._effective_handoff_target()
        if tgt is None:
            return
        nid = (getattr(tgt, "_node_id", None) or "").strip()
        qid = (getattr(tgt, "_question_id", None) or "").strip()
        if not nid:
            nid = (self._next_node_id or "").strip()
        if not nid and isinstance(self._next_agent, BranchDispatchAgent):
            nid = (self._next_agent.get_resolved_target_node_id() or "").strip()
        if not qid:
            qid = (self._next_question_id or "").strip()
        if nid:
            gm[KEY_CURRENT_NODE_ID] = nid
            # When handoff target is a connector/non-question node, persist null question id.
            gm[KEY_CURRENT_QUESTION_ID] = qid or None

    def _responding_agent_memory_snapshot(self) -> dict[str, Any]:
        """Memory snapshot of the agent that produced the response (self or next_agent when handed off)."""
        if self._handed_off and self._next_agent is not None:
            self._align_global_memory_cursor_for_handoff()
            tgt = self._effective_handoff_target()
            snapshot_fn = getattr(tgt, "_memory_snapshot", None)
            if callable(snapshot_fn):
                return snapshot_fn()
        return self._memory_snapshot()

    def _build_handoff_session_state(
        self, env: Any, event: Any
    ) -> tuple[str, str, dict[str, Any]] | None:
        """Build state dict for user_sessions on handoff; None if env lacks user_id_project_id or session_id.

        MongoDB persists by user_id_project_id only; env session_id is for Langfuse and tracing.
        """
        if hasattr(env, "get") and callable(env.get):
            user_id_project_id = env.get("user_id_project_id")
            session_id = env.get("session_id")
        else:
            user_id_project_id = getattr(env, "user_id_project_id", None)
            session_id = getattr(env, "session_id", None)
        if not user_id_project_id or not session_id:
            return None
        input_hist = getattr(event, "history", None) or []
        inner = getattr(self, "_inner", None)
        history_obj = getattr(inner, "history", None) if inner is not None else None
        if history_obj is not None:
            local_hist = getattr(history_obj, "_local_history", None) or []
            current_id = getattr(history_obj, "_current_event_id", "") or ""
            merged = build_full_history_for_storage(input_hist, local_hist, current_id)
        else:
            merged = build_full_history_for_storage(input_hist, [], "")
        conv_history = merged_history_to_json_safe(merged)
        if hasattr(env, "get") and callable(env.get):
            base = env.get("resumed_conv_history") or []
        else:
            base = getattr(env, "resumed_conv_history", None) or []
        full_conv_history = list(base) + conv_history
        module_memory = dict(self._module_memory) if self._module_memory else {}
        global_memory = dict(self._global_memory) if self._global_memory else {}
        next_nid = self._next_node_id or ""
        next_qid = self._next_question_id or ""
        if isinstance(self._next_agent, BranchDispatchAgent):
            next_nid = self._next_agent.get_resolved_target_node_id() or next_nid
            next_qid = ""
        state = {
            "conv_history": full_conv_history,
            "module_memory": module_memory,
            "global_memory": global_memory,
            "node_id": next_nid,
            "question_id": next_qid,
        }
        if isinstance(self._next_agent, BranchDispatchAgent):
            logger.info(
                "%s GuardedLlmAgent._build_handoff_session_state agent_name=%s dispatch_id=%s "
                "persist_node_id=%s question_id=%s flow_routing_in_state=%s",
                _FLOW_BRANCH,
                self._agent_name,
                id(self._next_agent),
                next_nid,
                next_qid,
                (global_memory.get(KEY_FLOW_ROUTING) if isinstance(global_memory, dict) else None),
            )
        return (str(user_id_project_id), str(session_id), state)

    def _schedule_handoff_session_write(
        self,
        user_id_project_id: str,
        session_id: str,
        state: dict[str, Any],
        env: Any,
    ) -> None:
        """Run update_session_state in the background so handoff does not block the agent stream.

        Writes append or update the last element of the state's snapshot list for this user_project.
        """

        async def _run() -> None:
            await update_session_state(user_id_project_id, session_id, state, env=env)

        def _on_done(t: asyncio.Task[None]) -> None:
            if t.cancelled():
                return
            exc = t.exception()
            if exc is not None:
                logger.error(
                    "GuardedLlmAgent handoff MongoDB write failed: %s",
                    exc,
                    exc_info=exc,
                )

        task = asyncio.create_task(_run())
        task.add_done_callback(_on_done)

    async def _persist_session_state_on_handoff(self, env: Any, event: Any) -> None:
        """Build handoff snapshot and write to Mongo. Default: background task; HANDOFF_SESSION_SYNC_MONGO=1 awaits."""
        built = self._build_handoff_session_state(env, event)
        if built is None:
            return
        uid, sid, state = built
        if os.getenv("HANDOFF_SESSION_SYNC_MONGO", "").lower() in ("1", "true", "yes"):
            await update_session_state(uid, sid, state, env=env)
            return
        self._schedule_handoff_session_write(uid, sid, state, env)

    async def _emit_checkpoint_on_handoff(
        self, env: Any, event: Any
    ) -> AsyncIterator[Any]:
        """Build checkpoint JSON and POST to dummy API.

        Yields an ``AgentSendText`` filler message if the POST does not
        complete within a 5s soft budget, and cancels the POST if it
        exceeds a 30s hard budget. This is an async generator so the
        caller can splice the filler into its own agent stream via
        ``async for filler in _emit_checkpoint_on_handoff(...): yield filler``.
        """
        from src.checkpoint_emitter import (
            build_checkpoint_payload,
            emit_checkpoint,
            get_filler_text,
        )

        # session id + call metadata (same pattern as _build_handoff_session_state)
        if hasattr(env, "get") and callable(env.get):
            session_id = env.get("session_id") or ""
            call_metadata = env.get("call_metadata")
        else:
            session_id = getattr(env, "session_id", "") or ""
            call_metadata = getattr(env, "call_metadata", None)

        # Merge harness history (event.history) with inner LlmAgent's local history
        # so agent turns are included — same trick production uses for Mongo persistence.
        input_hist = getattr(event, "history", None) or []
        inner = getattr(self, "_inner", None)
        history_obj = getattr(inner, "history", None) if inner is not None else None
        if history_obj is not None:
            local_hist = getattr(history_obj, "_local_history", None) or []
            current_id = getattr(history_obj, "_current_event_id", "") or ""
            try:
                merged = build_full_history_for_storage(input_hist, local_hist, current_id)
            except Exception:
                merged = list(input_hist)
        else:
            merged = list(input_hist)

        # Stamp any events we haven't stamped yet (e.g. agent turns just produced).
        now_iso = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        for e in merged:
            eid = getattr(e, "event_id", None)
            if eid and eid not in self._event_ts:
                self._event_ts[eid] = now_iso

        # Slice: keep only events from THIS question's window.
        #
        # Preferred: positional boundary. The previous wrapper's handoff
        # event (typically its ``UserTurnEnded``) has a stable event_id
        # because the SDK's ``_get_processed_history`` only regenerates
        # ``AgentTextSent`` events with fresh ids — all other event
        # types (``UserTurnEnded``, ``UserTextSent``, ``CallStarted``,
        # ``AgentToolCalled``, ...) are passed through untouched. So we
        # find that boundary id inside ``merged`` and take everything
        # AFTER it. This is immune to the two failure modes of the
        # fingerprint filters below.
        #
        # Fingerprint fallback (used only when the boundary anchor is
        # unset — i.e. the first question of a call): drop events whose
        # event_id was already present when this wrapper started, and
        # drop AgentTextSent events whose ``.content`` matches a prior
        # agent text. Both filters fail for the coalesced AgentTextSent
        # events the SDK produces (fresh ids each rebuild, coalesced
        # content that concatenates connector intro + question opening
        # so exact-match content lookups miss). We keep them as a
        # last-resort defensive layer only.
        question_window: list[Any] = []
        if self._boundary_event_id:
            boundary_idx: int | None = None
            for idx, e in enumerate(merged):
                if getattr(e, "event_id", None) == self._boundary_event_id:
                    boundary_idx = idx
                    break
            if boundary_idx is not None:
                question_window = list(merged[boundary_idx + 1 :])
        if not question_window:
            known = self._known_event_ids_at_start or set()
            known_content = self._known_agent_text_content_at_start or set()
            for e in merged:
                eid = getattr(e, "event_id", None)
                if eid and eid in known:
                    continue
                if known_content and isinstance(e, AgentTextSent):
                    content_val = getattr(e, "content", None) or ""
                    if content_val in known_content:
                        continue
                question_window.append(e)

        # Compute THIS question's own agent-text contents from the inner
        # LLM's local history. We concatenate per trigger event_id
        # because ``build_full_history_for_storage`` groups local
        # AgentSendText slices by trigger and concatenates them into ONE
        # AgentTextSent per trigger — so the fingerprint must match the
        # concatenated form, not the individual chunks.
        own_agent_texts: set[str] = set()
        if history_obj is not None:
            grouped: dict[str, list[str]] = {}
            for eid, e in local_hist:
                if isinstance(e, AgentSendText):
                    txt = getattr(e, "text", None)
                    if txt:
                        grouped.setdefault(eid, []).append(txt)
            for texts in grouped.values():
                if texts:
                    own_agent_texts.add("".join(texts))

        # Cumulative content set = everything known before this wrapper
        # started PLUS this wrapper's own agent texts. This is what
        # downstream wrappers need to filter out.
        cumulative_content = (self._known_agent_text_content_at_start or set()) | own_agent_texts

        input_guard_str = None
        if isinstance(self._module_memory, dict):
            input_guard_str = self._module_memory.get(MODULE_MEMORY_KEY_INPUT_GUARD_RESPONSE)

        payload = build_checkpoint_payload(
            session_id=str(session_id),
            call_metadata=call_metadata if isinstance(call_metadata, dict) else None,
            node_id=self._node_id,
            question_id=self._question_id,
            module_type=self._module_type,
            module_memory=self._module_memory,
            global_memory=self._global_memory,
            question_history_slice=question_window,
            event_ts_map=self._event_ts,
            input_guard_str=input_guard_str,
            cumulative_history_slice=merged,
        )

        # Seed the NEXT GuardedLlmAgent's anchor with the event_ids from
        # ``input_hist`` (the harness-committed history). Only these ids
        # are stable across rebuilds. Also seed the content anchor with
        # the cumulative set of agent texts emitted up to (and including)
        # this question. Additionally seed the POSITIONAL boundary anchor
        # with the event_id of THIS handoff event (usually our
        # ``UserTurnEnded``): non-AgentTextSent events keep stable ids
        # across SDK reprocessing so the next wrapper can locate this
        # boundary inside its ``merged`` history and slice everything
        # AFTER it — a clean cut that survives the coalescing that breaks
        # the fingerprint filters.
        # Walk the ``_next_agent`` chain because between sections there's
        # a connector agent (which has no ``_known_event_ids_at_start``);
        # without walking, the first question of every non-first section
        # would slice the ENTIRE session and take Q1's opening exchange
        # instead of its own.
        boundary_event_id = getattr(event, "event_id", None) or ""
        nxt = self._next_agent
        while nxt is not None:
            if hasattr(nxt, "_known_event_ids_at_start"):
                if getattr(nxt, "_known_event_ids_at_start", None) is None:
                    nxt._known_event_ids_at_start = {
                        eid
                        for eid in (getattr(e, "event_id", None) for e in input_hist)
                        if eid
                    }
                if hasattr(nxt, "_known_agent_text_content_at_start") and getattr(
                    nxt, "_known_agent_text_content_at_start", None
                ) is None:
                    nxt._known_agent_text_content_at_start = set(cumulative_content)
                if (
                    boundary_event_id
                    and hasattr(nxt, "_boundary_event_id")
                    and getattr(nxt, "_boundary_event_id", None) is None
                ):
                    nxt._boundary_event_id = boundary_event_id
                break
            nxt = getattr(nxt, "_next_agent", None)

        # Blocking-with-filler: soft 5s budget, hard 30s budget.
        # ``asyncio.shield`` prevents the timeout from cancelling the
        # underlying POST; we only cancel on the hard budget.
        task = asyncio.create_task(emit_checkpoint(payload))
        try:
            await asyncio.wait_for(asyncio.shield(task), timeout=5.0)
        except asyncio.TimeoutError:
            if not task.done():
                filler_line = get_filler_text()
                logger.info(
                    "checkpoint POST >5s; playing filler and waiting up to 25s more (line=%r)",
                    filler_line[:80],
                )
                yield AgentSendText(text=filler_line)
                try:
                    await asyncio.wait_for(task, timeout=25.0)
                except asyncio.TimeoutError:
                    logger.warning(
                        "checkpoint POST exceeded 30s hard budget; cancelling"
                    )
                    task.cancel()

    def _find_inner_llm_agent(self) -> Any | None:
        """Walk ``_inner`` chain (e.g. RelevanceGatedAgent) to the ``LlmAgent``."""
        cur: Any = getattr(self, "_inner", None)
        visited: set[int] = set()
        while cur is not None and id(cur) not in visited:
            visited.add(id(cur))
            if getattr(cur, "__class__", type(cur)).__name__ == "LlmAgent":
                return cur
            nxt = getattr(cur, "_inner", None)
            if nxt is None:
                nxt = getattr(cur, "_llm_agent", None)
            cur = nxt
        return None

    def _append_handoff_instruction_to_inner_system_prompt(self, instruction: str) -> None:
        """Append urgent handoff text to inner ``LlmAgent`` system prompt and mirror on ``self``."""
        text = (instruction or "").strip()
        if not text:
            return
        llm = self._find_inner_llm_agent()
        if llm is None:
            return
        base_cfg: LlmConfig | None = getattr(llm, "_config", None)
        if base_cfg is None:
            return
        suffix = f"\n\n[URGENT — follow on your next turn]\n{text}"
        new_sys = (getattr(base_cfg, "system_prompt", None) or "") + suffix
        llm.set_config(replace(base_cfg, system_prompt=new_sys))
        self._system_prompt = new_sys

    def _content_policy_fallback_tool_name(self) -> str:
        return content_policy_fallback_tool_name(self._module_type, self._tool_names)

    def _role_play_retries_exhausted(self) -> bool:
        if self._content_policy_fallback_tool_name() == "ask_retry_role_play":
            return role_play_retries_exhausted(self._module_memory)
        retry_count, retry_max = self._content_policy_retry_count_and_max()
        return retry_max > 0 and retry_count >= retry_max

    def _begin_role_play_turn_if_needed(self) -> None:
        if self._module_type == "role_play":
            begin_role_play_user_turn(self._module_memory)

    def _end_role_play_turn_if_needed(self) -> None:
        if self._module_type == "role_play":
            end_role_play_user_turn(self._module_memory)

    def _content_policy_retry_count_and_max(self) -> tuple[int, int]:
        mm = self._module_memory if isinstance(self._module_memory, dict) else None
        if mm is None:
            return 0, 0
        if self._content_policy_fallback_tool_name() == "ask_retry_role_play":
            count_key = KEY_ROLE_PLAY_RETRY_COUNT
            max_key = KEY_ROLE_PLAY_RETRY_COUNT_MAX
        else:
            count_key = KEY_RETRY_COUNT
            max_key = KEY_RETRY_COUNT_MAX
        try:
            retry_count = int(mm.get(count_key)) if mm.get(count_key) is not None else 0
        except (TypeError, ValueError):
            retry_count = 0
        try:
            retry_max = int(mm.get(max_key)) if mm.get(max_key) is not None else 0
        except (TypeError, ValueError):
            retry_max = 0
        return retry_count, retry_max

    def _maybe_append_content_policy_handoff_instruction(self, retries_exhausted: bool) -> None:
        mm = self._module_memory if isinstance(self._module_memory, dict) else None
        if (
            retries_exhausted
            and self._next_agent is not None
            and mm is not None
            and not mm.get(KEY_CONTENT_POLICY_HANDOFF_INSTR_APPLIED)
        ):
            mm[KEY_CONTENT_POLICY_HANDOFF_INSTR_APPLIED] = True
            self._append_handoff_instruction_to_inner_system_prompt(
                _CONTENT_POLICY_EXHAUSTED_HANDOFF_INSTRUCTION
            )
            logger.info(
                "%s content_policy_fallback: retry_count >= retry_count_max; appended handoff instruction to inner system prompt",
                _FLOW_BRANCH,
            )

    async def _delegate_content_policy_fallback_to_inner(
        self,
        env: Any,
        event: Any,
        *,
        user_text: str | None,
        classification: str | None,
        cp_tool: str,
        _inner_turn_start: float,
    ) -> AsyncIterator[Any]:
        """Run module retry tool, inject its result into inner LLM context, and stream the response."""
        tool_call_id, tool_args, tool_result = await execute_content_policy_module_tool(
            env,
            tool_name=cp_tool,
            user_response=user_text or "",
            retry_compute_fn=self._retry_compute_fn,
            module_memory=self._module_memory,
            global_memory=self._global_memory,
            model=self._guard_model,
            api_key=self._api_key,
            api_base=self._api_base,
        )
        retry_count, retry_max = self._content_policy_retry_count_and_max()
        retries_exhausted = self._role_play_retries_exhausted()
        yield AgentSendCustom(
            metadata={
                "type": "tool_call",
                "tool_name": cp_tool,
                "tool_args": tool_args,
            }
        )
        yield AgentSendCustom(
            metadata={
                "type": "tool_returned",
                "tool_name": cp_tool,
                "result": tool_result or "",
            }
        )
        tool_context = [
            AgentToolCalled(
                tool_call_id=tool_call_id,
                tool_name=cp_tool,
                tool_args=tool_args,
            ),
            AgentToolReturned(
                tool_call_id=tool_call_id,
                tool_name=cp_tool,
                tool_args=tool_args,
                result=tool_result,
            ),
        ]
        event_to_send = _prepend_duration_to_event(env, event)
        if classification:
            event_to_send = _prepend_input_guard_to_event(
                event_to_send,
                f"Classification: {classification}.",
            )
        self._bind_langfuse_to_inner(env)
        agent_chunks: list[str] = []
        sent_speaking = False
        streamed_agent_transcript = False
        logger.warning(
            "%s LiteLLM content policy violation; delegating to inner LLM after %s.",
            _FLOW_BRANCH,
            cp_tool,
        )
        try:
            async for out in self._inner.process(env, event_to_send, context=tool_context):
                if self._is_handoff(out):
                    _tc_meta = self._prepare_langfuse_for_handoff_tool_call(env, out)
                    if _tc_meta is not None:
                        yield AgentSendCustom(metadata=_tc_meta)
                    async for u in self._maybe_emit_tts_restore_on_handoff():
                        yield u
                    self._handed_off = True
                    await self._persist_session_state_on_handoff(env, event)
                    async for filler in self._emit_checkpoint_on_handoff(env, event):
                        yield filler
                elif isinstance(out, AgentToolCalled):
                    tn = getattr(out, "tool_name", "") or ""
                    tcid = getattr(out, "tool_call_id", "") or ""
                    targs = getattr(out, "tool_args", {}) or {}
                    if tn == "end_call" and self._retries_exhausted():
                        for err_ev in self._yield_end_call_retry_exhaustion_error():
                            yield err_ev
                    start_tool_span(
                        env,
                        tool_call_id=tcid,
                        tool_name=tn or "unknown",
                        tool_args=targs,
                    )
                    yield AgentSendCustom(
                        metadata={
                            "type": "tool_call",
                            "tool_name": tn or "",
                            "tool_args": targs or {},
                        }
                    )
                elif isinstance(out, AgentToolReturned):
                    tcid = getattr(out, "tool_call_id", "") or ""
                    tn = getattr(out, "tool_name", "unknown")
                    targs = getattr(out, "tool_args", {}) or {}
                    result = getattr(out, "result", "") or ""
                    tool_prompt = _get_tool_prompt_for_span(self, tn)
                    tool_llm_usage = None
                    if self._module_memory:
                        tool_llm_usage = self._module_memory.pop(MODULE_MEMORY_KEY_LAST_TOOL_LLM_USAGE, None)
                    add_tool_span(
                        env,
                        tool_name=tn,
                        tool_args=targs,
                        result=result,
                        tool_prompt=tool_prompt,
                        output_extra={
                            "from_guard": False,
                            **self._handoff_tool_span_output_extra(tn),
                        },
                        llm_usage=tool_llm_usage,
                        tool_call_id=tcid,
                    )
                    yield AgentSendCustom(
                        metadata={
                            "type": "tool_returned",
                            "tool_name": tn or "",
                            "result": result or "",
                        }
                    )
                elif isinstance(out, AgentSendText):
                    text = getattr(out, "text", None) or str(out)
                    agent_chunks.append(text)
                    if not sent_speaking:
                        if record_agent_turn_started(env) and LogMetric is not None:
                            yield LogMetric(name="agentstartedspeaking", value=float(time.time()))
                        yield AgentSendCustom(
                            metadata={"type": "agent_state", "state": "speaking"}
                        )
                        sent_speaking = True
                    if text:
                        streamed_agent_transcript = True
                        yield AgentSendCustom(
                            metadata={
                                "type": "transcript",
                                "role": "agent",
                                "text": text,
                                "partial": True,
                            }
                        )
                yield out
        except BaseException as e:
            if not is_content_policy_violation(e):
                for err_ev in self._yield_terminal_llm_error(e):
                    yield err_ev
                raise
            msg = get_content_policy_fallback_message()
            logger.warning(
                "%s inner LLM content policy after %s; speaking static fallback.",
                _FLOW_BRANCH,
                cp_tool,
            )
            if record_agent_turn_started(env) and LogMetric is not None:
                yield LogMetric(name="agentstartedspeaking", value=float(time.time()))
            yield AgentSendCustom(metadata={"type": "agent_state", "state": "speaking"})
            yield AgentSendText(text=msg)
            agent_chunks = [msg]
            streamed_agent_transcript = False
            sent_speaking = True
        snap = self._responding_agent_memory_snapshot()
        if self._handed_off and self._next_agent is not None:
            _t = self._effective_handoff_target()
            responding_agent = getattr(_t, "_agent_name", None) or self._next_agent_name
            responding_prompt = getattr(_t, "_system_prompt", None) or self._next_agent_prompt
        else:
            responding_agent = self._agent_name
            responding_prompt = self._system_prompt
        clear_langfuse_env_from_agent(self._inner)
        agent_usage = _agent_usage_from_inner(self._inner, env)
        if self._global_memory is not None:
            sync_interview_transcript_from_merged_history(self._global_memory, event, self._inner)
            if not (self._global_memory.get(KEY_INTERVIEW_TRANSCRIPT) or "").strip() and agent_chunks:
                append_interview_transcript_turn(
                    self._global_memory,
                    user_text=user_text or "",
                    agent_text=join_speech_chunks(agent_chunks),
                )
        if streamed_agent_transcript:
            yield AgentSendCustom(
                metadata={"type": "transcript", "role": "agent", "text": "", "partial": False}
            )
        elif agent_chunks:
            full_text = join_speech_chunks(agent_chunks)
            if full_text:
                yield AgentSendCustom(
                    metadata={
                        "type": "transcript",
                        "role": "agent",
                        "text": full_text,
                        "partial": False,
                    }
                )
        if agent_chunks:
            full_text = join_speech_chunks(agent_chunks)
            if full_text:
                log_agent_turn(full_text, source="guarded_agent_content_policy_module_delegate")
                finish_agent_turn_trace(
                    env,
                    responding_agent or "",
                    responding_prompt or "",
                    full_text,
                    agent_usage,
                )
                end_turn_trace(
                    env,
                    response=full_text,
                    agent_name=responding_agent,
                    classification=classification,
                    global_memory=snap.get("global_memory"),
                    module_memory=snap.get("module_memory"),
                    conversation_history=conversation_history_from_agent(event, self._inner),
                )
        _inner_turn_ms = (time.perf_counter() - _inner_turn_start) * 1000.0
        if LogMetric is not None:
            yield LogMetric(name="agent_turn_ms", value=float(_inner_turn_ms))
        self._end_role_play_turn_if_needed()
        self._maybe_append_content_policy_handoff_instruction(retries_exhausted)

    async def _emit_content_policy_fallback(
        self,
        env: Any,
        event: Any,
        *,
        user_text: str | None,
        classification: str | None,
        _inner_turn_start: float,
    ) -> AsyncIterator[Any]:
        """
        Cartesia pattern: on LiteLLM content-policy failure, speak a contextual retry line
        (Retry_Tool / injection) instead of letting the exception end the call.
        """
        cp_tool = self._content_policy_fallback_tool_name()
        retries_exhausted = self._role_play_retries_exhausted()
        if cp_tool in ("ask_retry_role_play", "accept_candidate_question"):
            async for out in self._delegate_content_policy_fallback_to_inner(
                env,
                event,
                user_text=user_text,
                classification=classification,
                cp_tool=cp_tool,
                _inner_turn_start=_inner_turn_start,
            ):
                yield out
            return
        if cp_tool == "ask_retry" and not retries_exhausted:
            increment_retry_count_on_content_policy_fallback(self._module_memory)
        cp_ask_retry_args = content_policy_ask_retry_tool_args(user_text or "")
        yield AgentSendCustom(
            metadata={
                "type": "tool_call",
                "tool_name": "ask_retry",
                "tool_args": cp_ask_retry_args,
            }
        )
        msg = await generate_injection_retry_spoken_line_with_ask_retry_span(
            env,
            user_response=user_text or "",
            model=self._guard_model,
            api_key=self._api_key,
            api_base=self._api_base,
            retry_prompt_obj=self._tool_retry_prompt_obj,
            global_memory=self._global_memory,
            module_memory=self._module_memory,
            information_available_to_agent=self._information_available_to_agent,
            agent_id=self._agent_name or "",
            tool_prompt_for_span=lambda: _get_tool_prompt_for_span(self, cp_tool),
            tool_name=cp_tool,
            retry_compute_fn=self._retry_compute_fn,
        )
        yield AgentSendCustom(
            metadata={
                "type": "tool_returned",
                "tool_name": "ask_retry",
                "result": msg or "",
            }
        )
        logger.warning(
            "%s LiteLLM content policy violation; speaking fallback (not user-facing error).",
            _FLOW_BRANCH,
        )
        if record_agent_turn_started(env) and LogMetric is not None:
            yield LogMetric(name="agentstartedspeaking", value=float(time.time()))
        yield AgentSendCustom(metadata={"type": "agent_state", "state": "speaking"})
        yield AgentSendText(text=msg)
        clear_langfuse_env_from_agent(self._inner)
        agent_usage = _agent_usage_from_inner(self._inner, env)
        if self._global_memory is not None:
            sync_interview_transcript_from_merged_history(self._global_memory, event, self._inner)
            if not (self._global_memory.get(KEY_INTERVIEW_TRANSCRIPT) or "").strip():
                append_interview_transcript_turn(
                    self._global_memory,
                    user_text=user_text or "",
                    agent_text=msg,
                )
        yield AgentSendCustom(
            metadata={"type": "transcript", "role": "agent", "text": msg, "partial": False}
        )
        log_agent_turn(msg, source="guarded_agent_content_policy_fallback")
        self._end_role_play_turn_if_needed()
        snap = self._responding_agent_memory_snapshot()
        if self._handed_off and self._next_agent is not None:
            _t = self._effective_handoff_target()
            responding_agent = getattr(_t, "_agent_name", None) or self._next_agent_name
            responding_prompt = getattr(_t, "_system_prompt", None) or self._next_agent_prompt
        else:
            responding_agent = self._agent_name
            responding_prompt = self._system_prompt
        finish_agent_turn_trace(
            env,
            responding_agent or "",
            responding_prompt or "",
            msg,
            agent_usage,
        )
        end_turn_trace(
            env,
            response=msg,
            agent_name=responding_agent,
            classification=classification,
            global_memory=snap.get("global_memory"),
            module_memory=snap.get("module_memory"),
            conversation_history=conversation_history_from_agent(event, self._inner),
        )
        _inner_turn_ms = (time.perf_counter() - _inner_turn_start) * 1000.0
        if LogMetric is not None:
            yield LogMetric(name="agent_turn_ms", value=float(_inner_turn_ms))
        self._maybe_append_content_policy_handoff_instruction(retries_exhausted)

    async def _process_user_turn_silence_timeout(self, env: Any, event: Any) -> AsyncIterator[Any]:
        """No input_guard LLM call: inner agent handles ``silence_timeout`` (e.g. ``ask_retry`` or QnA tools)."""
        self._begin_role_play_turn_if_needed()
        rc = None
        rmax = None
        if isinstance(self._module_memory, dict):
            rc = self._module_memory.get(KEY_RETRY_COUNT)
            rmax = self._module_memory.get(KEY_RETRY_COUNT_MAX)
        silence_cartesia_log.info(
            "silence_guarded_llm_turn_begin agent_name=%r node_id=%r question_id=%r "
            "retry_count=%s retry_count_max=%s %s",
            self._agent_name,
            self._node_id,
            self._question_id,
            rc,
            rmax,
            silence_log_context(env),
        )
        user_text = SILENCE_TIMEOUT_TRACE_INPUT
        classification = "silence_timeout"
        current_interview_question = _get_last_agent_turn_from_history(event)
        if not has_current_turn_trace(env):
            start_turn_trace(env, user_text, agent_name=self._agent_name)
        refresh_conversation_history_on_env(env, event, self._inner)
        add_input_guard_span(
            env,
            "(skipped — server silence timeout; classifier not run)",
            {
                "classification": classification,
                "reason": "No user response within the configured silence window after the agent finished speaking.",
            },
            user_text=user_text,
            agent_name=self._agent_name or "",
            llm_usage=None,
        )
        log_user_turn(user_text, classification=classification, source="guarded_agent_silence_timeout")
        if self._module_memory is not None and isinstance(self._module_memory, dict):
            self._module_memory[MODULE_MEMORY_KEY_INPUT_GUARD_RESPONSE] = "Classification: silence_timeout."
            self._module_memory[KEY_LAST_AGENT_TEXT] = current_interview_question or ""
        duration_sec = _get_env_duration(env)
        if self._module_memory is not None and duration_sec is not None:
            self._module_memory[KEY_LAST_USER_SPEAK_DURATION_SEC] = duration_sec
        if self._global_memory is not None and isinstance(self._global_memory, dict):
            self._global_memory[KEY_CURRENT_NODE_ID] = self._node_id or ""
            self._global_memory[KEY_CURRENT_QUESTION_ID] = self._question_id or ""
        self._bind_langfuse_to_inner(env)
        event_base = _create_modified_user_turn_ended("(empty or silence)", event)
        event_to_send = _prepend_duration_to_event(env, event_base)
        event_to_send = _prepend_input_guard_to_event(event_to_send, "Classification: silence_timeout.")
        agent_chunks: list[str] = []
        sent_speaking = False
        streamed_agent_transcript = False
        _inner_turn_start = time.perf_counter()
        try:
            async for out in self._inner.process(env, event_to_send):  # silence_timeout inner path
                if self._is_handoff(out):
                    _tc_meta = self._prepare_langfuse_for_handoff_tool_call(env, out)
                    if _tc_meta is not None:
                        yield AgentSendCustom(metadata=_tc_meta)
                    async for u in self._maybe_emit_tts_restore_on_handoff():
                        yield u
                    self._handed_off = True
                    if isinstance(self._next_agent, BranchDispatchAgent):
                        tname = (
                            getattr(out, "tool_name", "")
                            if isinstance(out, AgentToolCalled)
                            else type(out).__name__
                        )
                        silence_cartesia_log.info(
                            "silence_guarded_llm_handoff_signal agent_name=%r tool_or_event=%r %s",
                            self._agent_name,
                            tname,
                            silence_log_context(env),
                        )
                        logger.info(
                            "%s GuardedLlmAgent handoff_detected (silence_timeout path) agent_name=%s "
                            "dispatch_id=%s signal=%s flow_routing=%s",
                            _FLOW_BRANCH,
                            self._agent_name,
                            id(self._next_agent),
                            tname,
                            _flow_routing_snapshot(self._global_memory),
                        )
                    await self._persist_session_state_on_handoff(env, event)
                    async for filler in self._emit_checkpoint_on_handoff(env, event):
                        yield filler
                    # agent_handoff custom is emitted from acknowledgement_agent_handoff after acknowledgement TTS.
                elif isinstance(out, AgentToolCalled):
                    tool_name = getattr(out, "tool_name", "") or ""
                    tool_call_id = getattr(out, "tool_call_id", "") or ""
                    tool_args = getattr(out, "tool_args", {}) or {}
                    if tool_name == "end_call" and self._retries_exhausted():
                        for err_ev in self._yield_end_call_retry_exhaustion_error():
                            yield err_ev
                    silence_cartesia_log.debug(
                        "silence_guarded_llm_tool_call tool_name=%r %s",
                        tool_name,
                        silence_log_context(env),
                    )
                    start_tool_span(
                        env,
                        tool_call_id=tool_call_id,
                        tool_name=tool_name or "unknown",
                        tool_args=tool_args,
                    )
                    yield AgentSendCustom(
                        metadata={
                            "type": "tool_call",
                            "tool_name": tool_name or "",
                            "tool_args": tool_args or {},
                        }
                    )
                elif isinstance(out, AgentToolReturned):
                    tool_call_id = getattr(out, "tool_call_id", "") or ""
                    tool_name = getattr(out, "tool_name", "unknown")
                    tool_args = getattr(out, "tool_args", {}) or {}
                    result = getattr(out, "result", "") or ""
                    silence_cartesia_log.debug(
                        "silence_guarded_llm_tool_return tool_name=%r result_len=%s %s",
                        tool_name,
                        len(result or ""),
                        silence_log_context(env),
                    )
                    tool_prompt = _get_tool_prompt_for_span(self, tool_name)
                    tool_llm_usage = None
                    if self._module_memory:
                        tool_llm_usage = self._module_memory.pop(MODULE_MEMORY_KEY_LAST_TOOL_LLM_USAGE, None)
                    if tool_llm_usage is None and getattr(self, "_global_memory", None):
                        tool_llm_usage = self._global_memory.pop(MODULE_MEMORY_KEY_LAST_TOOL_LLM_USAGE, None)
                    add_tool_span(
                        env,
                        tool_name=tool_name,
                        tool_args=tool_args,
                        result=result,
                        tool_prompt=tool_prompt,
                        output_extra={
                            "from_guard": False,
                            **self._handoff_tool_span_output_extra(tool_name),
                        },
                        llm_usage=tool_llm_usage,
                        tool_call_id=tool_call_id,
                    )
                    yield AgentSendCustom(
                        metadata={
                            "type": "tool_returned",
                            "tool_name": tool_name or "",
                            "result": result or "",
                        }
                    )
                elif isinstance(out, AgentSendText):
                    text = getattr(out, "text", None) or str(out)
                    agent_chunks.append(text)
                    if not sent_speaking:
                        if record_agent_turn_started(env) and LogMetric is not None:
                            yield LogMetric(name="agentstartedspeaking", value=float(time.time()))
                        yield AgentSendCustom(
                            metadata={"type": "agent_state", "state": "speaking"}
                        )
                        sent_speaking = True
                    if text:
                        streamed_agent_transcript = True
                        yield AgentSendCustom(
                            metadata={
                                "type": "transcript",
                                "role": "agent",
                                "text": text,
                                "partial": True,
                            }
                        )
                yield out
        except BaseException as e:
            if not is_content_policy_violation(e):
                for err_ev in self._yield_terminal_llm_error(e):
                    yield err_ev
                raise
            silence_cartesia_log.warning(
                "silence_guarded_llm_content_policy_fallback agent_name=%r %s",
                self._agent_name,
                silence_log_context(env),
            )
            async for out in self._emit_content_policy_fallback(
                env,
                event,
                user_text=user_text,
                classification=classification,
                _inner_turn_start=_inner_turn_start,
            ):
                yield out
            return
        _inner_turn_ms = (time.perf_counter() - _inner_turn_start) * 1000.0
        if LogMetric is not None:
            yield LogMetric(name="agent_turn_ms", value=float(_inner_turn_ms))
        if self._handed_off:
            _t = self._effective_handoff_target()
            responding_agent = getattr(_t, "_agent_name", None) or self._next_agent_name
            responding_prompt = getattr(_t, "_system_prompt", None) or self._next_agent_prompt
        else:
            responding_agent = self._agent_name
            responding_prompt = self._system_prompt
        snap = self._responding_agent_memory_snapshot()
        agent_usage = _agent_usage_from_inner(self._inner, env)
        clear_langfuse_env_from_agent(self._inner)
        if self._global_memory is not None:
            sync_interview_transcript_from_merged_history(self._global_memory, event, self._inner)
            if not (self._global_memory.get(KEY_INTERVIEW_TRANSCRIPT) or "").strip():
                if agent_chunks:
                    full_text_fb = join_speech_chunks(agent_chunks)
                    if full_text_fb:
                        append_interview_transcript_turn(
                            self._global_memory,
                            user_text="(silence)",
                            agent_text=full_text_fb,
                        )
        if streamed_agent_transcript:
            yield AgentSendCustom(
                metadata={"type": "transcript", "role": "agent", "text": "", "partial": False}
            )
        elif agent_chunks:
            full_text = join_speech_chunks(agent_chunks)
            if full_text:
                yield AgentSendCustom(
                    metadata={
                        "type": "transcript",
                        "role": "agent",
                        "text": full_text,
                        "partial": False,
                    }
                )
        if agent_chunks:
            full_text = join_speech_chunks(agent_chunks)
            if full_text:
                log_agent_turn(full_text, source="guarded_agent_silence_timeout")
                finish_agent_turn_trace(
                    env,
                    responding_agent or "",
                    responding_prompt or "",
                    full_text,
                    agent_usage,
                )
                end_turn_trace(
                    env,
                    response=full_text,
                    agent_name=responding_agent,
                    classification=classification,
                    global_memory=snap.get("global_memory"),
                    module_memory=snap.get("module_memory"),
                    conversation_history=conversation_history_from_agent(event, self._inner),
                )
        else:
            finish_agent_turn_trace(
                env,
                responding_agent or "",
                responding_prompt or "",
                "",
                agent_usage,
            )
            end_turn_trace(
                env,
                response="",
                agent_name=responding_agent,
                classification=classification,
                global_memory=snap.get("global_memory"),
                module_memory=snap.get("module_memory"),
                conversation_history=conversation_history_from_agent(event, self._inner),
            )
        self._end_role_play_turn_if_needed()
        full_joined = join_speech_chunks(agent_chunks)
        rc_after = None
        if isinstance(self._module_memory, dict):
            rc_after = self._module_memory.get(KEY_RETRY_COUNT)
        silence_cartesia_log.info(
            "silence_guarded_llm_turn_end agent_name=%r handed_off=%s agent_text_len=%s "
            "retry_count_after=%s inner_turn_ms=%.1f %s",
            self._agent_name,
            self._handed_off,
            len(full_joined),
            rc_after,
            _inner_turn_ms,
            silence_log_context(env),
        )

    async def process(self, env: Any, event: Any) -> AsyncIterator[Any]:
        # First event ever → seed checkpoint anchor from harness event.history
        # (real, stable event_ids). Idempotent: augments once so ids the wrapper
        # already got via pre-seed from the previous handoff are preserved
        # (union), and any harness-committed ids not yet in the anchor at
        # pre-seed time are added on this first process() call.
        if not self._anchor_augmented_from_history:
            hist0 = getattr(event, "history", None) or []
            hist_ids = {
                eid
                for eid in (getattr(e, "event_id", None) for e in hist0)
                if eid
            }
            hist_agent_content: set[str] = set()
            for e in hist0:
                if isinstance(e, AgentTextSent):
                    content_val = getattr(e, "content", None)
                    if content_val:
                        hist_agent_content.add(content_val)
            if self._known_event_ids_at_start is None:
                self._known_event_ids_at_start = hist_ids
            else:
                self._known_event_ids_at_start = (
                    self._known_event_ids_at_start | hist_ids
                )
            if self._known_agent_text_content_at_start is None:
                self._known_agent_text_content_at_start = hist_agent_content
            else:
                self._known_agent_text_content_at_start = (
                    self._known_agent_text_content_at_start | hist_agent_content
                )
            self._anchor_augmented_from_history = True
        # Stamp the current event + any past history events not yet stamped
        # (used by ``_flush()`` when building rawConversationDetails).
        _now_iso_stamp = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        for e in [event] + list(getattr(event, "history", None) or []):
            eid = getattr(e, "event_id", None)
            if eid and eid not in self._event_ts:
                self._event_ts[eid] = _now_iso_stamp
        if self._handed_off and self._next_agent is not None:
            if isinstance(self._next_agent, BranchDispatchAgent):
                logger.info(
                    "%s GuardedLlmAgent.process forward_to_BranchDispatch (already_handed_off) "
                    "agent_name=%s dispatch_id=%s event=%s flow_routing=%s",
                    _FLOW_BRANCH,
                    self._agent_name,
                    id(self._next_agent),
                    type(event).__name__,
                    _flow_routing_snapshot(self._global_memory),
                )
            async for out in self._next_agent.process(env, event):
                yield out
            return
        if self._custom_handoff_requested(event) and self._next_agent is not None:
            if isinstance(self._next_agent, BranchDispatchAgent):
                logger.info(
                    "%s GuardedLlmAgent custom_handoff -> BranchDispatch agent_name=%s dispatch_id=%s "
                    "flow_routing=%s",
                    _FLOW_BRANCH,
                    self._agent_name,
                    id(self._next_agent),
                    _flow_routing_snapshot(self._global_memory),
                )
            self._handed_off = True
            if self._global_memory is not None:
                sync_interview_transcript_from_merged_history(self._global_memory, event, self._inner)
            async for u in self._maybe_emit_tts_restore_on_handoff():
                yield u
            await self._persist_session_state_on_handoff(env, event)
            async for filler in self._emit_checkpoint_on_handoff(env, event):
                yield filler
            handoff_meta = self._handoff_metadata()
            yield AgentSendCustom(metadata=handoff_meta)
            yield AgentSendCustom(
                metadata={
                    "type": "frontend_mode",
                    "mode": handoff_meta.get("frontend_mode") or "interview",
                    "node_id": handoff_meta.get("node_id") or "",
                    "question_id": handoff_meta.get("question_id") or "",
                    "frontend": handoff_meta.get("frontend") or {},
                }
            )
            async for out in self._next_agent.process(env, CallStarted()):
                yield out
            return
        if not isinstance(event, UserTurnEnded):
            if isinstance(event, CallStarted):
                async for u in self._maybe_yield_tts_apply_for_call_started():
                    yield u
                self._maybe_log_merged_connector_intro_trace(env)
                self._maybe_log_role_play_opening_trace(env)
            agent_chunks: list[str] = []
            sent_speaking = False
            streamed_agent_transcript = False
            _inner_turn_start = time.perf_counter()
            try:
                async for out in self._inner.process(env, event):
                    if self._is_handoff(out):
                        _tc_meta = self._prepare_langfuse_for_handoff_tool_call(env, out)
                        if _tc_meta is not None:
                            yield AgentSendCustom(metadata=_tc_meta)
                        async for u in self._maybe_emit_tts_restore_on_handoff():
                            yield u
                        self._handed_off = True
                        if isinstance(self._next_agent, BranchDispatchAgent):
                            tname = (
                                getattr(out, "tool_name", "")
                                if isinstance(out, AgentToolCalled)
                                else type(out).__name__
                            )
                            logger.info(
                                "%s GuardedLlmAgent handoff_detected (non-user-turn path) agent_name=%s "
                                "dispatch_id=%s signal=%s flow_routing=%s",
                                _FLOW_BRANCH,
                                self._agent_name,
                                id(self._next_agent),
                                tname,
                                _flow_routing_snapshot(self._global_memory),
                            )
                        await self._persist_session_state_on_handoff(env, event)
                        async for filler in self._emit_checkpoint_on_handoff(env, event):
                            yield filler
                        # agent_handoff custom is emitted from acknowledgement_agent_handoff after acknowledgement TTS.
                    elif isinstance(out, AgentToolCalled):
                        tool_name = getattr(out, "tool_name", "") or ""
                        if tool_name == "end_call" and self._retries_exhausted():
                            for err_ev in self._yield_end_call_retry_exhaustion_error():
                                yield err_ev
                        yield AgentSendCustom(
                            metadata={
                                "type": "tool_call",
                                "tool_name": tool_name,
                                "tool_args": getattr(out, "tool_args", {}) or {},
                            }
                        )
                    elif isinstance(out, AgentToolReturned):
                        yield AgentSendCustom(
                            metadata={
                                "type": "tool_returned",
                                "tool_name": getattr(out, "tool_name", "") or "",
                                "result": getattr(out, "result", "") or "",
                            }
                        )
                    elif isinstance(out, AgentSendText):
                        text = getattr(out, "text", None) or str(out)
                        agent_chunks.append(text)
                        if not sent_speaking:
                            if record_agent_turn_started(env) and LogMetric is not None:
                                yield LogMetric(name="agentstartedspeaking", value=float(time.time()))
                            yield AgentSendCustom(
                                metadata={"type": "agent_state", "state": "speaking"}
                            )
                            sent_speaking = True
                        if text:
                            streamed_agent_transcript = True
                            yield AgentSendCustom(
                                metadata={
                                    "type": "transcript",
                                    "role": "agent",
                                    "text": text,
                                    "partial": True,
                                }
                            )
                    yield out
            except BaseException as e:
                if not is_content_policy_violation(e):
                    raise
                async for out in self._emit_content_policy_fallback(
                    env,
                    event,
                    user_text=None,
                    classification=None,
                    _inner_turn_start=_inner_turn_start,
                ):
                    yield out
                return
            if self._global_memory is not None:
                sync_interview_transcript_from_merged_history(self._global_memory, event, self._inner)
            if streamed_agent_transcript:
                yield AgentSendCustom(
                    metadata={"type": "transcript", "role": "agent", "text": "", "partial": False}
                )
            elif agent_chunks:
                full_text = join_speech_chunks(agent_chunks)
                if full_text:
                    yield AgentSendCustom(
                        metadata={
                            "type": "transcript",
                            "role": "agent",
                            "text": full_text,
                            "partial": False,
                        }
                    )
            return

        user_text = get_cumulative_user_text_from_turn_event(event)
        if is_silence_timeout_user_turn(event):
            if self._global_memory is not None and isinstance(self._global_memory, dict):
                self._global_memory[KEY_LAST_USER_UTTERANCE] = ""
            async for out in self._process_user_turn_silence_timeout(env, event):
                yield out
            return
        if self._global_memory is not None and isinstance(self._global_memory, dict):
            self._global_memory[KEY_LAST_USER_UTTERANCE] = (user_text or "").strip()
        self._begin_role_play_turn_if_needed()
        current_interview_question = _get_last_agent_turn_from_history(event)
        end_call_available = "end_call" in self._tool_names
        use_role_play_guard = (
            self._module_type == "role_play" and bool(self._role_play_scenario)
        )
        role_play_scenario_kw = self._role_play_scenario if use_role_play_guard else None
        roleplay_prompt_kw = self._guard_role_play_prompt_obj if use_role_play_guard else None
        # Start or reuse call_turn; abandon an in-flight silence-nudge trace if the user spoke.
        ensure_turn_trace_for_user_input(env, user_text or "", agent_name=self._agent_name)
        refresh_conversation_history_on_env(env, event, self._inner)

        guard_prompt_text = get_guard_classify_system_prompt(
            self._guard_prompt_obj,
            user_text=user_text or "",
            end_call_tool_available=end_call_available,
            current_interview_question=current_interview_question,
            role_play_scenario=role_play_scenario_kw,
            roleplay_prompt_obj=roleplay_prompt_kw,
        )
        start_input_guard_span(
            env,
            user_text=user_text or "",
            agent_name=self._agent_name or "",
            prompt_label=self._guard_prompt_label(),
        )
        classification_result, guard_llm_usage = await classify_candidate_input_llm(
            self._guard_prompt_obj,
            user_text,
            model=self._guard_model,
            api_key=self._api_key,
            api_base=self._api_base,
            end_call_tool_available=end_call_available,
            current_interview_question=current_interview_question,
            role_play_scenario=role_play_scenario_kw,
            roleplay_prompt_obj=roleplay_prompt_kw,
            env=env,
        )
        classification = classification_result["classification"]
        add_input_guard_span(
            env,
            prompt_text=guard_prompt_text,
            classification_result=classification_result,
            user_text=user_text or "",
            agent_name=self._agent_name or "",
            llm_usage=guard_llm_usage,
            prompt_label=self._guard_prompt_label(),
        )
        log_user_turn(user_text, classification=classification, source="guarded_agent")
        # Store input_guard response in module_memory so retry tool prompt can use it as a variable.
        if self._module_memory is not None and isinstance(self._module_memory, dict):
            self._module_memory[MODULE_MEMORY_KEY_INPUT_GUARD_RESPONSE] = (
                f"Classification: {classification}."
            )
            self._module_memory[KEY_LAST_AGENT_TEXT] = current_interview_question or ""
        duration_sec = _get_env_duration(env)
        _meta = {
            "agent_name": self._agent_name,
            "user_text": user_text,
            "classification": classification,
            "agent_tools": self._tool_names,
            **self._memory_snapshot(),
        }
        if duration_sec is not None:
            _meta["user_speak_duration_sec"] = duration_sec
            ctx = env.get("last_user_speak_duration_context") if hasattr(env, "get") else getattr(env, "last_user_speak_duration_context", None)
            if ctx:
                _meta["user_speak_duration_context"] = ctx

        if self._module_memory is not None and duration_sec is not None:
            self._module_memory[KEY_LAST_USER_SPEAK_DURATION_SEC] = duration_sec
        # Set current position on global_memory so the retry tool can build flow_context (e.g. "how many questions left").
        if self._global_memory is not None and isinstance(self._global_memory, dict):
            self._global_memory[KEY_CURRENT_NODE_ID] = self._node_id or ""
            self._global_memory[KEY_CURRENT_QUESTION_ID] = self._question_id or ""
        # Set env on inner agent so stream wrapper can start agent_turn span and record LLM stream duration.
        self._bind_langfuse_to_inner(env)
        input_guard_str = f"Classification: {classification}."
        event_to_send = _prepend_duration_to_event(env, event)
        event_to_send = _prepend_input_guard_to_event(event_to_send, input_guard_str)
        agent_chunks: list[str] = []
        sent_speaking = False
        streamed_agent_transcript = False
        _inner_turn_start = time.perf_counter()
        # _trace_ended guards against double-ending the Langfuse trace when the task is
        # cancelled after tracing has already been committed (e.g. at a post-loop yield).
        _trace_ended = False
        try:
            try:
                async for out in self._inner.process(env, event_to_send):
                    if self._is_handoff(out):
                        _tc_meta = self._prepare_langfuse_for_handoff_tool_call(env, out)
                        if _tc_meta is not None:
                            yield AgentSendCustom(metadata=_tc_meta)
                        async for u in self._maybe_emit_tts_restore_on_handoff():
                            yield u
                        self._handed_off = True
                        if isinstance(self._next_agent, BranchDispatchAgent):
                            tname = (
                                getattr(out, "tool_name", "")
                                if isinstance(out, AgentToolCalled)
                                else type(out).__name__
                            )
                            logger.info(
                                "%s GuardedLlmAgent handoff_detected (UserTurnEnded path) agent_name=%s "
                                "dispatch_id=%s signal=%s flow_routing=%s",
                                _FLOW_BRANCH,
                                self._agent_name,
                                id(self._next_agent),
                                tname,
                                _flow_routing_snapshot(self._global_memory),
                            )
                        await self._persist_session_state_on_handoff(env, event)
                        async for filler in self._emit_checkpoint_on_handoff(env, event):
                            yield filler
                        # agent_handoff custom is emitted from acknowledgement_agent_handoff after acknowledgement TTS.
                    elif isinstance(out, AgentToolCalled):
                        tool_name = getattr(out, "tool_name", "") or ""
                        tool_call_id = getattr(out, "tool_call_id", "") or ""
                        tool_args = getattr(out, "tool_args", {}) or {}
                        if tool_name == "end_call" and self._retries_exhausted():
                            for err_ev in self._yield_end_call_retry_exhaustion_error():
                                yield err_ev
                        start_tool_span(
                            env,
                            tool_call_id=tool_call_id,
                            tool_name=tool_name or "unknown",
                            tool_args=tool_args,
                        )
                        yield AgentSendCustom(
                            metadata={
                                "type": "tool_call",
                                "tool_name": tool_name or "",
                                "tool_args": tool_args or {},
                            }
                        )
                    elif isinstance(out, AgentToolReturned):
                        tool_call_id = getattr(out, "tool_call_id", "") or ""
                        tool_name = getattr(out, "tool_name", "unknown")
                        tool_args = getattr(out, "tool_args", {}) or {}
                        result = getattr(out, "result", "") or ""
                        tool_prompt = _get_tool_prompt_for_span(self, tool_name)
                        tool_llm_usage = None
                        if self._module_memory:
                            tool_llm_usage = self._module_memory.pop(MODULE_MEMORY_KEY_LAST_TOOL_LLM_USAGE, None)
                        if tool_llm_usage is None and getattr(self, "_global_memory", None):
                            tool_llm_usage = self._global_memory.pop(MODULE_MEMORY_KEY_LAST_TOOL_LLM_USAGE, None)
                        add_tool_span(
                            env,
                            tool_name=tool_name,
                            tool_args=tool_args,
                            result=result,
                            tool_prompt=tool_prompt,
                            output_extra={
                                "from_guard": False,
                                **self._handoff_tool_span_output_extra(tool_name),
                            },
                            llm_usage=tool_llm_usage,
                            tool_call_id=tool_call_id,
                        )
                        yield AgentSendCustom(
                            metadata={
                                "type": "tool_returned",
                                "tool_name": tool_name or "",
                                "result": result or "",
                            }
                        )
                    elif isinstance(out, AgentSendText):
                        text = getattr(out, "text", None) or str(out)
                        agent_chunks.append(text)
                        if not sent_speaking:
                            if record_agent_turn_started(env) and LogMetric is not None:
                                yield LogMetric(name="agentstartedspeaking", value=float(time.time()))
                            yield AgentSendCustom(
                                metadata={"type": "agent_state", "state": "speaking"}
                            )
                            sent_speaking = True
                        if text:
                            streamed_agent_transcript = True
                            yield AgentSendCustom(
                                metadata={
                                    "type": "transcript",
                                    "role": "agent",
                                    "text": text,
                                    "partial": True,
                                }
                            )
                    yield out
            except asyncio.CancelledError:
                raise  # skip content-policy handler; outer block handles cleanup
            except BaseException as e:
                if not is_content_policy_violation(e):
                    for err_ev in self._yield_terminal_llm_error(e):
                        yield err_ev
                    raise
                async for out in self._emit_content_policy_fallback(
                    env,
                    event,
                    user_text=user_text,
                    classification=classification,
                    _inner_turn_start=_inner_turn_start,
                ):
                    yield out
                _trace_ended = True
                return

            # ── Post-loop: all code below is synchronous until the first post-loop yield ──
            # Compute timing, determine responding agent, end traces — all before any yield
            # so CancelledError thrown at a post-loop yield cannot skip the Langfuse calls.
            _inner_turn_ms = (time.perf_counter() - _inner_turn_start) * 1000.0

            if self._handed_off:
                _t = self._effective_handoff_target()
                responding_agent = getattr(_t, "_agent_name", None) or self._next_agent_name
                responding_prompt = getattr(_t, "_system_prompt", None) or self._next_agent_prompt
            else:
                responding_agent = self._agent_name
                responding_prompt = self._system_prompt

            snap = self._responding_agent_memory_snapshot()
            agent_usage = _agent_usage_from_inner(self._inner, env)
            clear_langfuse_env_from_agent(self._inner)

            if self._global_memory is not None:
                sync_interview_transcript_from_merged_history(self._global_memory, event, self._inner)
                if not (self._global_memory.get(KEY_INTERVIEW_TRANSCRIPT) or "").strip():
                    if agent_chunks:
                        full_text_fb = join_speech_chunks(agent_chunks)
                        if full_text_fb:
                            append_interview_transcript_turn(
                                self._global_memory,
                                user_text=user_text or "",
                                agent_text=full_text_fb,
                            )

            full_text = join_speech_chunks(agent_chunks)
            if full_text:
                log_agent_turn(full_text, source="guarded_agent")

            self._end_role_play_turn_if_needed()
            # Commit Langfuse trace synchronously — no yield between here and _trace_ended = True,
            # so this block cannot be interrupted by CancelledError.
            finish_agent_turn_trace(
                env,
                responding_agent or "",
                responding_prompt or "",
                full_text,
                agent_usage,
            )
            end_turn_trace(
                env,
                response=full_text,
                agent_name=responding_agent,
                classification=classification,
                global_memory=snap.get("global_memory"),
                module_memory=snap.get("module_memory"),
                conversation_history=conversation_history_from_agent(event, self._inner),
            )
            _trace_ended = True

            # Post-tracing yields (cancellation here is safe — trace is already committed).
            if LogMetric is not None:
                yield LogMetric(name="agent_turn_ms", value=float(_inner_turn_ms))
            if streamed_agent_transcript:
                yield AgentSendCustom(
                    metadata={"type": "transcript", "role": "agent", "text": "", "partial": False}
                )
            elif agent_chunks:
                if full_text:
                    yield AgentSendCustom(
                        metadata={
                            "type": "transcript",
                            "role": "agent",
                            "text": full_text,
                            "partial": False,
                        }
                    )

        except asyncio.CancelledError:
            # Task was cancelled mid-stream (user interrupted while TTS was playing, or SDK
            # cancelled the previous turn because a new event arrived).  End the Langfuse trace
            # with whatever partial response had been accumulated so the turn is visible in evals.
            if not _trace_ended:
                partial_text = join_speech_chunks(agent_chunks)
                if self._handed_off and self._next_agent is not None:
                    _t = self._effective_handoff_target()
                    resp_agent = getattr(_t, "_agent_name", None) or self._next_agent_name
                    resp_prompt = getattr(_t, "_system_prompt", None) or self._next_agent_prompt
                else:
                    resp_agent = self._agent_name
                    resp_prompt = self._system_prompt
                try:
                    snap_c = self._responding_agent_memory_snapshot()
                    agent_usage_c = _agent_usage_from_inner(self._inner, env)
                    clear_langfuse_env_from_agent(self._inner)
                    self._end_role_play_turn_if_needed()
                    finish_agent_turn_trace(
                        env,
                        resp_agent or "",
                        resp_prompt or "",
                        # Use sentinel when no tokens were emitted so agent_turn span
                        # stores a non-None output (Langfuse SDK serialises "" as null).
                        partial_text or "[interrupted]",
                        agent_usage_c,
                    )
                    end_turn_trace(
                        env,
                        response=partial_text,  # empty string is correct for evals
                        agent_name=resp_agent,
                        classification=classification,
                        global_memory=snap_c.get("global_memory"),
                        module_memory=snap_c.get("module_memory"),
                        interrupted=True,
                        conversation_history=conversation_history_from_agent(event, self._inner),
                    )
                except Exception:
                    pass
            raise
        return
