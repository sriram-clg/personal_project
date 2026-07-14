"""
AutoHandoffConnectorAgent: wraps an LlmAgent for connector nodes.

The connector intro text is delivered as the inner LlmAgent's ``introduction``,
spoken automatically on CallStarted. The connector then hands off to the next
agent by calling a HANDOFF tool (``next_section_*``) like any other LlmAgent.

Behaviour
---------
  CallStarted      → Inner LlmAgent speaks the connector intro only.
  AgentTurnEnded   → After the intro turn ends, wait briefly (default 1s).
                     If no user activity cancels the task, inject a synthetic
                     ``UserTurnEnded`` so the inner LlmAgent can call the handoff
                     tool.  Skipped when ``UserTurnStarted`` occurred during that
                     agent turn (history on ``AgentTurnEnded``) or on live
                     ``UserTurnStarted`` / ``UserTurnEnded`` before injection.
  UserTurnStarted  → Sets interrupt flag; cancels in-flight auto-handoff sleep.
                     No synthetic auto-handoff is injected for that intro.
  UserTurnEnded    → Real user speech before auto-handoff: the connector LlmAgent
                     handles it (may call ``ask_retry`` / ``next_section_*``).
                     Server silence marker for modules does **not** trigger connector
                     handoff here; only quiet ``AgentTurnEnded`` + delay + synthetic
                     turn does.

  Connectors with ``module_type == "interview_conclusion"`` always expose
  the ``end_call`` tool (and ``next_section`` too when a next agent exists),
  so the closing segment can end the call without relying on being the
  graph leaf.

  Langfuse ``call_turn`` (when enabled in the factory): for **terminal** connectors the
  connector intro is logged when the connector speaks. Non-terminal connector delivery is
  logged with the first question agent when merged.
"""

from __future__ import annotations
import asyncio
import logging
import os
import time

from typing import Any, AsyncIterator

logger = logging.getLogger(__name__)


def _user_turn_started_during_agent_turn(event: Any) -> bool:
    """True when ``UserTurnStarted`` appears after the last ``AgentTurnStarted`` before this ``AgentTurnEnded``."""
    if not isinstance(event, AgentTurnEnded):
        return False
    try:
        from line.events import AgentTurnStarted
    except ImportError:
        return False
    if UserTurnStarted is None:
        return False
    history = list(getattr(event, "history", None) or [])
    if not history:
        return False
    end_idx = len(history)
    if history and isinstance(history[-1], AgentTurnEnded):
        end_idx = len(history) - 1
    start_idx = -1
    for idx in range(end_idx - 1, -1, -1):
        if isinstance(history[idx], AgentTurnStarted):
            start_idx = idx
            break
    if start_idx < 0:
        return False
    for ev in history[start_idx + 1 : end_idx]:
        if isinstance(ev, UserTurnStarted):
            return True
    return False


def _is_gpt5_family_model(model: str) -> bool:
    s = (model or "").strip()
    tail = s.rsplit("/", 1)[-1]
    return tail.startswith("gpt-5")


def _connector_temperature() -> float:
    """Connector LlmAgent temperature from ``TEMPERATURE`` (default 1)."""
    raw = (os.getenv("TEMPERATURE") or "1").strip()
    try:
        return float(raw)
    except (TypeError, ValueError):
        return 1.0


from line.events import (
    AgentEndCall,
    AgentHandedOff,
    AgentSendCustom,
    AgentSendText,
    AgentToolCalled,
    AgentToolReturned,
    AgentTurnEnded,
    CallEnded,
    CallStarted,
    UserTurnEnded,
)
try:
    from line.events import UserTurnStarted
except ImportError:
    UserTurnStarted = None  # type: ignore[misc, assignment]
try:
    from line.events import UserCustomSent
except ImportError:
    UserCustomSent = None
try:
    from line.events import LogMetric
except ImportError:
    LogMetric = None  # type: ignore[misc, assignment]  # older line SDK without custom client events
from line.llm_agent import LlmAgent, LlmConfig, end_call

from src.acknowledgement_agent_handoff import acknowledgement_agent_handoff

from src.agent_streaming_transcript import yield_speech_as_streaming_transcript_chunks
from src.speech_text import join_speech_chunks
from src.litellm_content_fallback import is_content_policy_violation
from tools.ask_retry import generate_injection_retry_spoken_line_with_ask_retry_span
from src.memory import (
    KEY_CURRENT_NODE_ID,
    KEY_CURRENT_QUESTION_ID,
    KEY_LAST_AGENT_TEXT,
    KEY_LAST_USER_UTTERANCE,
    append_interview_transcript_turn,
)
from src.logging.flow_logger import log_agent_transition, log_agent_turn, log_user_turn
from src.handoff_tool_names import is_handoff_tool_name, is_next_section_handoff_tool, next_section_tool_name
from src.user_turn_text import get_cumulative_user_text_from_turn_event
from wrappers.llm_usage_from_inner import _agent_usage_from_inner
from src.llm_usage_capture import inject_usage_capture
from src.cartetia_silence import (
    CONNECTOR_INTRO_AUTO_HANDOFF_USER_TEXT,
    build_synthetic_connector_intro_silence_user_turn_ended,
)
from src.question_intro_paraphrase import IntroParaphraseToolConfig
from tools._common import MODULE_MEMORY_KEY_LAST_TOOL_LLM_USAGE, agent_system_prompt_text
from prompts.langfuse_prompts import LABEL_CONNECTOR, LABEL_CONNECTOR_GENERATIVE
from src.logging.observability_tracing import (
    abandon_open_agent_intro_trace,
    add_tool_span,
    append_text_to_last_trace,
    clear_langfuse_env_from_agent,
    conversation_history_from_agent,
    end_turn_trace,
    ensure_turn_trace_for_user_input,
    finish_agent_turn_trace,
    has_current_turn_trace,
    log_intro_trace,
    record_agent_turn_started,
    refresh_conversation_history_on_env,
    set_agent_prompt_labels_on_env,
    start_tool_span,
    start_turn_trace,
)


class AutoHandoffConnectorAgent:
    """Wrapper around an LlmAgent for connector nodes.

    The connector is a regular LlmAgent with a HANDOFF tool to the next agent.
    This wrapper exists only to:
    - forward custom UI events (e.g. instructions gate), and
    - after ``AgentTurnEnded`` for the intro turn, wait ``CONNECTOR_AUTO_HANDOFF_SECONDS``
      then inject a synthetic ``UserTurnEnded`` so the inner LlmAgent may call this
      connector's ``next_section_*`` tool only (no other path starts the next agent).
    """

    # Include UserCustomSent when available so the root (or any connector) receives "I agree"
    # and can forward it to the role-play connector when nested in the chain.
    run_filter = [CallStarted, AgentTurnEnded, UserTurnEnded, CallEnded] + (
        [UserCustomSent] if UserCustomSent is not None else []
    ) + ([UserTurnStarted] if UserTurnStarted is not None else [])
    cancel_filter = ([UserTurnStarted] if UserTurnStarted is not None else [])

    def __init__(
        self,
        intro_text: str,
        next_agent: Any | None,
        model: str,
        api_key: str,
        api_base: str | None = None,
        llm_system_prompt: str | None = None,
        agent_name: str | None = None,
        enable_instructions_gate: bool = False,
        generative_intro_llm_usage: dict[str, Any] | None = None,
        generative_intro_prompt: str | None = None,
        global_memory: dict[str, Any] | None = None,
        module_type: str | None = None,
        emit_langfuse_agent_intro: bool = False,
        langfuse_agent_intro_include_following_question: bool = False,
        section_handoff_tool_name: str | None = None,
        intro_paraphrase_tool_config: IntroParaphraseToolConfig | None = None,
        module_memory: dict[str, Any] | None = None,
        ask_retry_tool: Any | None = None,
        frontend_handoff_next_node_id: str | None = None,
        retry_prompt_obj: Any | None = None,
        information_available_to_agent: str = "",
    ) -> None:
        self._intro_text = intro_text
        self._model = model
        self._api_key = api_key
        self._api_base = api_base
        self._retry_prompt_obj = retry_prompt_obj
        self._information_available_to_agent = (information_available_to_agent or "").strip()
        self._next_agent = next_agent
        self._agent_name = (agent_name or "").strip() or None
        self._next_agent_name = getattr(next_agent, "_agent_name", None) if next_agent else None
        self._handed_off = False
        self._intro_spoken = False
        self._user_interrupted_before_auto_handoff = False
        self._generative_intro_llm_usage = generative_intro_llm_usage
        self._generative_intro_prompt = generative_intro_prompt or ""
        self._langfuse_prompt_label = (
            LABEL_CONNECTOR_GENERATIVE
            if generative_intro_llm_usage is not None and (generative_intro_prompt or "").strip()
            else LABEL_CONNECTOR
        )
        self._global_memory = global_memory
        mt = (module_type or "").strip()
        self._module_type = mt
        # When True, log a Langfuse ``call_turn`` trace (empty user input) for this connector (see langfuse_factory).
        self._emit_langfuse_agent_intro = bool(emit_langfuse_agent_intro)
        # Back-compat: retained flag, but connector intro is now logged alone.
        self._langfuse_intro_include_following_question = bool(langfuse_agent_intro_include_following_question)
        interview_conclusion = mt == "interview_conclusion"
        # Terminal connector: end_call only. interview_conclusion: end_call plus section handoff when applicable.
        include_end_call = next_agent is None or interview_conclusion
        sec_tool = (
            ((section_handoff_tool_name or "").strip() or next_section_tool_name(""))
            if next_agent is not None
            else ""
        )
        self._section_handoff_tool_name = sec_tool
        self._intro_paraphrase_tool_config = intro_paraphrase_tool_config
        self._module_memory = module_memory if isinstance(module_memory, dict) else {}
        # True only while running inner LlmAgent on synthetic auto-handoff or user interrupt,
        # so AgentHandedOff can commit handoff without treating CallStarted intro streams.
        self._commit_handoff_from_handed_off_event = False
        self._ask_retry_tool = ask_retry_tool
        self._tool_names = (["end_call"] if include_end_call else []) + (
            ["ask_retry"] if ask_retry_tool is not None else []
        ) + ([sec_tool] if next_agent is not None else [])
        self._enable_instructions_gate = bool(enable_instructions_gate) and (UserCustomSent is not None)
        self._instructions_shown = False
        self._awaiting_instructions_agreement = False
        self._end_call_emitted = False
        if self._enable_instructions_gate and UserCustomSent is not None:
            self.run_filter = [CallStarted, AgentTurnEnded, UserTurnEnded, UserCustomSent, CallEnded] + (
                [UserTurnStarted] if UserTurnStarted is not None else []
            )

        tools: list[Any] = []
        if include_end_call:
            tools.append(end_call)
        if ask_retry_tool is not None:
            tools.append(ask_retry_tool)
        if next_agent is not None:
            tools.append(
                acknowledgement_agent_handoff(
                    next_agent,
                    name=sec_tool,
                    description=(
                        "Call when you are ready to move to the next part of the interview. "
                        "Pass acknowledgement: a brief line affirming what the candidate said "
                        "(spoken aloud); then the next section begins. Do not ask for extra confirmation."
                    ),
                    handoff_message="",
                    intro_paraphrase=intro_paraphrase_tool_config,
                    speak_acknowledgement=False,
                    handoff_next_node_id=(frontend_handoff_next_node_id or "").strip(),
                )
            )

        extra: dict[str, Any] = {
            "parallel_tool_calls": False,
            "stream_options": {"include_usage": True},
        }
        if api_base:
            extra["api_base"] = api_base

        system_prompt = llm_system_prompt.strip()
        self._system_prompt = system_prompt
        self._next_agent_prompt = getattr(next_agent, "_system_prompt", None) if next_agent else None

        if _is_gpt5_family_model(model):
            llm_config = LlmConfig(
                system_prompt=system_prompt,
                introduction=intro_text,
                temperature=_connector_temperature(),
                extra=extra,
                reasoning_effort="none",
            )
        else:
            llm_config = LlmConfig(
                system_prompt=system_prompt,
                introduction=intro_text,
                temperature=_connector_temperature(),
                extra=extra,
            )

        self._llm_agent = LlmAgent(
            model=model,
            api_key=api_key,
            config=llm_config,
            tools=tools,
        )
        inject_usage_capture(self._llm_agent)
        if self._module_memory is not None and isinstance(self._module_memory, dict):
            self._module_memory[KEY_LAST_AGENT_TEXT] = (intro_text or "").strip()

    async def _spoken_line_for_content_policy(
        self, env: Any, _event: Any, user_text: str = ""
    ) -> str:
        return await generate_injection_retry_spoken_line_with_ask_retry_span(
            env,
            user_response=user_text,
            model=self._model,
            api_key=self._api_key,
            api_base=self._api_base,
            retry_prompt_obj=self._retry_prompt_obj,
            global_memory=self._global_memory,
            module_memory=self._module_memory,
            information_available_to_agent=self._information_available_to_agent,
            agent_id=self._agent_name or "",
        )

    def _auto_handoff_delay_seconds(self) -> float:
        raw = os.getenv("CONNECTOR_AUTO_HANDOFF_SECONDS", "").strip()
        if not raw:
            return 0
        try:
            v = float(raw)
        except (TypeError, ValueError):
            return 0
        return min(0.1, v)

    def _auto_end_call_delay_seconds(self) -> float:
        """Quiet window before injecting auto end_call on a terminal connector after clean delivery."""
        raw = os.getenv("CONNECTOR_AUTO_END_CALL_SECONDS", "").strip()
        if not raw:
            return 0.0
        try:
            v = float(raw)
        except (TypeError, ValueError):
            return 0.0
        return max(0.0, v)

    def _own_section_handoff_tool_called(self, output: Any) -> bool:
        """True only for this connector's ``next_section_<target>`` tool, not any other handoff."""
        if self._next_agent is None:
            return False
        if not isinstance(output, AgentToolCalled):
            return False
        name = (getattr(output, "tool_name", "") or "").strip()
        own = (self._section_handoff_tool_name or "").strip()
        if own:
            return name == own
        return is_next_section_handoff_tool(name)

    def _mark_handed_off_if_own_section_tool_output(self, output: Any) -> None:
        """Commit routing to ``_next_agent`` only when our section handoff tool is invoked."""
        if self._own_section_handoff_tool_called(output):
            self._handed_off = True

    def _mark_handed_off_from_stream_output(self, output: Any) -> None:
        """Update ``_handed_off`` from inner stream during post-intro handoff attempts only."""
        self._mark_handed_off_if_own_section_tool_output(output)
        if (
            self._commit_handoff_from_handed_off_event
            and self._next_agent is not None
            and isinstance(output, AgentHandedOff)
        ):
            self._handed_off = True

    def _align_global_memory_cursor_after_connector_handoff(self) -> None:
        """Match ``current_*`` keys to the section's first agent when Langfuse names that agent."""
        if not self._handed_off or self._next_agent is None:
            return
        gm = self._global_memory
        if not isinstance(gm, dict):
            return
        nid = ""
        qid = ""
        cur: Any = self._next_agent
        seen: set[int] = set()
        while cur is not None and id(cur) not in seen:
            seen.add(id(cur))
            n = (getattr(cur, "_node_id", None) or "").strip()
            q = (getattr(cur, "_question_id", None) or "").strip()
            if n:
                nid = n
            if q:
                qid = q
            cur = getattr(cur, "_inner", None) or getattr(cur, "_llm_agent", None)
        if nid:
            gm[KEY_CURRENT_NODE_ID] = nid
            # Connector/branch cursor has no active question: clear stale question id.
            gm[KEY_CURRENT_QUESTION_ID] = qid or None

    def _log_callstarted_traces(
        self,
        env: Any,
        connector_spoken: str,
        event: Any | None = None,
    ) -> None:
        """Log Langfuse traces for the connector intro turn.

        Three cases based on context:
        1. Active call_turn trace on env → connector fired *within* an ongoing UserTurnEnded
           processing loop; text is already captured in that trace → skip entirely.
        2. Root/intro connector (``emit_langfuse_agent_intro=True``) with no active trace →
           initial call start; create ``call_turn`` with the connector intro.
        3. Nested connector with no active trace → append connector intro to the last committed call_turn.
        """
        # Case 1: within active loop → already captured, nothing to do.
        if has_current_turn_trace(env):
            abandon_open_agent_intro_trace(env)
            return

        intro_only = (connector_spoken or "").strip() or (self._intro_text if self._emit_langfuse_agent_intro else "")
        intro_only = (intro_only or "").strip()
        if not intro_only:
            abandon_open_agent_intro_trace(env)
            return

        conv_hist: str | None = None
        if event is not None:
            built = conversation_history_from_agent(event, self._llm_agent).strip()
            if built:
                conv_hist = built
        gm_out = dict(self._global_memory) if isinstance(self._global_memory, dict) else {}
        mm_out = dict(self._module_memory) if isinstance(self._module_memory, dict) else {}

        if self._emit_langfuse_agent_intro:
            # Case 2: root connector at call start → call_turn trace (empty input).
            try:
                if self._generative_intro_llm_usage is not None and self._generative_intro_prompt:
                    log_intro_trace(
                        env,
                        intro_only,
                        agent_name=self._agent_name,
                        system_prompt=self._generative_intro_prompt,
                        llm_usage=self._generative_intro_llm_usage,
                        prompt_label=LABEL_CONNECTOR_GENERATIVE,
                        conversation_history=conv_hist,
                        global_memory=gm_out,
                        module_memory=mm_out,
                    )
                else:
                    log_intro_trace(
                        env,
                        intro_only,
                        agent_name=self._agent_name,
                        system_prompt=self._system_prompt,
                        llm_usage=None,
                        prompt_label=LABEL_CONNECTOR,
                        conversation_history=conv_hist,
                        global_memory=gm_out,
                        module_memory=mm_out,
                    )
            except Exception:
                pass
        else:
            # Case 3: nested connector separate event → append to last trace; no new empty trace.
            try:
                if not append_text_to_last_trace(env, intro_only):
                    # Fallback: no preceding trace → create call_turn (empty input).
                    log_intro_trace(
                        env,
                        intro_only,
                        agent_name=self._next_agent_name or "",
                        conversation_history=conv_hist,
                        global_memory=gm_out,
                        module_memory=mm_out,
                    )
            except Exception:
                pass

    def _append_connector_transcript(self, connector_spoken: str) -> None:
        gm = self._global_memory
        if not isinstance(gm, dict):
            return
        c = (connector_spoken or "").strip()
        if c:
            append_interview_transcript_turn(gm, agent_text=c)

    async def process(self, env: Any, event: Any) -> AsyncIterator[Any]:
        """Route events to the correct handler."""

        # ── Already handed off: forward everything to next agent ──
        if self._handed_off and self._next_agent is not None:
            async for output in self._next_agent.process(env, event):
                yield output
            return

        # ── Instructions gate: awaiting "I agree" — only handle UserCustomSent(agreed) ──
        if self._enable_instructions_gate and self._awaiting_instructions_agreement and UserCustomSent is not None:
            if isinstance(event, UserCustomSent) and (event.metadata or {}).get("action") == "agreed":
                self._awaiting_instructions_agreement = False
                # Once agreed, run CallStarted normally.
                async for output in self.process(env, CallStarted()):
                    yield output
            return

        # ── UserCustomSent when not awaiting: no-op (e.g. stray or duplicate) ──
        if UserCustomSent is not None and isinstance(event, UserCustomSent):
            return

        # ── UserTurnStarted: barge-in during intro / auto-handoff window → no synthetic handoff ──
        if UserTurnStarted is not None and isinstance(event, UserTurnStarted):
            if not self._handed_off:
                self._user_interrupted_before_auto_handoff = True
            return

        # ── CallStarted (connector is root): gate or run connector intro ──
        if isinstance(event, CallStarted):
            if self._enable_instructions_gate and not self._instructions_shown:
                self._instructions_shown = True
                self._awaiting_instructions_agreement = True
                yield AgentSendCustom(
                    metadata={
                        "type": "show_instructions",
                        "action": "show_instructions",
                        "instructions": self._intro_text or "Please read and agree to continue.",
                    }
                )
                return

            self._user_interrupted_before_auto_handoff = False

            connector_chunks: list[str] = []
            connector_streamed_transcript = False
            intro_agent_speaking_metric_sent = False
            try:
                async for output in self._llm_agent.process(env, event):
                    if isinstance(output, AgentSendText):
                        chunk = getattr(output, "text", "") or str(output)
                        if not intro_agent_speaking_metric_sent and LogMetric is not None:
                            yield LogMetric(name="agentstartedspeaking", value=float(time.time()))
                            intro_agent_speaking_metric_sent = True
                        log_agent_turn(chunk, source="connector_agent")
                        connector_chunks.append(chunk)
                        if chunk:
                            connector_streamed_transcript = True
                            yield AgentSendCustom(
                                metadata={
                                    "type": "transcript",
                                    "role": "agent",
                                    "text": chunk,
                                    "partial": True,
                                }
                            )
                    yield output
            except BaseException as e:
                if not is_content_policy_violation(e):
                    raise
                msg = await self._spoken_line_for_content_policy(env, event)
                if LogMetric is not None:
                    yield LogMetric(name="agentstartedspeaking", value=float(time.time()))
                async for ev in yield_speech_as_streaming_transcript_chunks(msg):
                    yield ev
                connector_chunks.append(msg)
            if connector_streamed_transcript:
                yield AgentSendCustom(
                    metadata={"type": "transcript", "role": "agent", "text": "", "partial": False}
                )

            connector_spoken = join_speech_chunks(connector_chunks)
            self._intro_spoken = True
            self._append_connector_transcript(connector_spoken)

            self._log_callstarted_traces(env, connector_spoken, event)
            return

        # ── AgentTurnEnded: after intro spoken, start 1s auto-handoff window ──
        if isinstance(event, AgentTurnEnded):
            if self._enable_instructions_gate and not self._instructions_shown:
                self._instructions_shown = True
                self._awaiting_instructions_agreement = True
                yield AgentSendCustom(
                    metadata={
                        "type": "show_instructions",
                        "action": "show_instructions",
                        "instructions": self._intro_text or "Please read and agree to continue.",
                    }
                )
                return
            if self._handed_off:
                return
            if self._next_agent is None:
                # Terminal connector (e.g. node_closing): auto-inject ``AgentEndCall``
                # once delivery completes without a user interruption. Mirrors the
                # synthetic auto-handoff pattern for non-terminal connectors.
                if self._end_call_emitted:
                    return
                if not self._intro_spoken:
                    return
                if _user_turn_started_during_agent_turn(event):
                    self._user_interrupted_before_auto_handoff = True
                    logger.info(
                        "terminal connector AgentTurnEnded: UserTurnStarted in turn history; "
                        "skip synthetic auto-end_call (agent=%s)",
                        self._agent_name,
                    )
                    return
                if self._user_interrupted_before_auto_handoff:
                    return

                t_sec = self._auto_end_call_delay_seconds()
                try:
                    await asyncio.sleep(t_sec)
                except asyncio.CancelledError:
                    return

                if self._end_call_emitted or self._user_interrupted_before_auto_handoff:
                    return

                self._end_call_emitted = True
                yield AgentSendCustom(
                    metadata={
                        "type": "connector_auto_end_call_injected",
                        "delay_seconds": t_sec,
                        "agent_name": self._agent_name or "",
                        "module_type": self._module_type,
                        "message": (
                            "Synthetic AgentEndCall after terminal connector intro silence "
                            "(candidate did not speak before auto end_call)."
                        ),
                    }
                )
                logger.info(
                    "connector_auto_end_call_injected agent=%s delay_seconds=%s module_type=%s",
                    self._agent_name,
                    t_sec,
                    self._module_type,
                )
                yield AgentEndCall()
                return
            if _user_turn_started_during_agent_turn(event):
                self._user_interrupted_before_auto_handoff = True
                logger.info(
                    "connector intro AgentTurnEnded: UserTurnStarted in turn history; "
                    "skip synthetic auto-handoff (agent=%s)",
                    self._agent_name,
                )
                return
            if self._user_interrupted_before_auto_handoff:
                return
            if not self._intro_spoken:
                return

            t_sec = self._auto_handoff_delay_seconds()
            try:
                await asyncio.sleep(t_sec)
            except asyncio.CancelledError:
                return

            if self._handed_off or self._user_interrupted_before_auto_handoff:
                return

            synthetic = build_synthetic_connector_intro_silence_user_turn_ended(event)
            yield AgentSendCustom(
                metadata={
                    "type": "connector_auto_handoff_injected",
                    "marker": CONNECTOR_INTRO_AUTO_HANDOFF_USER_TEXT,
                    "delay_seconds": t_sec,
                    "agent_name": self._agent_name or "",
                    "message": (
                        "Synthetic UserTurnEnded injected after connector intro silence "
                        "(candidate did not speak before auto-handoff)."
                    ),
                }
            )
            logger.info(
                "connector_auto_handoff_injected agent=%s delay_seconds=%s marker=%s",
                self._agent_name,
                t_sec,
                CONNECTOR_INTRO_AUTO_HANDOFF_USER_TEXT,
            )
            streamed_transcript = False
            synthetic_agent_speaking_metric_sent = False
            self._commit_handoff_from_handed_off_event = True
            try:
                async for output in self._llm_agent.process(env, synthetic):
                    if isinstance(output, AgentSendText):
                        if not synthetic_agent_speaking_metric_sent and LogMetric is not None:
                            yield LogMetric(name="agentstartedspeaking", value=float(time.time()))
                            synthetic_agent_speaking_metric_sent = True
                        _t = getattr(output, "text", None) or str(output)
                        if _t:
                            streamed_transcript = True
                            yield AgentSendCustom(
                                metadata={
                                    "type": "transcript",
                                    "role": "agent",
                                    "text": _t,
                                    "partial": True,
                                }
                            )
                    self._mark_handed_off_from_stream_output(output)
                    yield output
            finally:
                self._commit_handoff_from_handed_off_event = False
            if streamed_transcript:
                yield AgentSendCustom(
                    metadata={"type": "transcript", "role": "agent", "text": "", "partial": False}
                )

            return

        # ── UserTurnEnded: user interrupted or responded ──
        if isinstance(event, UserTurnEnded):
            user_text = get_cumulative_user_text_from_turn_event(event)

            if self._handed_off and self._next_agent is not None:
                if user_text:
                    log_user_turn(user_text, source="connector_agent")
                    if isinstance(self._global_memory, dict):
                        self._global_memory[KEY_LAST_USER_UTTERANCE] = user_text.strip()
                next_agent_name = self._next_agent_name or getattr(self._next_agent, "_agent_name", "")
                ensure_turn_trace_for_user_input(env, user_text or "", agent_name=next_agent_name)
                async for output in self._next_agent.process(env, event):
                    yield output
                return

            # Before auto-handoff: any barge-in is handled by the inner connector agent only.
            self._user_interrupted_before_auto_handoff = True
            if user_text:
                log_user_turn(user_text, source="connector_agent")
            ensure_turn_trace_for_user_input(env, user_text or "", agent_name=self._agent_name)

            if isinstance(self._module_memory, dict):
                self._module_memory[KEY_LAST_AGENT_TEXT] = (self._intro_text or "").strip()

            log_agent_transition(
                "connector_agent", "connector_llm",
                trigger="user_turn_before_auto_handoff",
            )

            # Set Langfuse env on inner agent so stream wrapper starts/ends agent_turn span with correct duration.
            self._llm_agent._langfuse_env = env
            self._llm_agent._langfuse_agent_name = self._agent_name or ""
            self._llm_agent._langfuse_prompt_preview = self._system_prompt or ""
            self._llm_agent._langfuse_prompt_label = self._langfuse_prompt_label
            set_agent_prompt_labels_on_env(env, prompt_label=self._langfuse_prompt_label)

            agent_chunks: list[str] = []
            agent_turn_started_recorded = False
            streamed_connector_transcript = False
            _inner_turn_start = time.perf_counter()
            _trace_ended = False
            try:
                try:
                    self._commit_handoff_from_handed_off_event = True
                    try:
                        async for output in self._llm_agent.process(env, event):
                            self._mark_handed_off_from_stream_output(output)
                            if isinstance(output, AgentToolCalled):
                                tool_call_id = getattr(output, "tool_call_id", "") or ""
                                tool_name = getattr(output, "tool_name", "unknown")
                                tool_args = getattr(output, "tool_args", {}) or {}
                                start_tool_span(env, tool_call_id=tool_call_id, tool_name=tool_name, tool_args=tool_args)
                            elif isinstance(output, AgentToolReturned):
                                tool_call_id = getattr(output, "tool_call_id", "") or ""
                                tool_name = getattr(output, "tool_name", "unknown")
                                tool_args = getattr(output, "tool_args", {}) or {}
                                result = getattr(output, "result", "") or ""
                                tool_prompt = None
                                tool_llm_usage = None
                                if self._module_memory:
                                    tool_llm_usage = self._module_memory.pop(
                                        MODULE_MEMORY_KEY_LAST_TOOL_LLM_USAGE, None
                                    )
                                output_extra = None
                                if is_handoff_tool_name(tool_name):
                                    hp = agent_system_prompt_text(self._next_agent)
                                    if hp:
                                        output_extra = {"handoff_target_system_prompt": hp}
                                add_tool_span(
                                    env,
                                    tool_name=tool_name,
                                    tool_args=tool_args,
                                    result=result,
                                    tool_prompt=tool_prompt,
                                    output_extra=output_extra,
                                    llm_usage=tool_llm_usage,
                                    tool_call_id=tool_call_id,
                                )
                            elif isinstance(output, AgentSendText):
                                if not agent_turn_started_recorded:
                                    if record_agent_turn_started(env) and LogMetric is not None:
                                        yield LogMetric(name="agentstartedspeaking", value=float(time.time()))
                                    agent_turn_started_recorded = True
                                _t = getattr(output, "text", None) or str(output)
                                agent_chunks.append(_t)
                                if _t:
                                    streamed_connector_transcript = True
                                    yield AgentSendCustom(
                                        metadata={
                                            "type": "transcript",
                                            "role": "agent",
                                            "text": _t,
                                            "partial": True,
                                        }
                                    )
                            yield output
                    finally:
                        self._commit_handoff_from_handed_off_event = False
                except asyncio.CancelledError:
                    raise  # skip content-policy handler; outer block handles cleanup
                except BaseException as e:
                    if not is_content_policy_violation(e):
                        raise
                    user_txt = get_cumulative_user_text_from_turn_event(event) if event else ""
                    msg = await self._spoken_line_for_content_policy(env, event, user_txt or "")
                    if record_agent_turn_started(env) and LogMetric is not None:
                        yield LogMetric(name="agentstartedspeaking", value=float(time.time()))
                    async for ev in yield_speech_as_streaming_transcript_chunks(msg):
                        yield ev
                    agent_chunks.append(msg)

                # ── Post-loop: synchronous section — commit traces before any yield ──
                _inner_turn_ms = (time.perf_counter() - _inner_turn_start) * 1000.0

                responding_agent = self._next_agent_name if self._handed_off else self._agent_name
                responding_prompt = self._next_agent_prompt if self._handed_off else self._system_prompt
                agent_usage = _agent_usage_from_inner(self._llm_agent, env)
                clear_langfuse_env_from_agent(self._llm_agent)
                full_text = join_speech_chunks(agent_chunks) if agent_chunks else ""
                if full_text:
                    log_agent_turn(full_text, source="connector_agent")

                if self._handed_off:
                    self._align_global_memory_cursor_after_connector_handoff()
                finish_agent_turn_trace(
                    env,
                    agent_name=responding_agent or "",
                    prompt_text=responding_prompt or "",
                    output_text=full_text,
                    llm_usage=agent_usage,
                )
                refresh_conversation_history_on_env(env, event, self._llm_agent)
                end_turn_trace(
                    env,
                    response=full_text,
                    agent_name=responding_agent,
                    global_memory=dict(self._global_memory) if isinstance(self._global_memory, dict) else {},
                    module_memory=dict(self._module_memory) if isinstance(self._module_memory, dict) else {},
                    conversation_history=conversation_history_from_agent(event, self._llm_agent),
                )
                _trace_ended = True

                # Post-tracing yields (cancellation here is safe — trace already committed).
                if LogMetric is not None:
                    yield LogMetric(name="agent_turn_ms", value=float(_inner_turn_ms))
                if streamed_connector_transcript:
                    yield AgentSendCustom(
                        metadata={"type": "transcript", "role": "agent", "text": "", "partial": False}
                    )

            except asyncio.CancelledError:
                if not _trace_ended:
                    partial_text = join_speech_chunks(agent_chunks)
                    resp_agent = self._next_agent_name if self._handed_off else self._agent_name
                    resp_prompt = self._next_agent_prompt if self._handed_off else self._system_prompt
                    try:
                        if self._handed_off:
                            self._align_global_memory_cursor_after_connector_handoff()
                        agent_usage_c = _agent_usage_from_inner(self._llm_agent, env)
                        clear_langfuse_env_from_agent(self._llm_agent)
                        finish_agent_turn_trace(
                            env,
                            agent_name=resp_agent or "",
                            prompt_text=resp_prompt or "",
                            # Use sentinel when no tokens were emitted so agent_turn span
                            # stores a non-None output (Langfuse SDK serialises "" as null).
                            output_text=partial_text or "[interrupted]",
                            llm_usage=agent_usage_c,
                        )
                        end_turn_trace(
                            env,
                            response=partial_text,  # empty string is correct for evals
                            agent_name=resp_agent,
                            global_memory=dict(self._global_memory) if isinstance(self._global_memory, dict) else {},
                            module_memory=dict(self._module_memory) if isinstance(self._module_memory, dict) else {},
                            interrupted=True,
                            conversation_history=conversation_history_from_agent(event, self._llm_agent),
                        )
                    except Exception:
                        pass
                if not self._handed_off:
                    self._user_interrupted_before_auto_handoff = False
                raise
            # Barge-in sets this so the in-flight 1s ``AgentTurnEnded`` sleep can abort (re-check after
            # sleep). It must not stay True forever or later ``AgentTurnEnded`` events never run the
            # post-reply 1s auto-handoff (SilenceNudge then fires on the next silence instead).
            if not self._handed_off:
                self._user_interrupted_before_auto_handoff = False
            return

        # ── Other events: pass through to LlmAgent ──
        streamed_other_transcript = False
        other_agent_speaking_metric_sent = False
        try:
            async for output in self._llm_agent.process(env, event):
                if isinstance(output, AgentSendText):
                    if not other_agent_speaking_metric_sent and LogMetric is not None:
                        yield LogMetric(name="agentstartedspeaking", value=float(time.time()))
                        other_agent_speaking_metric_sent = True
                    _t = getattr(output, "text", "") or str(output)
                    if _t:
                        streamed_other_transcript = True
                        yield AgentSendCustom(
                            metadata={
                                "type": "transcript",
                                "role": "agent",
                                "text": _t,
                                "partial": True,
                            }
                        )
                self._mark_handed_off_if_own_section_tool_output(output)
                yield output
        except BaseException as e:
            if not is_content_policy_violation(e):
                raise
            if LogMetric is not None:
                yield LogMetric(name="agentstartedspeaking", value=float(time.time()))
            cp_msg = await self._spoken_line_for_content_policy(env, event)
            async for ev in yield_speech_as_streaming_transcript_chunks(cp_msg):
                yield ev
        if streamed_other_transcript:
            yield AgentSendCustom(
                metadata={"type": "transcript", "role": "agent", "text": "", "partial": False}
            )
