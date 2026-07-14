"""
SilenceNudgeAgent: nudge the user after continuous silence.

Post-TTS watch: on ``AgentTurnEnded``, after the inner stack has finished handling TTS
(``agentstoppedspeaking`` / agent no longer speaking), wait until **neither** the agent nor
the user is speaking, then apply ``SILENCE_NUDGE_SECONDS`` of additional quiet time. If the
user starts speaking, the platform cancels the in-flight ``process()`` via ``cancel_filter``.

When an active ``GuardedLlmAgent`` is found (not handed off), the default is to inject a
synthetic ``UserTurnEnded`` so ``GuardedLlmAgent`` runs its silence-timeout path: the inner
module LLM sees ``Classification: silence_timeout`` and may call ``ask_retry`` (if present),
``accept_candidate_question``, ``next_section`` / ``next_question``, or speak a natural
re-prompt. Modules without ``ask_retry`` (e.g. ``q_and_a``) still get this delegate path.
If no guarded agent is found, or ``SILENCE_NUDGE_USE_LEGACY_FIXED_TEXT`` is set, the wrapper
falls back to fixed ``SILENCE_NUDGE_TEXT`` TTS.

There is no separate silence-attempt cap for **LLM-delegated** silence (``GuardedLlmAgent``):
modules that expose ``ask_retry`` use it for retry limits; others rely on their tools and
prompts. **Fixed** ``SILENCE_NUDGE_TEXT`` playback is capped per user-activity streak by
``SILENCE_NUDGE_MAX_PROMPTS`` (default 3), and each fixed nudge may be logged to Langfuse.
This wrapper re-arms after each nudge (when under cap) so prolonged silence can trigger again
on the next agent utterance until the user speaks or the flow moves on.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from typing import Any, AsyncIterator

from line.events import (  # type: ignore
    AgentSendCustom,
    AgentSendText,
    AgentTurnEnded,
    CallEnded,
    UserDtmfSent,
    UserTextSent,
    UserTurnEnded,
    UserTurnStarted,
)

try:
    from line.events import UserCustomSent  # type: ignore
except ImportError:
    UserCustomSent = None
try:
    from line.events import LogMetric  # type: ignore
except ImportError:
    LogMetric = None

from src.agent_streaming_transcript import yield_speech_as_streaming_transcript_chunks
from src.frontend_errors import yield_frontend_error
from src.cartetia_silence import (
    build_synthetic_silence_user_turn_ended,
    find_guarded_llm_for_silence_handling,
    silence_cartesia_log,
    silence_log_context,
)
from src.logging.observability_tracing import (
    _ENV_KEY_CURRENT_AGENT_NAME,
    _ENV_KEY_LAST_TRACE_OUTPUT,
    _get,
    conversation_history_from_agent,
    log_silence_nudge_trace,
)
from wrappers.pre_speak_gate_agent import (
    DEFAULT_FRONTEND_WAIT_TYPE,
    ENV_AWAITING_TAKE_BUTTON_ACK,
    INBOUND_ACK_TYPE,
    _env_get_bool,
)

DEFAULT_SILENCE_NUDGE_SECONDS = 5.0
DEFAULT_SILENCE_NUDGE_TEXT = ""
DEFAULT_SILENCE_NUDGE_MAX_PROMPTS = 1

# Upper bound while waiting for agent/user to finish speaking before starting the silence timer.
_DEFAULT_DUPLEX_QUIET_MAX_WAIT_SEC = 120.0
_DUPLEX_QUIET_POLL_SEC = 0.05

logger = logging.getLogger(__name__)


def _is_chat_api_session(env: Any) -> bool:
    """True for in-process HTTP chat/completions sessions, never for normal voice calls."""
    if bool(_get(env, "cartesia_chat_api")):
        return True
    call_meta = _get(env, "call_metadata")
    return isinstance(call_meta, dict) and bool(call_meta.get("cartesia_chat_api"))


def make_silence_nudge_cancel_filter(
    silence_nudge: "SilenceNudgeAgent",
) -> Any:
    """Return a Line ``cancel_filter`` callable that updates silence state on ``UserTurnStarted``."""

    def _cancel_filter(event: Any) -> bool:
        if isinstance(event, UserTurnStarted):
            silence_nudge.on_user_turn_started()
            return True
        return False

    return _cancel_filter


class SilenceNudgeAgent:
    """
    Wrapper that schedules a nudge after the agent finishes speaking (post-TTS), neither party
    is speaking, and no user activity occurs for ``timeout_seconds``. When an active
    ``GuardedLlmAgent`` exists, silence is delegated to it (``silence_timeout`` path).
    """

    def __init__(self, inner: Any, *, timeout_seconds: float = DEFAULT_SILENCE_NUDGE_SECONDS) -> None:
        self._inner = inner
        self._timeout_seconds = float(timeout_seconds)
        self._arm_on_turn_end: bool = False
        self._silence_nudge_count: int = 0  # informational only (logs)
        self._silence_nudges_in_streak: int = 0  # fixed-TTS cap (resets on user activity)
        self._agent_speaking: bool = False
        self._user_speaking: bool = False
        self._watch_gen: int = 0
        self._awaiting_take_button_ack_ui: bool = False
        self.run_filter = getattr(inner, "run_filter", [])
        self.cancel_filter = getattr(inner, "cancel_filter", [])

    def _timeout(self) -> float:
        try:
            v = float(os.getenv("SILENCE_NUDGE_SECONDS") or self._timeout_seconds)
        except (TypeError, ValueError):
            v = self._timeout_seconds
        return max(0.1, v)

    def _max_nudges(self) -> int:
        raw = os.getenv("SILENCE_NUDGE_MAX_PROMPTS")
        if raw is None or not str(raw).strip():
            return DEFAULT_SILENCE_NUDGE_MAX_PROMPTS
        try:
            n = int(raw)
        except (TypeError, ValueError):
            return DEFAULT_SILENCE_NUDGE_MAX_PROMPTS
        return max(1, n)

    def _text(self) -> str:
        return (os.getenv("SILENCE_NUDGE_TEXT") or DEFAULT_SILENCE_NUDGE_TEXT).strip() or DEFAULT_SILENCE_NUDGE_TEXT

    def _duplex_quiet_max_wait(self) -> float:
        raw = os.getenv("SILENCE_NUDGE_DUPLEX_QUIET_MAX_WAIT_SEC")
        if raw is None or not str(raw).strip():
            return _DEFAULT_DUPLEX_QUIET_MAX_WAIT_SEC
        try:
            return max(1.0, float(raw))
        except (TypeError, ValueError):
            return _DEFAULT_DUPLEX_QUIET_MAX_WAIT_SEC

    def _cancel_silence_watch(self, *, reason: str = "") -> None:
        self._watch_gen += 1
        if reason:
            silence_cartesia_log.debug(
                "silence_watch_cancelled reason=%s gen=%s",
                reason,
                self._watch_gen,
            )

    def on_user_turn_started(self) -> None:
        """
        Update silence-watch state when the platform signals user speech (cancel-only path).

        ``UserTurnStarted`` is not in ``run_filter`` (see ``main._make_cancel_filter``); Line
        invokes ``cancel_filter`` instead of ``process()``. Without this hook, ``_user_speaking``
        stays false after a barge-in and a subsequent ``AgentTurnEnded`` can arm the post-TTS
        silence timer while the user is already talking.
        """
        self._note_user_activity("UserTurnStarted")

    def _note_user_activity(self, event_name: str) -> None:
        if self._arm_on_turn_end:
            silence_cartesia_log.debug(
                "silence_arm_cleared event=%s %s",
                event_name,
                silence_log_context(None),
            )
        self._arm_on_turn_end = False
        self._silence_nudges_in_streak = 0
        self._user_speaking = True
        self._cancel_silence_watch(reason=event_name)
        if event_name == "UserTurnStarted":
            silence_cartesia_log.info(
                "silence_user_turn_started user_speaking=True watch_gen=%s %s",
                self._watch_gen,
                silence_log_context(None),
            )

    def _update_speaking_from_output(self, out: Any) -> None:
        if isinstance(out, AgentSendText):
            self._agent_speaking = True
            return
        if LogMetric is not None and isinstance(out, LogMetric):
            name = getattr(out, "name", "") or ""
            if name == "agentstartedspeaking":
                self._agent_speaking = True
            elif name == "agentstoppedspeaking":
                self._agent_speaking = False
            elif name == "userstartedspeaking":
                self._user_speaking = True
                self._cancel_silence_watch(reason="userstartedspeaking_metric")
            elif name == "userstoppedspeaking":
                self._user_speaking = False
            return
        if isinstance(out, AgentSendCustom):
            md = getattr(out, "metadata", None)
            if not isinstance(md, dict):
                return
            if md.get("type") == DEFAULT_FRONTEND_WAIT_TYPE:
                self._awaiting_take_button_ack_ui = True
                return
            if md.get("type") == "agent_state":
                state = (md.get("state") or "").strip().lower()
                if state == "speaking":
                    self._agent_speaking = True
                elif state in ("listening", "thinking"):
                    self._agent_speaking = False

    def _note_user_activity_from_event(self, event: Any) -> None:
        if isinstance(event, UserTurnStarted):
            self.on_user_turn_started()
        elif isinstance(event, (UserTextSent, UserDtmfSent)):
            self._note_user_activity(type(event).__name__)
        elif isinstance(event, UserTurnEnded):
            self._user_speaking = False
            if self._arm_on_turn_end:
                silence_cartesia_log.debug(
                    "silence_arm_cleared event=UserTurnEnded %s",
                    silence_log_context(None),
                )
            self._arm_on_turn_end = False
            self._silence_nudges_in_streak = 0
            self._cancel_silence_watch(reason="UserTurnEnded")

    async def _wait_until_duplex_quiet(self, env: Any, watch_gen: int) -> bool:
        """Wait until neither agent nor user is speaking (post-TTS gate). Returns False if aborted."""
        deadline = time.monotonic() + self._duplex_quiet_max_wait()
        while time.monotonic() < deadline:
            if watch_gen != self._watch_gen:
                silence_cartesia_log.debug(
                    "silence_duplex_quiet_aborted reason=watch_generation %s",
                    silence_log_context(env),
                )
                return False
            if self._awaiting_take_button_ack_ui or _env_get_bool(env, ENV_AWAITING_TAKE_BUTTON_ACK):
                silence_cartesia_log.info(
                    "silence_duplex_quiet_aborted reason=take_button_ack_pending %s",
                    silence_log_context(env),
                )
                return False
            if not self._agent_speaking and not self._user_speaking:
                silence_cartesia_log.info(
                    "silence_duplex_quiet_ready agent_speaking=%s user_speaking=%s %s",
                    self._agent_speaking,
                    self._user_speaking,
                    silence_log_context(env),
                )
                return True
            await asyncio.sleep(_DUPLEX_QUIET_POLL_SEC)
        silence_cartesia_log.warning(
            "silence_duplex_quiet_timeout max_wait_sec=%s agent_speaking=%s user_speaking=%s %s",
            self._duplex_quiet_max_wait(),
            self._agent_speaking,
            self._user_speaking,
            silence_log_context(env),
        )
        return False

    async def _post_tts_silence_watch_and_maybe_nudge(
        self,
        env: Any,
        event: AgentTurnEnded,
        watch_gen: int,
    ) -> AsyncIterator[Any]:
        """
        Post-TTS task (awaited inside ``process(AgentTurnEnded)``): duplex quiet, then fixed
        silence timeout, then optional nudge delivery.
        """
        silence_cartesia_log.info(
            "silence_post_tts_watch_begin watch_gen=%s agent_speaking=%s user_speaking=%s %s",
            watch_gen,
            self._agent_speaking,
            self._user_speaking,
            silence_log_context(env),
        )
        if _is_chat_api_session(env):
            silence_cartesia_log.info(
                "silence_watch_skipped reason=cartesia_chat_api %s",
                silence_log_context(env),
            )
            return
        if not await self._wait_until_duplex_quiet(env, watch_gen):
            return
        if watch_gen != self._watch_gen:
            return

        if self._awaiting_take_button_ack_ui or _env_get_bool(env, ENV_AWAITING_TAKE_BUTTON_ACK):
            silence_cartesia_log.info(
                "silence_watch_skipped reason=take_button_ack_pending %s",
                silence_log_context(env),
            )
            return

        t_sec = self._timeout()
        silence_cartesia_log.info(
            "silence_timer_sleeping timeout_sec=%s nudges_delivered_so_far=%s %s",
            t_sec,
            self._silence_nudge_count,
            silence_log_context(env),
        )
        try:
            await asyncio.sleep(t_sec)
        except asyncio.CancelledError:
            silence_cartesia_log.info(
                "silence_timer_cancelled reason=user_activity_or_new_task %s",
                silence_log_context(env),
            )
            raise

        if watch_gen != self._watch_gen:
            return
        if self._awaiting_take_button_ack_ui or _env_get_bool(env, ENV_AWAITING_TAKE_BUTTON_ACK):
            silence_cartesia_log.info(
                "silence_nudge_aborted reason=take_button_ack_during_sleep %s",
                silence_log_context(env),
            )
            return
        if self._agent_speaking or self._user_speaking:
            silence_cartesia_log.info(
                "silence_nudge_aborted reason=speech_resumed agent=%s user=%s %s",
                self._agent_speaking,
                self._user_speaking,
                silence_log_context(env),
            )
            return

        async for out in self._deliver_silence_nudge(env, event):
            yield out

    async def _deliver_silence_nudge(self, env: Any, event: AgentTurnEnded) -> AsyncIterator[Any]:
        flow_root = getattr(self._inner, "_inner", None)
        guarded = find_guarded_llm_for_silence_handling(flow_root) if flow_root else None
        tool_names = list(getattr(guarded, "_tool_names", None) or []) if guarded is not None else []
        has_ask_retry = guarded is not None and "ask_retry" in tool_names
        legacy_fixed = os.getenv("SILENCE_NUDGE_USE_LEGACY_FIXED_TEXT", "").lower() in ("1", "true", "yes")
        use_llm = not legacy_fixed and guarded is not None

        if not use_llm:
            max_n = self._max_nudges()
            if self._silence_nudges_in_streak >= max_n:
                silence_cartesia_log.info(
                    "silence_watch_done reason=max_fixed_nudges streak=%s max=%s %s",
                    self._silence_nudges_in_streak,
                    max_n,
                    silence_log_context(env),
                )
                for err_ev in yield_frontend_error(
                    408, "stt", "silence_timeout", severity="warning"
                ):
                    yield err_ev
                return

        self._silence_nudge_count += 1
        silence_cartesia_log.info(
            "silence_nudge_decision use_llm_delegate=%s legacy_env=%s guarded_found=%s "
            "guarded_agent_name=%r has_ask_retry=%s tools=%s nudge_deliveries=%s %s",
            use_llm,
            legacy_fixed,
            guarded is not None,
            getattr(guarded, "_agent_name", "") if guarded else "",
            has_ask_retry,
            tool_names,
            self._silence_nudge_count,
            silence_log_context(env),
        )

        if use_llm:
            for err_ev in yield_frontend_error(408, "stt", "silence_timeout", severity="warning"):
                yield err_ev
            synthetic = build_synthetic_silence_user_turn_ended(event)
            silence_cartesia_log.info(
                "silence_llm_delegate_begin synthetic_user_turn=UserTurnEnded %s",
                silence_log_context(env),
            )
            delegate_had_agent_text = False
            try:
                async for out in self._inner.process(env, synthetic):
                    self._update_speaking_from_output(out)
                    if isinstance(out, AgentSendText):
                        delegate_had_agent_text = True
                    yield out
            except asyncio.CancelledError:
                silence_cartesia_log.info(
                    "silence_llm_delegate_cancelled %s",
                    silence_log_context(env),
                )
                raise
            except Exception:
                silence_cartesia_log.exception(
                    "silence_llm_delegate_failed falling_back_to_fixed_tts %s",
                    silence_log_context(env),
                )
                for err_ev in yield_frontend_error(500, "stt", "stt_pipeline_failure"):
                    yield err_ev
                if LogMetric is not None:
                    yield LogMetric(name="agentstartedspeaking", value=float(time.time()))
                async for ev in yield_speech_as_streaming_transcript_chunks(self._text()):
                    yield ev
                return
            if delegate_had_agent_text:
                self._arm_on_turn_end = True
                silence_cartesia_log.info(
                    "silence_llm_delegate_finished_ok %s",
                    silence_log_context(env),
                )
            else:
                silence_cartesia_log.warning(
                    "silence_llm_delegate_no_agent_text "
                    "(e.g. inner LlmAgent skipped generation) falling_back_to_fixed_tts %s",
                    silence_log_context(env),
                )
                if LogMetric is not None:
                    yield LogMetric(name="agentstartedspeaking", value=float(time.time()))
                async for ev in yield_speech_as_streaming_transcript_chunks(self._text()):
                    yield ev
                silence_cartesia_log.info(
                    "silence_llm_delegate_fixed_tts_fallback_finished %s",
                    silence_log_context(env),
                )
            return

        max_n = self._max_nudges()
        self._silence_nudges_in_streak += 1
        text = self._text()
        if self._silence_nudges_in_streak < max_n:
            self._arm_on_turn_end = True
        try:
            agent_name = (_get(env, _ENV_KEY_CURRENT_AGENT_NAME) or "").strip()
            if not agent_name:
                last_output = _get(env, _ENV_KEY_LAST_TRACE_OUTPUT) or {}
                agent_name = (last_output.get("agent_name") or "").strip()
            guarded = find_guarded_llm_for_silence_handling(self._inner)
            inner = getattr(guarded, "_inner", None) if guarded is not None else None
            log_silence_nudge_trace(
                env,
                text,
                nudge_count=self._silence_nudges_in_streak,
                timeout_seconds=self._timeout(),
                agent_name=agent_name,
                conversation_history=conversation_history_from_agent(event, inner),
            )
        except Exception:
            pass
        silence_cartesia_log.info(
            "silence_fixed_tts_nudge_begin text_len=%s %s",
            len(text),
            silence_log_context(env),
        )
        if LogMetric is not None:
            yield LogMetric(name="agentstartedspeaking", value=float(time.time()))
        async for ev in yield_speech_as_streaming_transcript_chunks(text):
            yield ev
        silence_cartesia_log.info(
            "silence_fixed_tts_nudge_finished %s",
            silence_log_context(env),
        )

    async def process(self, env: Any, event: Any) -> AsyncIterator[Any]:
        if UserCustomSent is not None and isinstance(event, UserCustomSent):
            meta = event.metadata or {}
            if isinstance(meta, dict) and meta.get("type") == INBOUND_ACK_TYPE:
                self._awaiting_take_button_ack_ui = False

        if isinstance(event, CallEnded):
            self._awaiting_take_button_ack_ui = False
            self._silence_nudge_count = 0
            self._agent_speaking = False
            self._user_speaking = False
            self._cancel_silence_watch(reason="CallEnded")
            self._arm_on_turn_end = False
            self._silence_nudges_in_streak = 0
        else:
            self._note_user_activity_from_event(event)

        spoke = False
        async for out in self._inner.process(env, event):
            self._update_speaking_from_output(out)
            if isinstance(out, AgentSendText):
                spoke = True
            yield out

        if spoke:
            self._arm_on_turn_end = True
            self._cancel_silence_watch(reason="agent_spoke")

        if not isinstance(event, AgentTurnEnded):
            return
        if not self._arm_on_turn_end:
            silence_cartesia_log.debug(
                "silence_watch_skipped reason=no_AgentSendText_before_turn_end %s",
                silence_log_context(env),
            )
            return
        self._arm_on_turn_end = False

        if self._awaiting_take_button_ack_ui or _env_get_bool(env, ENV_AWAITING_TAKE_BUTTON_ACK):
            silence_cartesia_log.info(
                "silence_watch_skipped reason=take_button_ack_pending ui=%s env=%s %s",
                self._awaiting_take_button_ack_ui,
                _env_get_bool(env, ENV_AWAITING_TAKE_BUTTON_ACK),
                silence_log_context(env),
            )
            return

        if _is_chat_api_session(env):
            self._cancel_silence_watch(reason="cartesia_chat_api")
            silence_cartesia_log.info(
                "silence_watch_skipped reason=cartesia_chat_api %s",
                silence_log_context(env),
            )
            return

        watch_gen = self._watch_gen
        async for out in self._post_tts_silence_watch_and_maybe_nudge(env, event, watch_gen):
            yield out
