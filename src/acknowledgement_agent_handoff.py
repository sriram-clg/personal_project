"""
Handoff tool built like ``@handoff_tool`` / ``agent_as_handoff``, but requires an
``acknowledgement`` argument the model supplies so the handoff can speak a short
affirmation before the next agent's introduction.

When ``intro_paraphrase`` is enabled, runs the question-intro LiteLLM step (same
Langfuse prompt + tracing as before) using ``acknowledgement``, then updates the
next question's ``LlmAgent`` config before ``CallStarted``.

Uses the same ``ToolType.HANDOFF`` registration as :func:`line.llm_agent.agent_as_handoff`.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from typing import Annotated, Any, AsyncIterator, Optional

from line.agent import Agent
from line.events import AgentHandedOff, AgentSendCustom, AgentSendText, AgentUpdateCall, CallStarted
try:
    from line.events import LogMetric
except ImportError:
    LogMetric = None  # type: ignore[misc, assignment]
from line.llm_agent.tools.system import UpdateCallConfig
from line.llm_agent.tools.utils import ToolEnv, ToolType, construct_function_tool

from src.deferred_handoff_custom import schedule_deferred_agent_handoff_custom
from src.handoff_frontend_metadata import build_frontend_handoff_metadata
from src.question_intro_paraphrase import (
    IntroParaphraseToolConfig,
    apply_intro_paraphrase_from_tool_config,
)
from voice_config import TTS_LANGUAGE, TTS_PRONUNCIATION_DICT_ID, TTS_VOICE_ID

logger = logging.getLogger(__name__)

# Seconds to wait after acknowledgement TTS is queued so it plays in role-play voice
# before restoring the default interviewer voice (Cartesia applies config asynchronously).
_ROLE_PLAY_ACK_TTS_SEC_PER_CHAR = 0.055
_ROLE_PLAY_ACK_TTS_MIN_SEC = 0.35
_ROLE_PLAY_ACK_TTS_MAX_SEC = 4.0

# Brief settle after restore ``AgentUpdateCall`` before the next agent's ``CallStarted``.
_ROLE_PLAY_RESTORE_SETTLE_SEC_DEFAULT = 0.12


def default_interviewer_update_call_config() -> UpdateCallConfig:
    """Pre-call / default Cartesia TTS settings for non-role-play agents."""
    return UpdateCallConfig(
        voice_id=TTS_VOICE_ID,
        language=TTS_LANGUAGE,
        pronunciation_dict_id=TTS_PRONUNCIATION_DICT_ID,
    )


def _role_play_ack_tts_wait_sec(ack_text: str) -> float:
    override = (os.getenv("ROLE_PLAY_HANDOFF_ACK_TTS_WAIT_SEC") or "").strip()
    if override:
        try:
            return max(0.0, float(override))
        except ValueError:
            pass
    n = len((ack_text or "").strip())
    if n <= 0:
        return 0.0
    return min(
        _ROLE_PLAY_ACK_TTS_MAX_SEC,
        max(_ROLE_PLAY_ACK_TTS_MIN_SEC, n * _ROLE_PLAY_ACK_TTS_SEC_PER_CHAR),
    )


def _role_play_restore_settle_sec() -> float:
    raw = (os.getenv("ROLE_PLAY_HANDOFF_RESTORE_SETTLE_SEC") or "").strip()
    if not raw:
        return _ROLE_PLAY_RESTORE_SETTLE_SEC_DEFAULT
    try:
        return max(0.0, float(raw))
    except ValueError:
        return _ROLE_PLAY_RESTORE_SETTLE_SEC_DEFAULT


async def _yield_voice_update_call(config: UpdateCallConfig) -> AsyncIterator[Any]:
    """Async generator of ``AgentUpdateCall`` events for use inside ``_handoff_fn``."""
    if AgentUpdateCall is None:
        return
    yield AgentUpdateCall(
        voice_id=config.voice_id,
        pronunciation_dict_id=config.pronunciation_dict_id,
        language=config.language,
    )


async def _wait_for_role_play_ack_tts(ack_text: str) -> None:
    delay = _role_play_ack_tts_wait_sec(ack_text)
    if delay > 0:
        await asyncio.sleep(delay)


def _call_agent(agent: Agent, turn_env: Any, event: Any):
    if hasattr(agent, "process"):
        return agent.process(turn_env, event)
    return agent(turn_env, event)


def acknowledgement_agent_handoff(
    agent: Agent,
    *,
    name: str,
    description: str,
    handoff_message: Optional[str] = None,
    update_call: Optional[UpdateCallConfig] = None,
    intro_paraphrase: IntroParaphraseToolConfig | None = None,
    speak_acknowledgement: bool = True,
    handoff_next_node_id: str = "",
    handoff_next_question_id: str = "",
    handoff_source_tts_voice_id: str | None = None,
) -> Any:
    """
    Return a handoff ``FunctionTool`` with the same name/role as ``agent_as_handoff``,
    plus a required ``acknowledgement`` string (spoken on ``AgentHandedOff`` when
    ``speak_acknowledgement`` is True).

    Set ``speak_acknowledgement=False`` for connector section handoffs so the model's
    ``acknowledgement`` argument is not yielded as ``AgentSendText`` (e.g. intro paraphrase
    may still use it).

    ``AgentSendCustom`` with ``type: agent_handoff`` is scheduled for the frontend after the
    acknowledgement is yielded (default 4s delay when ``speak_acknowledgement`` is True) so
    the UI does not switch before TTS finishes. When ``speak_acknowledgement`` is False, the
    custom is sent immediately. Handoff execution (``CallStarted`` on the next agent) is not
    delayed. Metadata is built at ``AgentHandedOff`` time so branch routing is resolved.

    When ``handoff_source_tts_voice_id`` is set (role-play module handoffs), the handoff script
    switches TTS to that voice, speaks the acknowledgement (uninterruptible), waits for estimated
    ack playback, restores the default interviewer voice via ``AgentUpdateCall``, then starts the
    next agent so connector / module intros use the original voice.
    """

    _source_voice = (handoff_source_tts_voice_id or "").strip() or None
    _restore_update_call = update_call
    if _restore_update_call is None and _source_voice:
        _restore_update_call = default_interviewer_update_call_config()

    def _frontend_handoff_meta() -> dict[str, Any]:
        return build_frontend_handoff_metadata(
            agent,
            next_node_id=handoff_next_node_id,
            next_question_id=handoff_next_question_id,
        )

    async def _handoff_fn(
        ctx: ToolEnv,
        acknowledgement: Annotated[
            str,
            "Generate as per the 'Acknowledgement Generation Instructions' section of the system prompt.",
        ],
        event: Any,
    ):
        if isinstance(event, AgentHandedOff):
            if intro_paraphrase is not None:
                try:
                    await apply_intro_paraphrase_from_tool_config(
                        handoff_entry_agent=agent,
                        acknowledgement=acknowledgement,
                        config=intro_paraphrase,
                        env=ctx.turn_env,
                        event=event,
                    )
                except Exception:
                    logger.exception(
                        "acknowledgement_agent_handoff: intro_paraphrase failed; using factory introduction"
                    )
            if handoff_message:
                if LogMetric is not None:
                    yield LogMetric(name="agentstartedspeaking", value=float(time.time()))
                yield AgentSendText(text=handoff_message)
            if speak_acknowledgement:
                ack = (acknowledgement or "").strip()
                if ack:
                    if LogMetric is not None:
                        yield LogMetric(name="agentstartedspeaking", value=float(time.time()))
                    if _source_voice:
                        async for u in _yield_voice_update_call(
                            UpdateCallConfig(voice_id=_source_voice)
                        ):
                            yield u
                        yield AgentSendText(text=ack, interruptible=False)
                        await _wait_for_role_play_ack_tts(ack)
                    else:
                        yield AgentSendText(text=ack)
                schedule_deferred_agent_handoff_custom(
                    ctx.turn_env, _frontend_handoff_meta()
                )
            else:
                yield AgentSendCustom(metadata=_frontend_handoff_meta())
            if _restore_update_call is not None:
                async for u in _yield_voice_update_call(_restore_update_call):
                    yield u
            if _source_voice:
                settle = _role_play_restore_settle_sec()
                if settle > 0:
                    await asyncio.sleep(settle)
            async for output in _call_agent(agent, ctx.turn_env, CallStarted()):
                yield output
            return

        async for output in _call_agent(agent, ctx.turn_env, event):
            yield output

    return construct_function_tool(
        _handoff_fn,
        name=name,
        description=description,
        tool_type=ToolType.HANDOFF,
    )
