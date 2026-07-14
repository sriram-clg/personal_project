"""
SpeedWrapper: prepend Cartesia SSML ``<speed ratio="…"/>`` once per agent speech turn.

Applied at session scope (outside module agents) so Langfuse and frontend transcripts
see untagged text from inner agents; only the first non-empty ``AgentSendText`` of each
turn sent to TTS receives the SSML prefix (see Cartesia SSML speed docs).

Per-chunk SSML on streamed LLM deltas forces discrete TTS segments and glued-word
artifacts in audio. Disable entirely with env ``TTS_SPEED_SSML_DISABLED=1``.
"""

from __future__ import annotations

from typing import Any, AsyncIterator

from line.events import AgentSendText

from src.tts_speed_ssml import OncePerTurnSpeedTagger


def _is_new_agent_speech_turn_event(event: Any) -> bool:
    """Events that begin a new stretch of agent TTS for this wrapper."""
    try:
        from line.events import AgentTurnEnded, CallStarted, UserTurnEnded
    except ImportError:
        return False
    return isinstance(event, (CallStarted, UserTurnEnded, AgentTurnEnded))


class SpeedWrapper:
    def __init__(self, inner_agent: Any) -> None:
        self._inner = inner_agent
        self._speed_tagger = OncePerTurnSpeedTagger()
        self.run_filter = list(getattr(inner_agent, "run_filter", []))
        self.cancel_filter = getattr(inner_agent, "cancel_filter", [])

    async def process(self, env: Any, event: Any) -> AsyncIterator[Any]:
        if _is_new_agent_speech_turn_event(event):
            self._speed_tagger.mark_new_turn()
        async for output in self._inner.process(env, event):
            if isinstance(output, AgentSendText):
                text = getattr(output, "text", "") or ""
                tagged = self._speed_tagger.prepare_chunk(text)
                if tagged != text:
                    if hasattr(output, "model_copy"):
                        yield output.model_copy(update={"text": tagged})
                    else:
                        yield AgentSendText(text=tagged)
                else:
                    yield output
            else:
                yield output
