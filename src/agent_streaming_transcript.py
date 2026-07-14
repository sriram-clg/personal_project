"""Emit ``AgentSendCustom`` transcript deltas + ``AgentSendText`` chunks for live captions."""

from __future__ import annotations

import re
from collections.abc import AsyncIterator
from typing import Any

from line.events import AgentSendCustom, AgentSendText

_CAPTION_WORD = re.compile(r"\S+\s*")


def caption_chunks_from_text(text: str) -> list[str]:
    """Split spoken text into word-ish segments (word + following whitespace) for progressive captions."""
    s = text or ""
    if not s:
        return []
    parts = _CAPTION_WORD.findall(s)
    return parts if parts else [s]


async def yield_speech_as_streaming_transcript_chunks(full_text: str) -> AsyncIterator[Any]:
    """
    For each caption chunk: ``AgentSendCustom`` (partial transcript) then ``AgentSendText`` (TTS),
    matching :class:`wrappers.guarded_llm_agent.GuardedLlmAgent` ordering. Ends with ``partial: False``.
    """
    chunks = caption_chunks_from_text(full_text)
    if not chunks:
        return
    streamed = False
    for ch in chunks:
        if ch:
            streamed = True
            yield AgentSendCustom(
                metadata={
                    "type": "transcript",
                    "role": "agent",
                    "text": ch,
                    "partial": True,
                }
            )
        yield AgentSendText(text=ch)
    if streamed:
        yield AgentSendCustom(
            metadata={"type": "transcript", "role": "agent", "text": "", "partial": False}
        )
