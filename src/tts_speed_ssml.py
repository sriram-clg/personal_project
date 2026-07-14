"""Cartesia SSML speed control for TTS (not logged to Langfuse)."""

from __future__ import annotations

import os
import re

_DEFAULT_TTS_SPEED_RATIO = "0.75"
_SPEED_TAG_RE = re.compile(r'^(\s*<speed\s+ratio="[^"]*"/>\s*)+', re.IGNORECASE)


def get_tts_speed_ratio() -> str:
    """Speech rate for Cartesia ``<speed ratio="…"/>`` (env ``TTS_SPEED_RATIO``)."""
    raw = (os.getenv("TTS_SPEED_RATIO") or _DEFAULT_TTS_SPEED_RATIO).strip()
    return raw or _DEFAULT_TTS_SPEED_RATIO


def speed_tag_for_ratio(ratio: str | None = None) -> str:
    """SSML prefix prepended once at the start of each agent speech turn (Cartesia TTS)."""
    r = (ratio or get_tts_speed_ratio()).strip() or _DEFAULT_TTS_SPEED_RATIO
    return f'<speed ratio="{r}"/>'


def strip_tts_speed_ssml_prefix(text: str) -> str:
    """Remove leading ``<speed ratio="…"/>`` tag(s) for observability / transcript text."""
    if not text:
        return text or ""
    return _SPEED_TAG_RE.sub("", text, count=1)


def apply_tts_speed_tag(text: str, tag: str) -> str:
    """Prepend *tag* once; no-op if *text* already starts with the same tag."""
    if not text:
        return text
    if text.startswith(tag):
        return text
    if strip_tts_speed_ssml_prefix(text) != text:
        return text
    return f"{tag}{text}"


def speed_ssml_disabled_from_env() -> bool:
    """True when ``TTS_SPEED_SSML_DISABLED`` is set (skip speed tags on TTS)."""
    return (os.getenv("TTS_SPEED_SSML_DISABLED") or "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


class OncePerTurnSpeedTagger:
    """Prepend speed SSML on the first non-empty chunk of each agent speech turn."""

    def __init__(
        self,
        *,
        tag: str | None = None,
        disabled: bool | None = None,
    ) -> None:
        self._tag = tag if tag is not None else speed_tag_for_ratio()
        self._disabled = speed_ssml_disabled_from_env() if disabled is None else disabled
        self._prepend_on_next_non_empty = True

    def mark_new_turn(self) -> None:
        self._prepend_on_next_non_empty = True

    def prepare_chunk(self, text: str) -> str:
        if self._disabled or not (text or "").strip():
            return text
        if not self._prepend_on_next_non_empty:
            return text
        self._prepend_on_next_non_empty = False
        return apply_tts_speed_tag(text, self._tag)
