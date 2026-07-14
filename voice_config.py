"""
Pre-call TTS and STT configuration for the voice agent.
Tune voice, model, language, speed, and silence thresholds here.
"""

from __future__ import annotations

import os
from typing import Any

# ─── TTS: voice, model, language, speed ─────────────────────────────────────
# Cartesia SSML on AgentSendText; see SpeedWrapper and src/tts_speed_ssml.py.
TTS_SPEED_RATIO = (os.getenv("TTS_SPEED_RATIO") or "0.75").strip() or "0.75"
TTS_VOICE_ID = "e8e5fffb-252c-436d-b842-8879b84445b6"
TTS_MODEL_ID = "sonic-3.5"
TTS_LANGUAGE = "en"
TTS_PRONUNCIATION_DICT_ID: str | None = None  # Optional: set to a dict ID string if using pronunciation dict

# ─── STT: language and silence thresholds ───────────────────────────────────
# min_volume: 0.0–1.0. Volume threshold for voice activity; audio below = silence. Higher = more aggressive filtering.
# max_silence_duration_secs: Seconds of silence before endpointing. When connector delivers its message,
# this much silence is treated as affirmative and triggers handoff to next agent.
STT_LANGUAGE = "en"

def get_pre_call_config() -> dict[str, Any]:
    """Build the TTS + STT config dict for PreCallResult. Change constants above to tune behaviour."""
    tts_config: dict[str, Any] = {
        "voice_id": TTS_VOICE_ID,
        "model": TTS_MODEL_ID,
        "language": TTS_LANGUAGE
    }
    if TTS_PRONUNCIATION_DICT_ID:
        tts_config["pronunciation_dict_id"] = TTS_PRONUNCIATION_DICT_ID

    stt_config = {
        "language": STT_LANGUAGE
    }

    return {
        "tts": tts_config,
        "stt": stt_config,
    }
