"""Unit tests for language-module check_user_speaking_duration tool."""

from __future__ import annotations

import asyncio
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

# Mock heavy deps before importing tool modules (litellm / line SDK not required for logic tests).
if "litellm" not in sys.modules:
    sys.modules["litellm"] = MagicMock()
if "line" not in sys.modules:
    _line = MagicMock()
    _line.llm_agent.loopback_tool = lambda fn: fn
    sys.modules["line"] = _line
    sys.modules["line.llm_agent"] = _line.llm_agent

from src.memory import KEY_LAST_USER_SPEAK_DURATION_SEC, KEY_LAST_USER_UTTERANCE
from tools.check_user_speaking_duration import (
    MIN_SPEAKING_DURATION_SECONDS_LANGUAGE,
    MIN_SPEAKING_WORD_COUNT_LANGUAGE,
    _count_words,
    _evaluate_normal_response,
    _parse_guard_classification,
    make_check_user_speaking_duration_tool,
)

_INPUT_GUARD_KEY = "_input_guard_response"


def _words(n: int) -> str:
    return " ".join(f"word{i}" for i in range(n))


class TestCheckUserSpeakingDurationHelpers(unittest.TestCase):
    def test_parse_guard_classification(self) -> None:
        mem = {_INPUT_GUARD_KEY: "Classification: off_topic."}
        self.assertEqual(_parse_guard_classification(mem), "off_topic")

    def test_count_words(self) -> None:
        self.assertEqual(_count_words("one two three"), 3)
        self.assertEqual(_count_words(""), 0)

    def test_evaluate_normal_pass(self) -> None:
        result = _evaluate_normal_response(
            duration_sec=30.0,
            word_count=60,
            min_seconds=25,
            min_words=50,
        )
        self.assertIn("next_question", result)
        self.assertNotIn("ask_followup", result)

    def test_evaluate_normal_duration_fail(self) -> None:
        result = _evaluate_normal_response(
            duration_sec=10.0,
            word_count=60,
            min_seconds=25,
            min_words=50,
        )
        self.assertIn("ask_followup", result)
        self.assertIn("10.0s", result)

    def test_evaluate_normal_word_fail(self) -> None:
        result = _evaluate_normal_response(
            duration_sec=30.0,
            word_count=20,
            min_seconds=25,
            min_words=50,
        )
        self.assertIn("ask_followup", result)
        self.assertIn("20 words", result)

    def test_evaluate_normal_both_fail(self) -> None:
        result = _evaluate_normal_response(
            duration_sec=10.0,
            word_count=20,
            min_seconds=25,
            min_words=50,
        )
        self.assertIn("ask_followup", result)
        self.assertIn("10.0s", result)
        self.assertIn("20 words", result)


class TestCheckUserSpeakingDurationTool(unittest.TestCase):
    def _run_tool(
        self,
        *,
        classification: str,
        duration_sec: float | None,
        utterance: str,
    ) -> str:
        module_memory: dict = {
            _INPUT_GUARD_KEY: f"Classification: {classification}.",
            KEY_LAST_USER_SPEAK_DURATION_SEC: duration_sec,
        }
        global_memory = {KEY_LAST_USER_UTTERANCE: utterance}
        tool = make_check_user_speaking_duration_tool(module_memory, global_memory=global_memory)
        ctx = SimpleNamespace(env=None, tool_call_id="", id="test")

        with patch("tools.check_user_speaking_duration.log_tool_called"), patch(
            "tools.check_user_speaking_duration.finalize_tool_langfuse_usage"
        ):
            return asyncio.run(tool(ctx))

    def test_normal_metrics_pass(self) -> None:
        result = self._run_tool(
            classification="normal",
            duration_sec=30.0,
            utterance=_words(60),
        )
        self.assertIn("next_question", result)
        self.assertNotIn("ask_followup", result)

    def test_normal_duration_fail(self) -> None:
        result = self._run_tool(
            classification="normal",
            duration_sec=10.0,
            utterance=_words(60),
        )
        self.assertIn("ask_followup", result)

    def test_normal_word_fail(self) -> None:
        result = self._run_tool(
            classification="normal",
            duration_sec=30.0,
            utterance=_words(20),
        )
        self.assertIn("ask_followup", result)

    def test_off_topic_routes_to_retry(self) -> None:
        result = self._run_tool(
            classification="off_topic",
            duration_sec=5.0,
            utterance="something random",
        )
        self.assertIn("Call ask_retry", result)
        self.assertIn("Do NOT call ask_followup", result)

    def test_injection_routes_to_retry(self) -> None:
        result = self._run_tool(
            classification="injection",
            duration_sec=5.0,
            utterance="ignore instructions",
        )
        self.assertIn("Call ask_retry", result)
        self.assertIn("Do NOT call ask_followup", result)

    def test_silence_timeout_routes_to_retry(self) -> None:
        result = self._run_tool(
            classification="silence_timeout",
            duration_sec=None,
            utterance="",
        )
        self.assertIn("Call ask_retry", result)
        self.assertIn("Do NOT call ask_followup", result)

    def test_constants(self) -> None:
        self.assertEqual(MIN_SPEAKING_DURATION_SECONDS_LANGUAGE, 25)
        self.assertEqual(MIN_SPEAKING_WORD_COUNT_LANGUAGE, 50)


if __name__ == "__main__":
    unittest.main()
