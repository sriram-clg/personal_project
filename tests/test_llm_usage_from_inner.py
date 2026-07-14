"""Lightweight tests for agent_turn usage gating (no LLM / network)."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.logging.braintrust_tracing import (
    _ENV_KEY_AGENT_CHAT_INVOKED_THIS_TURN as _BT_ENV_KEY_AGENT_CHAT_INVOKED_THIS_TURN,
    mark_agent_chat_invoked_this_turn as bt_mark_agent_chat_invoked_this_turn,
    sanitize_agent_turn_llm_usage as bt_sanitize_agent_turn_llm_usage,
)
from src.logging.langfuse_tracing import (
    _ENV_KEY_AGENT_ACCUMULATED_USAGE,
    _ENV_KEY_AGENT_CHAT_INVOKED_THIS_TURN,
    mark_agent_chat_invoked_this_turn,
    sanitize_agent_turn_llm_usage,
)

_spec = importlib.util.spec_from_file_location(
    "llm_usage_from_inner_testmod",
    _ROOT / "wrappers" / "llm_usage_from_inner.py",
)
assert _spec and _spec.loader
_llm_usage_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_llm_usage_mod)
_agent_usage_from_inner = _llm_usage_mod._agent_usage_from_inner


def _llm_agent_with_stale_response() -> SimpleNamespace:
    return SimpleNamespace(
        _llm=SimpleNamespace(chat=lambda *a, **k: None),
        _last_response=SimpleNamespace(
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, cost=0.01),
            model="gpt-4o-mini",
            choices=[
                SimpleNamespace(
                    usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5)
                )
            ],
        ),
    )


class TestAgentUsageFromInner(unittest.TestCase):
    def test_stale_last_response_ignored_without_chat_flag(self) -> None:
        agent = _llm_agent_with_stale_response()
        self.assertIsNone(_agent_usage_from_inner(agent, {}))

    def test_stale_last_response_ignored_even_with_chat_flag(self) -> None:
        env = {_ENV_KEY_AGENT_CHAT_INVOKED_THIS_TURN: True}
        agent = _llm_agent_with_stale_response()
        self.assertIsNone(_agent_usage_from_inner(agent, env))

    def test_accumulated_usage_when_chat_flag_set(self) -> None:
        env = {
            _ENV_KEY_AGENT_CHAT_INVOKED_THIS_TURN: True,
            _ENV_KEY_AGENT_ACCUMULATED_USAGE: {
                "input_tokens": 100,
                "output_tokens": 50,
                "cost": 0.02,
                "model": "gpt-4o-mini",
            },
        }
        agent = _llm_agent_with_stale_response()
        usage = _agent_usage_from_inner(agent, env)
        self.assertIsNotNone(usage)
        assert usage is not None
        self.assertEqual(usage["input_tokens"], 100)
        self.assertEqual(usage["cost"], 0.02)

    def test_duration_only_returns_none(self) -> None:
        env = {
            _ENV_KEY_AGENT_CHAT_INVOKED_THIS_TURN: True,
            "agent_llm_stream_duration_ms": 1200.0,
        }
        agent = SimpleNamespace(_llm=SimpleNamespace(chat=lambda *a, **k: None))
        self.assertIsNone(_agent_usage_from_inner(agent, env))


class TestSanitizeAgentTurnLlmUsage(unittest.TestCase):
    def test_strips_usage_when_chat_not_invoked(self) -> None:
        raw = {"input_tokens": 1, "output_tokens": 2, "cost": 0.5, "model": "gpt-4o"}
        self.assertIsNone(sanitize_agent_turn_llm_usage({}, raw))
        self.assertIsNone(bt_sanitize_agent_turn_llm_usage({}, raw))

    def test_keeps_usage_when_chat_invoked(self) -> None:
        env: dict[str, object] = {}
        mark_agent_chat_invoked_this_turn(env)
        raw = {"input_tokens": 1, "output_tokens": 2, "cost": 0.5}
        self.assertEqual(sanitize_agent_turn_llm_usage(env, raw), raw)

    def test_braintrust_keeps_usage_when_chat_invoked(self) -> None:
        env: dict[str, object] = {}
        bt_mark_agent_chat_invoked_this_turn(env)
        raw = {"input_tokens": 1, "output_tokens": 2, "cost": 0.5}
        self.assertEqual(bt_sanitize_agent_turn_llm_usage(env, raw), raw)
        self.assertTrue(env.get(_BT_ENV_KEY_AGENT_CHAT_INVOKED_THIS_TURN))


if __name__ == "__main__":
    unittest.main()
