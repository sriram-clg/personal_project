"""Intro agent_turn uses the same start/finish path as call_turn (no cost on static intro)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.logging.langfuse_tracing import (
    _ENV_KEY_AGENT_TURN_GEN,
    _ENV_KEY_CURRENT_TRACE,
    finish_agent_turn_trace,
    has_agent_turn_span,
    start_agent_turn_span,
)


class _FakeGen:
    def __init__(self) -> None:
        self.start_kw: dict | None = None
        self.updates: list[dict] = []
        self.end_kw: dict | None = None

    def update(self, **kwargs: object) -> None:
        self.updates.append(dict(kwargs))

    def end(self, **kwargs: object) -> None:
        self.end_kw = dict(kwargs)


class _FakeRoot:
    def __init__(self) -> None:
        self.agent_turn: _FakeGen | None = None

    def start_observation(self, **kwargs: object) -> _FakeGen:
        if kwargs.get("name") == "agent_turn":
            self.agent_turn = _FakeGen()
            self.agent_turn.start_kw = dict(kwargs)
            return self.agent_turn
        return _FakeGen()


class TestIntroAgentTurnSpan(unittest.TestCase):
    def test_intro_uses_start_and_finish_agent_turn_trace(self) -> None:
        root = _FakeRoot()
        env: dict[str, object] = {_ENV_KEY_CURRENT_TRACE: root}
        intro_start_ns = 2_000_000_000

        start_agent_turn_span(
            env,
            agent_name="connector_1",
            prompt="You are the connector.",
            trace_root=root,
            gen_start_ns=intro_start_ns,
        )
        self.assertTrue(has_agent_turn_span(env))

        finish_agent_turn_trace(
            env,
            "connector_1",
            "You are the connector.",
            "Welcome to the interview.",
            None,
        )
        self.assertFalse(has_agent_turn_span(env))

        self.assertIsNotNone(root.agent_turn)
        assert root.agent_turn is not None
        start = root.agent_turn.start_kw or {}
        self.assertNotIn("usage_details", start)
        self.assertNotIn("cost_details", start)
        self.assertNotIn("model", start)

        output_update = next(
            (u for u in root.agent_turn.updates if "output" in u),
            None,
        )
        self.assertIsNotNone(output_update)
        assert output_update is not None
        self.assertEqual(output_update.get("output"), "Welcome to the interview.")
        self.assertIsNone(output_update.get("usage_details"))
        self.assertIsNone(output_update.get("cost_details"))
        self.assertIsNone(output_update.get("model"))
        meta_update = next(
            (u for u in root.agent_turn.updates if "metadata" in u),
            None,
        )
        self.assertIsNotNone(meta_update)
        assert meta_update is not None
        self.assertEqual((meta_update.get("metadata") or {}).get("duration_ms"), 0.0)


if __name__ == "__main__":
    unittest.main()
