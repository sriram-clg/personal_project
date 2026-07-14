"""Braintrust call_turn span duration reflects user-perceived latency."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.logging.braintrust_tracing import (
    _ENV_KEY_AGENT_TURN_STARTED_TS,
    _ENV_KEY_CURRENT_TRACE,
    _ENV_KEY_LAST_TRACE_PENDING_END_NS,
    _ENV_KEY_TURN_RECEIVING_AGENT_NAME,
    _ENV_KEY_TURN_TRACE_START_NS,
    _ENV_KEY_TURN_USER_INPUT,
    _ENV_KEY_USER_TURN_ENDED_TS,
    _compute_turn_latency_ms,
    _pending_end_ns_for_call_turn,
    end_turn_trace,
)


class TestBraintrustCallTurnLatency(unittest.TestCase):
    def test_compute_turn_latency_uses_braintrust_env_keys(self) -> None:
        env = {
            _ENV_KEY_USER_TURN_ENDED_TS: 10.0,
            _ENV_KEY_AGENT_TURN_STARTED_TS: 10.75,
        }
        self.assertEqual(_compute_turn_latency_ms(env), 750.0)

    def test_pending_end_ns_matches_perceived_latency(self) -> None:
        env = {
            _ENV_KEY_TURN_TRACE_START_NS: 1_000_000_000_000,
            _ENV_KEY_USER_TURN_ENDED_TS: 5.0,
            _ENV_KEY_AGENT_TURN_STARTED_TS: 5.5,
        }
        turn_ms = _compute_turn_latency_ms(env)
        self.assertEqual(turn_ms, 500.0)
        end_ns = _pending_end_ns_for_call_turn(env, turn_ms)
        self.assertEqual(end_ns, 1_000_000_000_000 + 500_000_000)

    def test_pending_end_ns_pins_to_start_when_agent_never_spoke(self) -> None:
        env = {
            _ENV_KEY_TURN_TRACE_START_NS: 2_000_000_000_000,
            _ENV_KEY_USER_TURN_ENDED_TS: 3.0,
        }
        end_ns = _pending_end_ns_for_call_turn(env, None)
        self.assertEqual(end_ns, 2_000_000_000_000)

    def test_end_turn_trace_stashes_pending_end_ns(self) -> None:
        class _FakeRoot:
            def __init__(self) -> None:
                self.logs: list[dict] = []

            def log(self, **kwargs: object) -> None:
                self.logs.append(dict(kwargs))

        root = _FakeRoot()
        env: dict[str, object] = {
            _ENV_KEY_CURRENT_TRACE: root,
            _ENV_KEY_TURN_TRACE_START_NS: 3_000_000_000_000,
            _ENV_KEY_USER_TURN_ENDED_TS: 1.0,
            _ENV_KEY_AGENT_TURN_STARTED_TS: 1.25,
            _ENV_KEY_TURN_USER_INPUT: "hello",
            _ENV_KEY_TURN_RECEIVING_AGENT_NAME: "agent_1",
        }

        end_turn_trace(env, response="hi there", agent_name="agent_1")

        pending = env.get(_ENV_KEY_LAST_TRACE_PENDING_END_NS)
        self.assertEqual(pending, 3_000_000_000_000 + 250_000_000)
        metrics = next(
            (log.get("metrics") for log in root.logs if log.get("metrics")),
            None,
        )
        self.assertIsNotNone(metrics)
        assert metrics is not None
        self.assertAlmostEqual(metrics["duration"], 0.25, places=6)


if __name__ == "__main__":
    unittest.main()
