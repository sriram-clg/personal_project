"""Tests for role-play retry counters (total and consecutive)."""

from __future__ import annotations

import unittest

from src.memory import (
    KEY_ROLE_PLAY_RETRY_CONSECUTIVE_COUNT,
    KEY_ROLE_PLAY_RETRY_COUNT,
    ROLE_PLAY_MSG_MAX_CONSECUTIVE_RETRIES,
    ROLE_PLAY_MSG_MAX_RETRIES,
    begin_role_play_user_turn,
    compute_role_play_retry_result,
    end_role_play_user_turn,
    get_role_play_retry_consecutive_max,
    make_module_memory,
    role_play_retries_exhausted,
)


class TestRolePlayRetryCounters(unittest.TestCase):
    def _memory(self, *, total_max: int = 5, consecutive_max: int = 2) -> dict:
        return make_module_memory(
            retry_count_max=total_max,
            role_play_retry_consecutive_max=consecutive_max,
        )

    def test_get_role_play_retry_consecutive_max_defaults_to_total(self) -> None:
        spec = {"control": {"retry_policy": {"max_retries": 5}}}
        self.assertEqual(get_role_play_retry_consecutive_max(spec, 5), 5)

    def test_get_role_play_retry_consecutive_max_from_config(self) -> None:
        spec = {
            "control": {
                "retry_policy": {"max_retries": 5, "max_retries_continuous": 2}
            }
        }
        self.assertEqual(get_role_play_retry_consecutive_max(spec, 5), 2)

    def test_consecutive_limit_triggers_handoff_before_total(self) -> None:
        mem = self._memory(total_max=5, consecutive_max=2)
        begin_role_play_user_turn(mem)
        self.assertIn("1 of 5", compute_role_play_retry_result(mem, "bad", ""))
        end_role_play_user_turn(mem)
        begin_role_play_user_turn(mem)
        self.assertIn("2 of 5", compute_role_play_retry_result(mem, "bad", ""))
        end_role_play_user_turn(mem)
        begin_role_play_user_turn(mem)
        self.assertEqual(
            compute_role_play_retry_result(mem, "bad", ""),
            ROLE_PLAY_MSG_MAX_CONSECUTIVE_RETRIES,
        )
        self.assertEqual(mem[KEY_ROLE_PLAY_RETRY_COUNT], 2)
        self.assertEqual(mem[KEY_ROLE_PLAY_RETRY_CONSECUTIVE_COUNT], 2)

    def test_good_turn_resets_consecutive_not_total(self) -> None:
        mem = self._memory(total_max=5, consecutive_max=2)
        begin_role_play_user_turn(mem)
        compute_role_play_retry_result(mem, "bad", "")
        end_role_play_user_turn(mem)

        begin_role_play_user_turn(mem)
        end_role_play_user_turn(mem)

        begin_role_play_user_turn(mem)
        self.assertIn("2 of 5", compute_role_play_retry_result(mem, "bad", ""))
        self.assertEqual(mem[KEY_ROLE_PLAY_RETRY_COUNT], 2)
        self.assertEqual(mem[KEY_ROLE_PLAY_RETRY_CONSECUTIVE_COUNT], 1)

    def test_total_limit_still_applies(self) -> None:
        mem = self._memory(total_max=2, consecutive_max=2)
        for _ in range(2):
            begin_role_play_user_turn(mem)
            compute_role_play_retry_result(mem, "bad", "")
            end_role_play_user_turn(mem)
        begin_role_play_user_turn(mem)
        self.assertEqual(
            compute_role_play_retry_result(mem, "bad", ""),
            ROLE_PLAY_MSG_MAX_RETRIES,
        )
        self.assertTrue(role_play_retries_exhausted(mem))


if __name__ == "__main__":
    unittest.main()
