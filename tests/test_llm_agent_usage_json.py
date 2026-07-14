"""Tests for LlmAgent LiteLLM usage JSON file logging."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.logging import llm_agent_usage_json as mod


class TestLlmAgentUsageJson(unittest.TestCase):
    def tearDown(self) -> None:
        os.environ.pop("LLM_AGENT_USAGE_JSON", None)

    def test_disabled_when_env_unset(self) -> None:
        self.assertIsNone(mod.llm_agent_usage_json_path())

    def test_append_writes_record(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "usage.json"
            os.environ["LLM_AGENT_USAGE_JSON"] = str(out)
            chunk = SimpleNamespace(
                usage=SimpleNamespace(
                    prompt_tokens=10,
                    completion_tokens=5,
                    total_tokens=15,
                    cost=0.001,
                ),
                choices=[SimpleNamespace(finish_reason="stop")],
                model="gpt-test",
            )
            mod.append_llm_agent_usage_record(
                agent=SimpleNamespace(_langfuse_agent_name="QuestionAgent"),
                env={"session_id": "call_abc"},
                stream=SimpleNamespace(
                    _llm_kwargs_for_log={"model": "gpt-test", "stream": True, "messages": []}
                ),
                last_chunk=chunk,
                usage={"input_tokens": 10, "output_tokens": 5, "cost": 0.001, "model": "gpt-test"},
                stream_duration_ms=1200.0,
            )
            data = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(data["version"], 1)
            self.assertEqual(len(data["records"]), 1)
            rec = data["records"][0]
            self.assertEqual(rec["session_id"], "call_abc")
            self.assertEqual(rec["agent_name"], "QuestionAgent")
            self.assertEqual(rec["usage"]["input_tokens"], 10)
            self.assertEqual(rec["usage_raw"]["prompt_tokens"], 10)
            self.assertEqual(rec["stream_duration_ms"], 1200.0)
            self.assertEqual(rec["finish_reason"], "stop")


if __name__ == "__main__":
    unittest.main()
