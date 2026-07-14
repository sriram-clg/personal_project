from __future__ import annotations

from src.api.cartesia_chat_completions import (
    ChatCompletionBody,
    CreateSessionBody,
    _call_payload_with_runtime_config,
)


def test_runtime_config_is_mirrored_into_flow_config() -> None:
    payload = _call_payload_with_runtime_config(
        {"call_id": "demo", "metadata": {"existing": True, "flow_config": {"old": True}}},
        {"flow_id": "new-flow"},
    )

    assert payload["metadata"]["existing"] is True
    assert payload["metadata"]["flow_config"] == {"flow_id": "new-flow"}


def test_create_session_body_accepts_top_level_config() -> None:
    body = CreateSessionBody.model_validate(
        {"call": {"call_id": "demo"}, "config": {"flow_id": "flow-a"}}
    )

    assert body.config == {"flow_id": "flow-a"}


def test_chat_completion_body_accepts_top_level_config() -> None:
    body = ChatCompletionBody.model_validate(
        {
            "messages": [{"role": "user", "content": "hello"}],
            "config": {"flow_id": "flow-b"},
        }
    )

    assert body.config == {"flow_id": "flow-b"}
