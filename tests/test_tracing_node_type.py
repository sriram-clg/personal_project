"""Tests for trace node_type resolution and first-trace global_memory cursor enrichment."""

from __future__ import annotations

from src.logging.tracing_call_turn_io import call_turn_input_payload, call_turn_output_payload
from src.logging.tracing_node_type import (
    KEY_AGENT_NODE_TYPES,
    KEY_AGENT_TRACE_CURSORS,
    enrich_global_memory_for_trace,
    register_agent_trace_metadata,
    resolve_node_type,
)
from src.memory import KEY_CURRENT_NODE_ID, KEY_CURRENT_QUESTION_ID


def test_register_and_resolve_connector_node_type() -> None:
    gm: dict = {}
    register_agent_trace_metadata(
        gm,
        "node_opening",
        node_type="connector",
        node_id="node_opening",
    )
    assert resolve_node_type("node_opening", global_memory=gm) == "connector"


def test_register_and_resolve_module_node_type() -> None:
    gm: dict = {}
    register_agent_trace_metadata(
        gm,
        "node_ice_ICE_1001",
        node_type="ice_breaking",
        node_id="node_ice",
        question_id="ICE_1001",
    )
    assert resolve_node_type("node_ice_ICE_1001", global_memory=gm) == "ice_breaking"


def test_call_turn_payloads_include_node_type() -> None:
    gm: dict = {}
    register_agent_trace_metadata(
        gm,
        "node_ice_ICE_1001",
        node_type="ice_breaking",
        node_id="node_ice",
        question_id="ICE_1001",
    )
    inp = call_turn_input_payload("hello", "node_ice_ICE_1001", global_memory=gm)
    assert inp["node_type"] == "ice_breaking"
    assert inp["user_message"] == "hello"

    out = call_turn_output_payload(
        "hi there",
        "node_ice_ICE_1001",
        global_memory=gm,
    )
    assert out["node_type"] == "ice_breaking"
    assert out["global_memory"][KEY_CURRENT_NODE_ID] == "node_ice"
    assert out["global_memory"][KEY_CURRENT_QUESTION_ID] == "ICE_1001"


def test_braintrust_call_turn_input_omits_user_message() -> None:
    from src.logging.braintrust_tracing import _call_turn_input_payload
    from src.logging.tracing_node_type import sync_trace_registry_env

    gm: dict = {}
    register_agent_trace_metadata(
        gm,
        "node_opening",
        node_type="connector",
        node_id="node_opening",
    )
    env: dict = {}
    sync_trace_registry_env(env, gm)
    inp = _call_turn_input_payload("", "node_opening", env=env)
    assert "user_message" not in inp
    assert inp["node_type"] == "connector"


def test_enrich_global_memory_for_first_trace() -> None:
    gm: dict = {
        KEY_CURRENT_NODE_ID: "",
        KEY_CURRENT_QUESTION_ID: "",
        KEY_AGENT_TRACE_CURSORS: {
            "node_opening": {"node_id": "node_opening", "question_id": ""},
        },
    }
    enriched = enrich_global_memory_for_trace(gm, "node_opening")
    assert enriched[KEY_CURRENT_NODE_ID] == "node_opening"
    assert enriched[KEY_CURRENT_QUESTION_ID] is None


def test_registry_keys_on_global_memory() -> None:
    gm: dict = {}
    register_agent_trace_metadata(gm, "a1", node_type="connector", node_id="a1")
    assert KEY_AGENT_NODE_TYPES in gm
    assert KEY_AGENT_TRACE_CURSORS in gm
