"""Tests for eval_context attachment on call_turn trace outputs."""

from __future__ import annotations

from src.logging.tracing_eval_context import (
    KEY_SCORER_DATA,
    SCORER_DATA_SUPPLEMENT_KEYS,
    SPAN_NATIVE_JUDGE_PATHS,
    attach_eval_context_to_call_turn_output,
    build_node_scoped_assessment_context,
    build_scorer_data,
    build_session_eval_metadata_for_span,
    build_slim_flow_config,
    eval_context_for_trace_metadata,
    record_prior_turn_for_eval,
    refresh_scorer_inputs_for_response,
    register_session_eval_context_on_env,
    screening_results_from_global_memory,
)
from src.logging.tracing_turn_output import merge_call_turn_output, snapshot_call_turn_fields_from_output
from src.memory import (
    KEY_CANDIDATE_INTRO_INFO,
    KEY_CURRENT_NODE_ID,
    KEY_CURRENT_QUESTION_ID,
    KEY_FLOW_ROUTING,
)


_MIN_CONFIG: dict = {
    "company_context": {"company_name": "Acme"},
    "agent_capabilities": {"persona": "recruiter"},
    "supported_languages": ["en-US"],
    "nodes": {
        "node_ice": {
            "type": "module",
            "module_type": "ice_breaking",
            "config": {
                "module_id": "ice_breaking",
                "questions": {
                    "ICE_1001": {"content": {"question_text": "Your name?"}},
                },
            },
        },
    },
}

_MODULE_TOOLS: dict[str, list[str]] = {
    "ice_breaking": ["ask_followup", "ask_retry"],
}


def test_screening_results_from_global_memory() -> None:
    gm = {KEY_FLOW_ROUTING: {"q1": 1, "q2": "2", "bad": "x"}}
    assert screening_results_from_global_memory(gm) == {"q1": 1, "q2": 2}


def test_register_and_attach_eval_context() -> None:
    env: dict = {}
    register_session_eval_context_on_env(
        env,
        company_config_raw=_MIN_CONFIG,
        module_tools_map=_MODULE_TOOLS,
    )
    gm = {KEY_CURRENT_NODE_ID: "node_ice", KEY_FLOW_ROUTING: {"ICE_1001": 0}}
    output: dict = {"response": "hi", "agent_name": "node_ice_ICE_1001", "global_memory": gm}
    attach_eval_context_to_call_turn_output(
        output,
        env,
        input_agent_name="node_ice_ICE_1001",
        output_agent_name="node_ice_ICE_1001",
    )
    ctx = output["eval_context"]
    assert ctx["assessment_context"]["company_context"]["company_name"] == "Acme"
    assert ctx["assessment_context_node_scoped"]["current_node_id"] == "node_ice"
    assert ctx["assessment_context_node_scoped"]["node_config"]["module_type"] == "ice_breaking"
    assert ctx["screening_results"] == {"ICE_1001": 0}
    assert ctx["module_tools"] == _MODULE_TOOLS
    assert ctx["module_tools_for_input_agent"] == ["ask_followup", "ask_retry"]
    assert ctx["supported_languages"] == ["en-US"]


def test_build_node_scoped_assessment_context_resolves_agent_prefix() -> None:
    env: dict = {}
    register_session_eval_context_on_env(env, company_config_raw=_MIN_CONFIG)
    gm = {KEY_CURRENT_NODE_ID: "node_ice"}
    scoped = build_node_scoped_assessment_context(
        _MIN_CONFIG,
        global_memory=gm,
        agent_name="node_ice_ICE_1001",
        env=env,
    )
    assert scoped["current_node_id"] == "node_ice"
    assert scoped["node_config"]["config"]["questions"]["ICE_1001"]["content"]["question_text"] == "Your name?"


def test_enriched_eval_context_fields_not_duplicated_in_scorer_data() -> None:
    env: dict = {}
    register_session_eval_context_on_env(env, company_config_raw=_MIN_CONFIG, module_tools_map=_MODULE_TOOLS)
    snap_key = "_trace_eval_turn_snapshot"
    env[snap_key] = {
        "turn_system_prompt": "You are Brandy",
        "has_ask_followup": True,
        "followup_tool_response": '{"ok": true}',
    }
    gm = {KEY_CURRENT_NODE_ID: "node_ice", KEY_CURRENT_QUESTION_ID: "ICE_1001"}
    output: dict = {
        "response": "hi",
        "agent_name": "node_ice_ICE_1001",
        "global_memory": gm,
        "node_type": "ice_breaking",
    }
    attach_eval_context_to_call_turn_output(
        output,
        env,
        input_agent_name="node_ice_ICE_1001",
        output_agent_name="node_ice_ICE_1001",
        user_input="hello",
        conversation_history_before="Turn 0 — user: hi",
    )
    ctx = output["eval_context"]
    assert ctx["conversation_history_before"] == "Turn 0 — user: hi"
    assert ctx["turn_system_prompt"] == "You are Brandy"
    assert ctx["followup_tool_response"] == '{"ok": true}'
    assert ctx["question_text"] == "Your name?"
    sd = output[KEY_SCORER_DATA]
    assert "user_message" not in sd
    assert "agent_response" not in sd
    assert "conversation_history_before" not in sd
    assert "question_text" not in sd
    assert sd["tool_response"] == '{"ok": true}'
    assert "scorer_inputs" not in output


def test_scorer_data_supplement_only() -> None:
    env: dict = {}
    register_session_eval_context_on_env(env, company_config_raw=_MIN_CONFIG, module_tools_map=_MODULE_TOOLS)
    record_prior_turn_for_eval(env, agent_response="prior reply", original_question="Prior Q?")
    env["_trace_eval_turn_snapshot"] = {
        "followup_tool_response": '{"followup": true}',
    }
    gm = {KEY_CURRENT_NODE_ID: "node_ice", KEY_CURRENT_QUESTION_ID: "ICE_1001"}
    output: dict = {
        "response": "hello",
        "agent_name": "node_ice_ICE_1001",
        "global_memory": gm,
        "classification": "safe",
        "module_memory": {
            "followup_count": 1,
            "followup_count_max": 3,
            "retry_count": 0,
            "retry_count_max": 2,
        },
    }
    attach_eval_context_to_call_turn_output(
        output,
        env,
        input_agent_name="node_ice_ICE_1001",
        output_agent_name="node_ice_ICE_1001",
        user_input="hi",
    )
    sd = output[KEY_SCORER_DATA]
    assert set(sd.keys()).issubset(set(SCORER_DATA_SUPPLEMENT_KEYS))
    assert sd["tool_response"] == '{"followup": true}'
    assert "guardrails_classification" not in sd
    assert "followup_count" not in sd
    assert "agent_name" not in sd
    ctx = output["eval_context"]
    assert ctx["previous_turn"]["original_question"] == "Prior Q?"
    assert ctx["previous_turn"]["agent_response"] == "prior reply"


def test_build_scorer_data_minimal() -> None:
    eval_ctx = {
        "followup_tool_response": '{"x": 1}',
        "conversation_history_before": "should not appear in scorer_data",
    }
    sd = build_scorer_data(eval_ctx, trace_bundle="bundle-text")
    assert sd == {"trace_bundle": "bundle-text", "tool_response": '{"x": 1}'}
    assert "conversation_history_before" not in sd


def test_session_eval_metadata_for_span() -> None:
    env: dict = {}
    register_session_eval_context_on_env(env, company_config_raw=_MIN_CONFIG, module_tools_map=_MODULE_TOOLS)
    gm = {
        KEY_FLOW_ROUTING: {"ICE_1001": 1},
        KEY_CANDIDATE_INTRO_INFO: {"name": "Ada"},
    }
    meta = build_session_eval_metadata_for_span(env, gm)
    assert meta["screening_results"] == {"ICE_1001": 1}
    assert meta["module_tools_map"] == _MODULE_TOOLS
    assert "Ada" in meta["candidate_intro_info_json"]
    assert meta["repetition_filler_max_count"] == 5


def test_refresh_response_syncs_top_level_output_only() -> None:
    output = {
        KEY_SCORER_DATA: {"trace_bundle": "tb", "tool_response": '{"ok": true}'},
        "response": "old",
    }
    refresh_scorer_inputs_for_response(output, "spoken")
    assert output["response"] == "spoken"
    assert output["agent_response"] == "spoken"
    assert output[KEY_SCORER_DATA]["trace_bundle"] == "tb"


def test_eval_context_for_trace_metadata_is_lightweight() -> None:
    env: dict = {}
    register_session_eval_context_on_env(env, company_config_raw=_MIN_CONFIG, module_tools_map=_MODULE_TOOLS)
    output: dict = {
        "global_memory": {KEY_CURRENT_NODE_ID: "node_ice"},
        "agent_name": "node_ice_ICE_1001",
    }
    attach_eval_context_to_call_turn_output(output, env, output_agent_name="node_ice_ICE_1001")
    meta = eval_context_for_trace_metadata(
        output["eval_context"],
        output_agent_name="node_ice_ICE_1001",
    )
    assert meta is not None
    assert meta["has_assessment_context"] is True
    assert meta["current_node_id"] == "node_ice"
    assert "assessment_context" not in meta


def test_build_slim_flow_config_includes_nodes() -> None:
    slim = build_slim_flow_config(_MIN_CONFIG)
    assert "nodes" in slim
    assert "node_ice" in slim["nodes"]
    assert slim["nodes"]["node_ice"]["module_type"] == "ice_breaking"


def test_trace_bundle_in_scorer_data_and_tts_merge() -> None:
    env: dict = {}
    register_session_eval_context_on_env(env, company_config_raw=_MIN_CONFIG, module_tools_map=_MODULE_TOOLS)
    env["_trace_eval_turn_snapshot"] = {
        "child_span_summaries": [
            {"name": "agent_turn", "type": "GENERATION", "output": "hi", "level": "DEFAULT"}
        ]
    }
    input_dict = {"agent_name": "node_ice_ICE_1001", "input": "hello"}
    output: dict = {"response": "streamed", "agent_name": "node_ice_ICE_1001", "global_memory": {}}
    attach_eval_context_to_call_turn_output(
        output,
        env,
        output_agent_name="node_ice_ICE_1001",
        user_input="hello",
        input_payload=input_dict,
    )
    assert "trace_bundle" in output[KEY_SCORER_DATA]
    assert "agent_turn" in output[KEY_SCORER_DATA]["trace_bundle"]
    merged = merge_call_turn_output(
        output,
        {
            KEY_SCORER_DATA: output[KEY_SCORER_DATA],
            "eval_context": output["eval_context"],
        },
        response="delivered",
        streamed="streamed",
        truncated=True,
        normalize_agent_name=lambda x: x,
    )
    assert merged["response"] == "delivered"
    refresh_scorer_inputs_for_response(merged, "delivered")
    assert merged["response"] == "delivered"
    assert merged[KEY_SCORER_DATA]["trace_bundle"] == output[KEY_SCORER_DATA]["trace_bundle"]


def test_snapshot_and_merge_preserve_eval_context() -> None:
    eval_ctx = {"assessment_context": {"flow_id": "x"}, "screening_results": {}}
    scorer = {"trace_bundle": "tb", "tool_response": '{"ok": true}'}
    output = {
        "response": "spoken",
        "agent_name": "a",
        "eval_context": eval_ctx,
        KEY_SCORER_DATA: scorer,
    }
    norm = lambda name: name  # noqa: E731
    fields = snapshot_call_turn_fields_from_output(output, normalize_agent_name=norm)
    assert fields["eval_context"] == eval_ctx
    assert fields[KEY_SCORER_DATA] == scorer
    merged = merge_call_turn_output(
        {"response": "old"},
        fields,
        response="spoken",
        streamed="stream",
        truncated=False,
        normalize_agent_name=norm,
    )
    assert merged["eval_context"] == eval_ctx
    assert merged[KEY_SCORER_DATA] == scorer


def test_span_native_paths_cover_core_judge_vars() -> None:
    for var in (
        "user_message",
        "agent_response",
        "agent_name",
        "guardrails_classification",
        "assessment_context",
        "conversation_history_before",
        "original_question",
    ):
        assert var in SPAN_NATIVE_JUDGE_PATHS
