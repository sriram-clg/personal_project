"""
Build the interview flow agent using prompts fetched from Langfuse.

Uses the same node/agent structure and tools as the previous factory; the inner LLM
system prompts (and connector intro text) come from Langfuse, compiled with
variables from the company config. Optional Langfuse ``connector_instructions`` is compiled into
``{{connector_instructions}}`` on the first question when connector delivery is merged; standalone
connectors use ``Connector_Prompt``.
Guard, tool, and question-delivery prompt objects are prefetched
once via prefetch_runtime_llm_prompts; runtime paths only compile.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any, NamedTuple

logger = logging.getLogger(__name__)

_FLOW_BRANCH = "[FlowBranch]"

# File to dump compiled prompts for verification (set LANGFUSE_PROMPTS_DUMP_FILE to override)
_PROMPTS_DUMP_FILE = os.getenv("LANGFUSE_PROMPTS_DUMP_FILE", "langfuse_prompts_dump.txt")
_GAP_BETWEEN_PROMPTS = 5  # blank lines between each dumped prompt

# Cartesia TTS voice for role_play when ``content.tts_voice_id`` / ``voice_id`` is absent.
DEFAULT_ROLE_PLAY_TTS_VOICE_ID = "f9836c6e-a0bd-460e-9d3c-f7299fa60f94"


def _resolve_role_play_tts_voice_id(question_spec: dict[str, Any]) -> str:
    """Cartesia voice UUID for a role-play question (config override or default)."""
    content = question_spec.get("content") or question_spec
    voice_id = DEFAULT_ROLE_PLAY_TTS_VOICE_ID
    if isinstance(content, dict):
        raw = content.get("tts_voice_id") or content.get("voice_id")
        if isinstance(raw, str) and raw.strip():
            voice_id = raw.strip()
    return voice_id


import litellm
from langfuse import Langfuse
from line.llm_agent import LlmAgent, LlmConfig
from line.llm_agent.tools.system import UpdateCallConfig

from src.acknowledgement_agent_handoff import (
    acknowledgement_agent_handoff,
    default_interviewer_update_call_config,
)

from agents.connector_agent import AutoHandoffConnectorAgent
from agents.input_guard import DEFAULT_GUARD_MODEL
from agents.relevance_guard import DEFAULT_RELEVANCE_MODEL
from src.logging.tracing_node_type import register_agent_trace_metadata
from src.memory import (
    KEY_CANDIDATE_INTRO_INFO,
    KEY_CONNECTOR_RETRY_COUNT_MAX,
    KEY_FIRST_QUESTION_BODY_WITHOUT_CONNECTOR,
    KEY_FLOW_ROUTING,
    KEY_FLOW_STRUCTURE,
    KEY_INTERVIEW_TRANSCRIPT,
    KEY_LAST_AGENT_TEXT,
    KEY_MERGED_CONNECTOR_DELIVERY,
    make_global_memory,
    make_module_memory,
    get_followup_retry_limits,
    get_role_play_retry_consecutive_max,
)
from wrappers.pre_speak_gate_agent import GATE_MODE_PRE, GATE_MODE_POST
from tools.tools_wrapper_config import (
    assemble_module_tools,
    effective_module_id,
    maybe_wrap_handoff_with_pre_speak,
    module_intro_paraphrase_enabled,
    wrap_module_question_agent,
)
from src.question_intro_paraphrase import IntroParaphraseToolConfig
from src.config import load_company_config
from src.config.types import ConnectorNode, EdgeConfig, FlowConfig, ModuleNode
from src.handoff_tool_names import next_question_tool_name, next_section_tool_name
from src.cartetia_silence import CONNECTOR_INTRO_AUTO_HANDOFF_USER_TEXT
from src.llm_defaults import (
    litellm_openai_model as _litellm_openai_model_from_env_value,
    resolve_main_llm_model,
)
from src.flow.decision import (
    branch_condition_value,
    order_branch_edges,
    resolve_decision_point,
    routing_keys_from_edges,
)
from src.flow.topology import (
    bfs_visited_node_ids,
    collect_consecutive_connector_chain_ids_above,
    connector_ids_on_path_to_first_module,
    connector_precedes_role_play_module,
    edges_by_from_list,
    first_connector_node_id_in_flow,
    first_module_node_after,
    merge_connector_delivery_contents,
    skip_connectors_forward,
)
from tools.ask_retry import make_ask_retry_tool
from prompts.langfuse_prompts import (
    ACKNOWLEDGEMENT_INSTRUCTIONS_PROMPT,
    CONNECTOR_INSTRUCTIONS_PROMPT,
    CONNECTOR_PROMPT,
    CONNECTOR_PROMPT_GENERATIVE,
    GUARD_PROMPT_CLASSIFY,
    GUARD_PROMPT_CLASSIFY_ROLE_PLAY,
    RELEVANCE_GUARD_PROMPT_CLASSIFY,
    LABEL_ACKNOWLEDGEMENT_INSTRUCTIONS,
    LABEL_CONNECTOR,
    LABEL_CONNECTOR_GENERATIVE,
    LABEL_CONNECTOR_INSTRUCTIONS,
    LABEL_GUARD_CLASSIFY,
    LABEL_GUARD_CLASSIFY_ROLE_PLAY,
    LABEL_RELEVANCE_GUARD_CLASSIFY,
    LABEL_MODULE_DEFAULT,
    LABEL_QUESTION_DELIVERY_AGENT,
    LABEL_ROLE_PLAY_SEGMENTS,
    QUESTION_DELIVERY_AGENT_PROMPT,
    ROLE_PLAY_OPENING_LINE_DEFAULT,
    ROLE_PLAY_OPENING_PERSONA_MAX_CHARS,
    ROLE_PLAY_OPENING_SEED_DEFAULT,
    ROLE_PLAY_OPENING_SYSTEM,
    ROLE_PLAY_OPENING_TEMPERATURE,
    ROLE_PLAY_SCENARIO_ID_TO_FOLDER,
    ROLE_PLAY_SEGMENT_DATA,
    ROLE_PLAY_SEGMENT_GOALS,
    ROLE_PLAY_SEGMENT_PERSONA,
    LABEL_TOOL_CONNECTOR_RETRY,
    LABEL_TOOL_GENERATIVE_FOLLOWUP,
    LABEL_TOOL_RETRY,
    LABEL_TOOL_ROLE_PLAY_GOAL_REPORT,
    LABEL_TOOL_ROLE_PLAY_GOAL_USAGE,
    LABEL_TOOL_ROLE_PLAY_RETRY_USAGE,
    LABEL_TOOL_SELECTIVE_FOLLOWUP,
    LABEL_TOOL_USAGE,
    MODULE_PROMPT_DEFAULT_NAME,
    MODULE_TYPE_TO_LABEL,
    MODULE_TYPE_TO_PROMPT,
    TOOL_PROMPT_CONNECTOR_RETRY,
    TOOL_PROMPT_FOLLOWUP_RETRY_USAGE,
    TOOL_PROMPT_GENERATIVE_FOLLOWUP,
    TOOL_PROMPT_RETRY,
    TOOL_PROMPT_ROLE_PLAY_GOAL_REPORT,
    TOOL_PROMPT_ROLE_PLAY_GOAL_USAGE,
    TOOL_PROMPT_ROLE_PLAY_RETRY_USAGE,
    TOOL_PROMPT_SELECTIVE_FOLLOWUP,
    role_play_langfuse_prompt_label_metadata,
    role_play_segment_prompt_name,
)
from src.llm_usage_capture import inject_usage_capture
from prompts.module_prompt_variable_values import (
    collect_module_variable_values,
    information_available_to_agent_block,
    variables_for_module_prompt,
    company_context_nl,
    agent_persona_nl,
    languages_str,
)
from wrappers.branch_dispatch_agent import BranchDispatchAgent

_PROMPT_CACHE: dict[str, Any] = {}
_TOOL_USAGE_TEXT_CACHE: dict[str, str] = {}
_ACKNOWLEDGEMENT_INSTRUCTIONS_TEXT_CACHE: dict[str, str] = {}
_ROLE_PLAY_GOAL_USAGE_TEXT_CACHE: dict[str, str] = {}
_ROLE_PLAY_RETRY_USAGE_TEXT_CACHE: dict[str, str] = {}


def _strip_quotes(val: str | None) -> str | None:
    if val and len(val) >= 2 and val[0] == '"' and val[-1] == '"':
        return val[1:-1]
    return val


def _guard_model() -> str:
    return _strip_quotes(os.getenv("OPENAI_GUARD_MODEL")) or DEFAULT_GUARD_MODEL


def _edge_into_node(flow: FlowConfig, to_nid: str):
    for e in flow.edges:
        if e.to_node == to_nid:
            return e
    return None


def _question_ids_for_module(
    flow: FlowConfig,
    node: ModuleNode,
    from_nid: str | None,
    screening_results: dict | None,
) -> list[str]:
    edge = _edge_into_node(flow, node.node_id) if from_nid else None
    if edge:
        return resolve_decision_point(edge, screening_results or {})
    return list((node.config or {}).get("questions", {}).keys())


def build_flow_structure_text(flow: FlowConfig) -> str:
    """Build a natural-language, parseable description of the interview flow for global memory.
    Format includes node_id per section so the retry tool can parse and compute current position.
    """
    order = bfs_visited_node_ids(flow)
    parts: list[str] = []
    total_questions = 0
    for idx, nid in enumerate(order, 1):
        node = flow.nodes.get(nid)
        if not isinstance(node, ModuleNode):
            continue
        name = (node.module_name or node.module_type or nid).strip()
        qids = list((node.config or {}).get("questions", {}).keys())
        n = len(qids)
        total_questions += n
        parts.append(f"Section {idx} [{nid}] — {name}: {n} question(s).")
    if not parts:
        return "The interview flow has no sections."
    return f"The interview has {len(parts)} section(s) and {total_questions} question(s) in total. " + " ".join(parts)


def _relevance_model() -> str:
    return _strip_quotes(os.getenv("OPENAI_RELEVANCE_MODEL")) or DEFAULT_RELEVANCE_MODEL


def _form_assist_config(node: ModuleNode) -> dict[str, Any]:
    cfg = (node.config or {}).get("form_assist") or {}
    return cfg if isinstance(cfg, dict) else {}


def _is_form_assist_node(node: ModuleNode) -> bool:
    cfg = _form_assist_config(node)
    return bool(cfg.get("enabled"))


def _build_form_frontend_payload(node: ModuleNode, question_id: str, question_spec: dict[str, Any]) -> dict[str, Any]:
    cfg = _form_assist_config(node)
    frontend = cfg.get("frontend") or {}
    if not isinstance(frontend, dict):
        frontend = {}
    content = question_spec.get("content") or question_spec
    payload = dict(frontend)
    payload.setdefault("title", node.module_name or "Form Helper")
    payload.setdefault("description", content.get("question_text") or "Complete the form and ask for help if needed.")
    payload.setdefault("submit_label", "Continue")
    payload.setdefault("fields", frontend.get("fields") or content.get("form_fields") or [])
    return payload


def _llm_extra(api_base: str | None, *, enable_parallel_tool_calls: bool = True) -> dict[str, Any]:
    extra: dict[str, Any] = {
        "stream_options": {"include_usage": True},  # so last stream chunk has usage for Langfuse
    }
    if enable_parallel_tool_calls:
        extra["parallel_tool_calls"] = False
    if api_base:
        extra["api_base"] = api_base
    return extra


def _get_langfuse_client() -> Langfuse:
    return Langfuse()


def get_prompt_from_langfuse(name: str, label: str | None = "test") -> Any:
    """Fetch a prompt from Langfuse by name, with optional label. Caches by (name, label)."""
    cache_key = f"{name}:{label or 'default'}"
    if cache_key not in _PROMPT_CACHE:
        try:
            client = _get_langfuse_client()
            if label:
                prompt_obj = client.get_prompt(name, label=label)
            else:
                prompt_obj = client.get_prompt(name)
        except Exception as e:
            raise RuntimeError(
                f"Langfuse prompt fetch failed for {name!r} (label={label!r}): {e}"
            ) from e
        _PROMPT_CACHE[cache_key] = prompt_obj
    return _PROMPT_CACHE[cache_key]


class RuntimeLlmPrompts(NamedTuple):
    """Langfuse prompt objects for guard, LLM tools, and question delivery; fetched once at agent build."""

    guard_classify: Any
    guard_classify_role_play: Any
    relevance_classify: Any | None
    tool_generative_followup: Any
    tool_selective_followup: Any
    tool_retry: Any
    tool_connector_retry: Any
    connector_instructions: Any | None
    tool_role_play_goal_report: Any
    question_delivery: Any


def prefetch_non_llm_agent_prompts() -> RuntimeLlmPrompts:
    """Warm Langfuse caches for prompts not used as LlmAgent system prompts.

    This runs at call initialization so guard/tool/question-delivery and related helper
    prompts do not incur first-turn fetch latency.
    """
    # Prefetch prompt objects used by non-LlmAgent paths.
    runtime = prefetch_runtime_llm_prompts()
    # Warm compiled text caches for static helper snippets.
    get_tool_usage_prompt_text()
    get_acknowledgement_instructions_text()
    get_role_play_goal_tool_usage_text()
    get_role_play_retry_tool_usage_text()
    return runtime


def _get_optional_prompt_from_langfuse(name: str, label: str | None = "test") -> Any | None:
    try:
        return get_prompt_from_langfuse(name, label=label)
    except Exception:
        return None


def prefetch_runtime_llm_prompts() -> RuntimeLlmPrompts:
    """Fetch guard, tool, and question-delivery prompts from Langfuse during build_flow_agent_from_langfuse."""
    return RuntimeLlmPrompts(
        guard_classify=get_prompt_from_langfuse(GUARD_PROMPT_CLASSIFY, label=LABEL_GUARD_CLASSIFY),
        guard_classify_role_play=get_prompt_from_langfuse(
            GUARD_PROMPT_CLASSIFY_ROLE_PLAY, label=LABEL_GUARD_CLASSIFY_ROLE_PLAY
        ),
        relevance_classify=_get_optional_prompt_from_langfuse(
            RELEVANCE_GUARD_PROMPT_CLASSIFY, label=LABEL_RELEVANCE_GUARD_CLASSIFY
        ),
        tool_generative_followup=get_prompt_from_langfuse(
            TOOL_PROMPT_GENERATIVE_FOLLOWUP, label=LABEL_TOOL_GENERATIVE_FOLLOWUP
        ),
        tool_selective_followup=get_prompt_from_langfuse(
            TOOL_PROMPT_SELECTIVE_FOLLOWUP, label=LABEL_TOOL_SELECTIVE_FOLLOWUP
        ),
        tool_retry=get_prompt_from_langfuse(TOOL_PROMPT_RETRY, label=LABEL_TOOL_RETRY),
        tool_connector_retry=get_prompt_from_langfuse(
            TOOL_PROMPT_CONNECTOR_RETRY, label=LABEL_TOOL_CONNECTOR_RETRY
        ),
        connector_instructions=_get_optional_prompt_from_langfuse(
            CONNECTOR_INSTRUCTIONS_PROMPT, label=LABEL_CONNECTOR_INSTRUCTIONS
        ),
        tool_role_play_goal_report=get_prompt_from_langfuse(
            TOOL_PROMPT_ROLE_PLAY_GOAL_REPORT, label=LABEL_TOOL_ROLE_PLAY_GOAL_REPORT
        ),
        question_delivery=get_prompt_from_langfuse(
            QUESTION_DELIVERY_AGENT_PROMPT, label=LABEL_QUESTION_DELIVERY_AGENT
        ),
    )


def get_tool_usage_prompt_text(label: str | None = None) -> str:
    """Fetch Tools/Followup_Retry_Tool_Usage from Langfuse (no variables), compile and return text. Cached per label."""
    if label is None:
        label = LABEL_TOOL_USAGE
    cache_key = label or "default"
    if cache_key not in _TOOL_USAGE_TEXT_CACHE:
        prompt_obj = get_prompt_from_langfuse(TOOL_PROMPT_FOLLOWUP_RETRY_USAGE, label=label)
        compiled = prompt_obj.compile()
        _TOOL_USAGE_TEXT_CACHE[cache_key] = _compiled_to_system_text(compiled)
    return _TOOL_USAGE_TEXT_CACHE[cache_key]


def get_acknowledgement_instructions_text(label: str | None = None) -> str:
    """Fetch Acknowledgement_Instructions from Langfuse (no variables), compile and return text. Cached per label."""
    if label is None:
        label = LABEL_ACKNOWLEDGEMENT_INSTRUCTIONS
    cache_key = label or "default"
    if cache_key not in _ACKNOWLEDGEMENT_INSTRUCTIONS_TEXT_CACHE:
        prompt_obj = get_prompt_from_langfuse(ACKNOWLEDGEMENT_INSTRUCTIONS_PROMPT, label=label)
        compiled = prompt_obj.compile()
        _ACKNOWLEDGEMENT_INSTRUCTIONS_TEXT_CACHE[cache_key] = _compiled_to_system_text(compiled)
    return _ACKNOWLEDGEMENT_INSTRUCTIONS_TEXT_CACHE[cache_key]


def get_role_play_goal_tool_usage_text(label: str | None = None) -> str:
    """Fetch Tools/Role_Play_Goal_Tool_Usage from Langfuse (no variables). Cached per label."""
    if label is None:
        label = LABEL_TOOL_ROLE_PLAY_GOAL_USAGE
    cache_key = label or "default"
    if cache_key not in _ROLE_PLAY_GOAL_USAGE_TEXT_CACHE:
        prompt_obj = get_prompt_from_langfuse(TOOL_PROMPT_ROLE_PLAY_GOAL_USAGE, label=label)
        compiled = prompt_obj.compile()
        _ROLE_PLAY_GOAL_USAGE_TEXT_CACHE[cache_key] = _compiled_to_system_text(compiled)
    return _ROLE_PLAY_GOAL_USAGE_TEXT_CACHE[cache_key]


def get_role_play_retry_tool_usage_text(label: str | None = None) -> str:
    """Fetch ``Tools/Role_Play_Retry_Tool_Usage`` from Langfuse (no variables). Cached per label."""
    if label is None:
        label = LABEL_TOOL_ROLE_PLAY_RETRY_USAGE
    cache_key = label or "default"
    if cache_key not in _ROLE_PLAY_RETRY_USAGE_TEXT_CACHE:
        prompt_obj = get_prompt_from_langfuse(TOOL_PROMPT_ROLE_PLAY_RETRY_USAGE, label=label)
        compiled = prompt_obj.compile()
        _ROLE_PLAY_RETRY_USAGE_TEXT_CACHE[cache_key] = _compiled_to_system_text(compiled)
    return _ROLE_PLAY_RETRY_USAGE_TEXT_CACHE[cache_key]


def compile_role_play_goal_report_tool_description(prompt_obj: Any, goals_text: str) -> str:
    """Compile ``Tools/Role_Play_Goal_Report`` with ``goals`` for the milestone tool function description."""
    compiled = prompt_obj.compile(goals=goals_text or "")
    return _compiled_to_system_text(compiled)


def _compiled_to_system_text(compiled: Any) -> str:
    """Turn Langfuse compiled result (string or list of messages) into a single system prompt string."""
    if isinstance(compiled, str):
        return compiled.strip()
    if isinstance(compiled, list):
        parts = []
        for msg in compiled:
            role = msg.get("role", "")
            content = msg.get("content") or ""
            if content:
                parts.append(f"[{role}]\n{content}")
        return "\n\n".join(parts).strip() if parts else ""
    return str(compiled).strip()


def fetch_role_play_segments(scenario_id: str) -> dict[str, str]:
    """
    Load persona, data, and goals text from Langfuse for a scenario id (e.g. RP_0007).

    Expects prompts at ``RolePlay/<folder>/persona`` (and ``data``, ``goals``) using
    ``ROLE_PLAY_SCENARIO_ID_TO_FOLDER`` in ``prompts.langfuse_prompts``.
    """
    sid = (scenario_id or "").strip()
    if not sid:
        raise ValueError("role_play scenario_id is empty")
    folder = ROLE_PLAY_SCENARIO_ID_TO_FOLDER.get(sid)
    if not folder:
        known = ", ".join(sorted(ROLE_PLAY_SCENARIO_ID_TO_FOLDER))
        raise KeyError(
            f"Unknown role_play scenario_id {sid!r}; add it to ROLE_PLAY_SCENARIO_ID_TO_FOLDER. Known: {known}"
        )
    label = LABEL_ROLE_PLAY_SEGMENTS
    out: dict[str, str] = {}
    for key, seg in (
        ("persona", ROLE_PLAY_SEGMENT_PERSONA),
        ("data", ROLE_PLAY_SEGMENT_DATA),
        ("goals", ROLE_PLAY_SEGMENT_GOALS),
    ):
        name = role_play_segment_prompt_name(folder, seg)
        prompt_obj = get_prompt_from_langfuse(name, label=label)
        compiled = prompt_obj.compile()
        out[key] = _compiled_to_system_text(compiled)
    return out


def _replace_template_variables(text: str, variables: dict[str, Any]) -> str:
    """
    Replace any remaining {{variable_name}} placeholders in text with values from config.
    Ensures every template variable is substituted from the passed variables dict.
    Values are stringified; missing keys become empty string.
    """
    if not text:
        return text

    def replacer(match: re.Match[str]) -> str:
        key = match.group(1).strip()
        val = variables.get(key)
        if val is None:
            return ""
        return str(val)

    return re.sub(r"\{\{\s*([^}\s]+)\s*\}\}", replacer, text)


def _variables_to_strings(variables: dict[str, Any]) -> dict[str, str]:
    """Convert all variable values to strings for template substitution (Langfuse expects string values)."""
    return {k: "" if v is None else str(v) for k, v in variables.items()}


def _prompts_dump_path() -> Path:
    """Path for prompts dump file (project root or cwd)."""
    p = Path(_PROMPTS_DUMP_FILE)
    if not p.is_absolute():
        p = Path(__file__).resolve().parent.parent.parent / p
    return p


def _dump_prompt(
    kind: str,
    node_id: str,
    prompt_text: str,
    extra: str | None = None,
) -> None:
    """No-op: prompts dump disabled to avoid unnecessary file I/O."""
    pass


def _init_prompts_dump() -> None:
    """No-op: prompts dump disabled to avoid unnecessary file I/O."""
    pass


# ---------- Connector variables (not in module_prompt_variables.json) ----------


def _build_connector_variables(
    node: ConnectorNode,
    flow: FlowConfig,
    candidate_intro_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build all variables the Connector_Prompt template may use; fill from flow and node."""
    intro = (node.delivery.get("content") or "").strip()
    delivery_mode = (node.delivery.get("delivery_mode") or "verbatim").strip()
    persona = agent_persona_nl(flow.agent_capabilities)
    languages = languages_str(flow.agent_capabilities)
    company_context = company_context_nl(flow.company_context)

    info = candidate_intro_info if isinstance(candidate_intro_info, dict) else {}
    candidate_name = info.get("candidate_name") or ""
    candidate_education = info.get("education") or ""
    candidate_specialization = info.get("specialization") or ""
    candidate_work_experience = info.get("work_experience") or ""

    return {
        "connector_delivery_content": intro,
        # Same as node.delivery["content"]; Langfuse ``Connector_Prompt`` may use {{intro_text}}.
        "intro_text": intro,
        "module_name": node.module_name,
        "module_type": node.module_type,
        "persona": persona,
        "languages": languages,
        "company_context": company_context,
        "delivery_mode": delivery_mode,
        "candidate_name": candidate_name,
        "candidate_education": candidate_education,
        "candidate_specialization": candidate_specialization,
        "candidate_work_experience": candidate_work_experience,
        # Aliases so {{education}}, {{specialization}}, {{work_experience}}, {{mode}} also work
        "education": candidate_education,
        "specialization": candidate_specialization,
        "work_experience": candidate_work_experience,
        "mode": delivery_mode,
        # Marker injected by AutoHandoffConnectorAgent after intro. Never shown to candidate.
        "connector_auto_handoff_user_text": CONNECTOR_INTRO_AUTO_HANDOFF_USER_TEXT,
    }


def _role_play_opening_seed() -> int:
    """LiteLLM ``seed`` for role-play opener generation (``ROLE_PLAY_OPENING_SEED`` env)."""
    raw = (os.getenv("ROLE_PLAY_OPENING_SEED") or "").strip()
    if not raw:
        return ROLE_PLAY_OPENING_SEED_DEFAULT
    try:
        return int(raw)
    except ValueError:
        logger.warning(
            "Invalid ROLE_PLAY_OPENING_SEED=%r; using default %s",
            raw,
            ROLE_PLAY_OPENING_SEED_DEFAULT,
        )
        return ROLE_PLAY_OPENING_SEED_DEFAULT


class _RolePlayOpeningResult(NamedTuple):
    text: str
    llm_usage: dict[str, Any] | None
    system_prompt: str


def _generate_role_play_opening_line(
    persona: str,
    model: str,
    api_key: str,
    api_base: str | None,
) -> _RolePlayOpeningResult:
    """
    Build-time LiteLLM call: opener from Langfuse persona segment (temperature 0, fixed seed).
    On empty persona or failure, return ROLE_PLAY_OPENING_LINE_DEFAULT with no usage.
    ``llm_usage`` is logged at runtime on the role-play question agent's first ``call_turn``.
    """
    if not (persona or "").strip():
        return _RolePlayOpeningResult(ROLE_PLAY_OPENING_LINE_DEFAULT, None, "")
    body = persona.strip()
    system_content = (
        f"{ROLE_PLAY_OPENING_SYSTEM.strip()}\n\nWrite the opener.\n\nPersona:\n{body}"
    ).strip()
    messages = [{"role": "system", "content": system_content}]
    try:
        t_fn = time.perf_counter()
        response = litellm.completion(
            model=model,
            messages=messages,
            api_key=api_key,
            api_base=api_base,
            temperature=ROLE_PLAY_OPENING_TEMPERATURE,
            seed=_role_play_opening_seed(),
        )
        full_duration_ms = (time.perf_counter() - t_fn) * 1000.0
        text = (response.choices[0].message.content or "").strip()
        usage = getattr(response, "usage", None)
        prompt_tokens = getattr(usage, "prompt_tokens", None) if usage else None
        completion_tokens = getattr(usage, "completion_tokens", None) if usage else None
        if prompt_tokens is None and usage and isinstance(usage, dict):
            prompt_tokens = usage.get("prompt_tokens")
            completion_tokens = usage.get("completion_tokens")
        cost = None
        try:
            cost = litellm.completion_cost(completion_response=response)
        except Exception:
            pass
        llm_usage: dict[str, Any] = {
            "duration_ms": full_duration_ms,
            "model": model,
        }
        if prompt_tokens is not None:
            llm_usage["input_tokens"] = prompt_tokens
        if completion_tokens is not None:
            llm_usage["output_tokens"] = completion_tokens
        if cost is not None:
            llm_usage["cost"] = float(cost)
    except Exception:
        logger.warning(
            "role_play opening line generation failed for node; using default %r",
            ROLE_PLAY_OPENING_LINE_DEFAULT,
            exc_info=True,
        )
        return _RolePlayOpeningResult(ROLE_PLAY_OPENING_LINE_DEFAULT, None, system_content)
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
        text = text[1:-1].strip()
    final = text if text else ROLE_PLAY_OPENING_LINE_DEFAULT
    return _RolePlayOpeningResult(final, llm_usage, system_content)


def _generate_first_connector_intro(
    flow: FlowConfig,
    node: ConnectorNode,
    model: str,
    api_key: str,
    api_base: str | None,
) -> tuple[str, dict[str, Any] | None, str]:
    """
    When the first connector has no delivery content, use Connector_Prompt_Generative
    (Langfuse, label production) with agent_name and company_context to generate an
    introduction via a single LiteLLM completion.
    Returns (intro_text, llm_usage_dict, prompt_text) for Langfuse connector-intro call_turn spans.
    """
    agent_name = (flow.agent_capabilities or {}).get("agent_name") or ""
    company_context_dict = flow.company_context or {}
    company_context_str = json.dumps(company_context_dict, ensure_ascii=False, indent=2)

    prompt_obj = get_prompt_from_langfuse(CONNECTOR_PROMPT_GENERATIVE, label=LABEL_CONNECTOR_GENERATIVE)
    string_vars = _variables_to_strings({
        "agent_name": agent_name,
        "company_context": company_context_str,
    })
    compiled = prompt_obj.compile(**string_vars)
    system_text = _compiled_to_system_text(compiled)
    system_text = _replace_template_variables(system_text, string_vars)

    messages = [
        {
            "role": "system",
            "content": (
                f"{system_text}\n\nGenerate the introduction text for this interview."
            ).strip(),
        }
    ]
    try:
        t_fn = time.perf_counter()
        response = litellm.completion(
            model=model,
            messages=messages,
            api_key=api_key,
            api_base=api_base,
            temperature=0.3,
            max_tokens=400,
        )
        full_duration_ms = (time.perf_counter() - t_fn) * 1000.0
        content = (response.choices[0].message.content or "").strip()
        usage = getattr(response, "usage", None)
        prompt_tokens = getattr(usage, "prompt_tokens", None) if usage else None
        completion_tokens = getattr(usage, "completion_tokens", None) if usage else None
        if prompt_tokens is None and usage and isinstance(usage, dict):
            prompt_tokens = usage.get("prompt_tokens")
            completion_tokens = usage.get("completion_tokens")
        cost = None
        try:
            cost = litellm.completion_cost(completion_response=response)
        except Exception:
            pass
        llm_usage: dict[str, Any] = {
            "duration_ms": full_duration_ms,
            "model": model,
        }
        if prompt_tokens is not None:
            llm_usage["input_tokens"] = prompt_tokens
        if completion_tokens is not None:
            llm_usage["output_tokens"] = completion_tokens
        if cost is not None:
            llm_usage["cost"] = float(cost)
        return (content if content else "", llm_usage, system_text)
    except Exception:
        return ("", None, "")


def _resolve_connector_intro_text(
    flow: FlowConfig,
    node: ConnectorNode,
    nid: str,
    first_connector_nid: str | None,
    model: str,
    api_key: str,
    api_base: str | None,
) -> tuple[str, dict[str, Any] | None, str]:
    """
    Return (intro_text, generative_llm_usage, generative_prompt) for a connector.
    From config if present; otherwise for the first connector only generate via
    Connector_Prompt_Generative + LiteLLM. When from config, generative_* are None.
    """
    content = (node.delivery.get("content") or "").strip()
    if content:
        return (content, None, "")
    if first_connector_nid is not None and nid == first_connector_nid:
        intro_text, llm_usage, prompt_text = _generate_first_connector_intro(
            flow, node, model, api_key, api_base
        )
        return (intro_text, llm_usage, prompt_text)
    return ("", None, "")


def compile_connector_prompt(
    node: ConnectorNode,
    flow: FlowConfig,
    candidate_intro_info: dict[str, Any] | None = None,
    label: str | None = None,
) -> str:
    """Fetch Connector_Prompt from Langfuse, replace all {{variables}} with config values. Returns intro text."""
    if label is None:
        label = LABEL_CONNECTOR
    prompt_obj = get_prompt_from_langfuse(CONNECTOR_PROMPT, label=label)
    variables = _build_connector_variables(node, flow, candidate_intro_info)
    string_vars = _variables_to_strings(variables)
    compiled = prompt_obj.compile(**string_vars)
    text = _compiled_to_system_text(compiled)
    return _replace_template_variables(text, string_vars)


def _merged_connector_delivery_text(
    flow: FlowConfig,
    connector_chain_ids: tuple[str, ...],
    first_connector_nid: str | None,
    model: str,
    api_key: str,
    api_base: str | None,
) -> str:
    parts: list[str] = []
    for cid in connector_chain_ids:
        n = flow.nodes.get(cid)
        if not isinstance(n, ConnectorNode):
            continue
        intro_text, _, _ = _resolve_connector_intro_text(
            flow, n, cid, first_connector_nid, model, api_key, api_base
        )
        if (intro_text or "").strip():
            parts.append(intro_text.strip())
    return merge_connector_delivery_contents(parts)


def _merged_connector_config_delivery_text(
    flow: FlowConfig,
    connector_chain_ids: tuple[str, ...],
) -> str:
    """
    Join only static ``ConnectorNode.delivery['content']`` from the chain (no generative filler).
    """
    parts: list[str] = []
    for cid in connector_chain_ids:
        n = flow.nodes.get(cid)
        if isinstance(n, ConnectorNode):
            raw = (n.delivery.get("content") or "").strip()
            if raw:
                parts.append(raw)
    return merge_connector_delivery_contents(parts)


def _question_body_without_merged_connector(
    node: ModuleNode,
    q_spec: dict[str, Any],
    full_vars: dict[str, Any],
    model: str,
    api_key: str,
    api_base: str | None,
) -> tuple[str, dict[str, Any] | None, str | None]:
    """
    The question proper for prompts / TTS body (no merged connector block).

    For ``role_play`` this is the short opening line (same source as spoken intro without
    connector). The optional second and third values are build-time LiteLLM usage and system
    prompt for Langfuse ``role_play_opening_generation`` on the first ``call_turn``.
    """
    if node.module_type == "role_play":
        env_intro = (os.getenv("ROLE_PLAY_OPENING_LINE") or "").strip()
        if env_intro:
            return env_intro, None, None
        pv = full_vars.get("persona")
        persona_str = pv.strip() if isinstance(pv, str) else str(pv or "").strip()
        opening = _generate_role_play_opening_line(persona_str, model, api_key, api_base)
        return opening.text, opening.llm_usage, opening.system_prompt or None
    content = q_spec.get("content") or q_spec
    if isinstance(content, dict):
        return (content.get("question_text") or "").strip(), None, None
    return str(content or "").strip(), None, None


def _compile_connector_instructions_block(
    prompt_obj: Any | None,
    *,
    flow: FlowConfig,
    connector_chain_ids: tuple[str, ...],
    global_memory: dict[str, Any] | None,
    module_node: ModuleNode,
    merged_raw_connector_delivery: str,
    merged_connector_spoken_script: str,
    question_text_without_connector: str,
) -> str:
    """
    Compile Langfuse ``connector_instructions`` into the ``connector_instructions`` system fragment
    for the merged first-question path. Uses the same variable surface as standalone connector
    agents (from the first connector in the chain) plus merge-specific keys.
    version in Langfuse can satisfy both compile paths.
    """
    if prompt_obj is None:
        return ""
    base: dict[str, Any] = {}
    if connector_chain_ids:
        nid0 = connector_chain_ids[0]
        n0 = flow.nodes.get(nid0)
        if isinstance(n0, ConnectorNode):
            cand = None
            if global_memory and isinstance(global_memory, dict):
                raw = global_memory.get(KEY_CANDIDATE_INTRO_INFO)
                cand = raw if isinstance(raw, dict) else None
            base = _build_connector_variables(n0, flow, candidate_intro_info=cand)
    spoken = (merged_connector_spoken_script or "").strip()
    overlay: dict[str, Any] = {
        "connector_delivery_content": (merged_raw_connector_delivery or "").strip(),
        "merged_connector_spoken_script": spoken,
        "question_text_without_connector": (question_text_without_connector or "").strip(),
        "module_name": module_node.module_name or "",
        "module_type": module_node.module_type or "",
        "intro_text": spoken or (base.get("intro_text") or ""),
    }
    merged_vars = {**base, **overlay}
    string_vars = _variables_to_strings(merged_vars)
    try:
        compiled = prompt_obj.compile(**string_vars)
        text = _compiled_to_system_text(compiled)
        return _replace_template_variables(text, string_vars).strip()
    except Exception as e:
        logger.warning(
            "Failed to compile connector_instructions from Langfuse (%s): %s",
            CONNECTOR_PROMPT,
            e,
            exc_info=True,
        )
        return ""


def compile_module_prompt(
    flow: FlowConfig,
    node: ModuleNode,
    question_id: str,
    question_spec: dict[str, Any],
    *,
    full_vars: dict[str, Any] | None = None,
) -> str:
    """Fetch the module-type prompt from Langfuse; variables come from ``module_prompt_variables.json``."""
    module_type = node.module_type
    label = MODULE_TYPE_TO_LABEL.get(module_type, LABEL_MODULE_DEFAULT)
    prompt_name = MODULE_TYPE_TO_PROMPT.get(
        module_type, MODULE_PROMPT_DEFAULT_NAME
    )
    prompt_obj = get_prompt_from_langfuse(prompt_name, label=label)
    if full_vars is None:
        full_vars = collect_module_variable_values(
            flow,
            node,
            question_id,
            question_spec,
            tool_usage_text=get_tool_usage_prompt_text(),
        )
    variables = variables_for_module_prompt(module_type, full_vars)
    string_vars = _variables_to_strings(variables)
    compiled = prompt_obj.compile(**string_vars)
    text = _compiled_to_system_text(compiled)
    return _replace_template_variables(text, string_vars)


def _first_role_play_question_body(
    flow: FlowConfig,
    role_play_node: ModuleNode,
    model: str,
    api_key: str,
    api_base: str | None,
) -> str:
    """Opening line for the first role-play question (used by standalone pre-role-play connectors)."""
    questions_config = (role_play_node.config or {}).get("questions") or {}
    qids = list(questions_config.keys())
    if not qids:
        return ""
    qid = qids[0]
    q_spec = questions_config.get(qid) or {}
    tool_usage_t = get_tool_usage_prompt_text()
    full_vars = collect_module_variable_values(
        flow, role_play_node, qid, q_spec, tool_usage_text=tool_usage_t
    )
    body, _, _ = _question_body_without_merged_connector(
        role_play_node, q_spec, full_vars, model, api_key, api_base
    )
    return body


def _build_connector_agent_langfuse(
    node: ConnectorNode,
    next_agent: Any,
    model: str,
    api_key: str,
    api_base: str | None,
    flow: FlowConfig,
    global_memory: dict[str, Any],
    label: str | None = None,
    next_node: Any = None,
    next_target_node_id: str | None = None,
    intro_text_override: str | None = None,
    generative_intro_llm_usage: dict[str, Any] | None = None,
    generative_intro_prompt: str | None = None,
    emit_langfuse_agent_intro: bool = False,
    langfuse_agent_intro_include_following_question: bool = False,
    question_delivery_prompt_obj: Any = None,
    connector_retry_prompt_obj: Any | None = None,
    retry_prompt_obj: Any | None = None,
    role_play_first_question_body: str | None = None,
    connector_tools_model: str | None = None,
    connector_retry_count_max: int | None = None,
) -> AutoHandoffConnectorAgent:
    """
    Connector agent: speaks delivery once, optional auto-handoff to ``next_agent``,
    ``end_call`` when there is no next agent.

    When ``connector_retry_prompt_obj`` is set (pre-role-play path), exposes ``ask_retry`` with
    ``retry_context='during_connector'`` for connector-phase retries and handoff after max retries
    or auto-handoff delay.
    """
    if label is None:
        label = LABEL_CONNECTOR
    candidate_intro_info = global_memory.get(KEY_CANDIDATE_INTRO_INFO) if global_memory else None
    # Intro text = override when set, else the script to speak (connector delivery content)
    intro_text = (intro_text_override if intro_text_override is not None else (node.delivery.get("content") or "").strip())
    try:
        connector_system_prompt = compile_connector_prompt(
            node, flow, candidate_intro_info=candidate_intro_info, label=label
        )
    except Exception as e:
        raise RuntimeError(
            f"Failed to load or compile Langfuse prompt {CONNECTOR_PROMPT!r}: {e}"
        ) from e
    _dump_prompt(
        "CONNECTOR",
        node.node_id,
        connector_system_prompt,
        extra=f"module_name: {node.module_name} | module_type: {node.module_type}\nintro_text (spoken once):\n{intro_text[:500]}{'...' if len(intro_text) > 500 else ''}",
    )
    target_nid = (next_target_node_id or "").strip()
    if not target_nid and next_node is not None:
        target_nid = str(getattr(next_node, "node_id", "") or "").strip()
    section_handoff_tool_name = next_section_tool_name(target_nid) if next_agent is not None else ""

    if connector_retry_count_max is not None:
        connector_retry_max = max(0, int(connector_retry_count_max))
    else:
        connector_retry_max = 0
        raw_retry = (os.getenv("CONNECTOR_RETRY_COUNT_MAX") or "").strip()
        if raw_retry and connector_retry_prompt_obj is not None:
            try:
                connector_retry_max = max(1, int(raw_retry))
            except ValueError:
                connector_retry_max = 3
        elif connector_retry_prompt_obj is not None:
            connector_retry_max = 3

    connector_module_memory = make_module_memory(
        followup_count_max=0,
        retry_count_max=0,
        module_description=intro_text or "",
        connector_retry_count_max=connector_retry_max,
        merged_connector_delivery=(intro_text or "") if connector_retry_max > 0 else "",
    )
    connector_module_memory[KEY_LAST_AGENT_TEXT] = intro_text or ""
    rp_body = (role_play_first_question_body or "").strip()
    if rp_body:
        connector_module_memory[KEY_FIRST_QUESTION_BODY_WITHOUT_CONNECTOR] = rp_body

    ask_retry_tool = None
    _retry_po = retry_prompt_obj or connector_retry_prompt_obj
    if connector_retry_prompt_obj is not None and connector_retry_max > 0 and _retry_po is not None:
        ask_retry_tool, _ = make_ask_retry_tool(
            connector_module_memory,
            global_memory,
            guard_model=model,
            api_key=api_key,
            api_base=api_base,
            retry_prompt_obj=_retry_po,
            connector_interrupt_retry_prompt_obj=connector_retry_prompt_obj,
            merged_connector_script=intro_text or "",
            connector_interrupt_tools_model=(connector_tools_model or "").strip() or model,
            during_connector_speak_following_question=False,
            section_handoff_tool_name=section_handoff_tool_name,
        )

    next_mod_key = ""
    if isinstance(next_node, ModuleNode):
        next_mod_key = effective_module_id(next_node)
    connector_intro_paraphrase = IntroParaphraseToolConfig(
        enabled=bool(next_mod_key) and module_intro_paraphrase_enabled(next_mod_key),
        module_type_for_prompt=next_mod_key,
        question_delivery_prompt_obj=question_delivery_prompt_obj,
        api_key=api_key,
        api_base=api_base,
    )
    _content_policy_retry_po = retry_prompt_obj
    register_agent_trace_metadata(
        global_memory,
        node.node_id,
        node_type="connector",
        node_id=node.node_id,
    )
    return AutoHandoffConnectorAgent(
        intro_text=intro_text,
        next_agent=next_agent,
        model=model,
        api_key=api_key,
        api_base=api_base,
        llm_system_prompt=connector_system_prompt,
        agent_name=node.node_id,
        enable_instructions_gate=False,
        generative_intro_llm_usage=generative_intro_llm_usage,
        generative_intro_prompt=generative_intro_prompt,
        global_memory=global_memory,
        module_type=node.module_type,
        emit_langfuse_agent_intro=emit_langfuse_agent_intro,
        langfuse_agent_intro_include_following_question=langfuse_agent_intro_include_following_question,
        section_handoff_tool_name=section_handoff_tool_name or None,
        intro_paraphrase_tool_config=connector_intro_paraphrase,
        module_memory=connector_module_memory,
        ask_retry_tool=ask_retry_tool,
        frontend_handoff_next_node_id=target_nid,
        retry_prompt_obj=_content_policy_retry_po,
        information_available_to_agent="",
    )


def _flag_wait_gate_mode(node: ModuleNode) -> str:
    """Role-play segments keep pre-speak gate; behavioural and others use post-delivery gate."""
    if node.module_type == "role_play":
        return GATE_MODE_PRE
    return GATE_MODE_POST


def _build_module_chain_langfuse(
    flow: FlowConfig,
    node: ModuleNode,
    question_ids: list[str],
    next_node_agent: Any,
    model: str,
    api_key: str,
    api_base: str | None,
    global_memory: dict[str, Any],
    runtime_llm_prompts: RuntimeLlmPrompts,
    next_nid: str | None = None,
    initial_module_memory: dict[str, Any] | None = None,
    first_connector_nid: str | None = None,
    connector_litellm_model: str | None = None,
    connector_retry_count_max: int | None = None,
    merge_role_play_connector_for_chat_api: bool = False,
) -> Any:
    """Build module question chain using Langfuse prompts. Merged connector delivery is spoken on the first question."""
    questions_config = (node.config or {}).get("questions") or {}
    is_role_play_module = node.module_type == "role_play"
    first_question_spec = (
        questions_config.get(question_ids[0]) if question_ids else None
    ) or {}
    first_question_control = first_question_spec.get("control") or {}
    merge_role_play_connector = bool(
        is_role_play_module
        and merge_role_play_connector_for_chat_api
        and not bool(first_question_control.get("flag_wait"))
    )
    if is_role_play_module and not merge_role_play_connector:
        connector_chain_ids: tuple[str, ...] = ()
        per_module_merged = ""
    else:
        connector_chain_ids = collect_consecutive_connector_chain_ids_above(flow, node.node_id)
        per_module_merged = _merged_connector_delivery_text(
            flow, connector_chain_ids, first_connector_nid, model, api_key, api_base
        )
    if connector_retry_count_max is not None:
        connector_retry_max = max(0, int(connector_retry_count_max))
    else:
        connector_retry_max = 3
        raw_retry = (os.getenv("CONNECTOR_RETRY_COUNT_MAX") or "").strip()
        if raw_retry:
            try:
                connector_retry_max = max(1, int(raw_retry))
            except ValueError:
                pass
    _conn_model = (connector_litellm_model or "").strip() or model

    def make_llm_agent(system_prompt: str, introduction: str, tools: list) -> LlmAgent:
        llm_extra = _llm_extra(api_base, enable_parallel_tool_calls=bool(tools))
        if model.startswith('gpt-5'):
            llm_config = LlmConfig(
                system_prompt=system_prompt,
                introduction=introduction,
                temperature=float(os.getenv("TEMPERATURE", "1")),
                extra=llm_extra,
                reasoning_effort="none",
            )
        else:
            llm_config = LlmConfig(
                system_prompt=system_prompt,
                introduction=introduction,
                temperature=float(os.getenv("TEMPERATURE", "1")),
                extra=llm_extra,
            )
        return LlmAgent(model=model, api_key=api_key, config=llm_config, tools=tools)

    n = len(question_ids)
    current: Any = next_node_agent
    for i in range(n - 1, -1, -1):
        qid = question_ids[i]
        if qid not in questions_config:
            continue
        q_spec = questions_config[qid]
        q_ctl = q_spec.get("control") or {}
        has_flag_wait = bool(q_ctl.get("flag_wait"))
        followup_max, retry_max = get_followup_retry_limits(q_spec)
        is_role_play = node.module_type == "role_play"
        role_play_consecutive_max = (
            get_role_play_retry_consecutive_max(q_spec, retry_max) if is_role_play else None
        )
        is_first_q = bool(question_ids) and qid == question_ids[0]
        use_merged_connector_retry = bool(is_first_q and per_module_merged)
        use_flag_wait_delivery_retry = bool(
            has_flag_wait and not use_merged_connector_retry
        )
        connector_retry_cfg = (
            connector_retry_max
            if use_merged_connector_retry or use_flag_wait_delivery_retry
            else 0
        )
        fresh_memory = make_module_memory(
            followup_count_max=followup_max,
            retry_count_max=retry_max,
            role_play_retry_consecutive_max=role_play_consecutive_max,
            question_params=q_spec if isinstance(q_spec, dict) else {},
            module_description=per_module_merged,
            connector_retry_count_max=connector_retry_cfg,
            merged_connector_delivery=(per_module_merged if is_first_q else ""),
        )
        if i == n - 1 and initial_module_memory is not None:
            module_memory = dict(fresh_memory)
            module_memory.update({k: v for k, v in initial_module_memory.items() if k in fresh_memory})
        else:
            module_memory = fresh_memory
        is_q_and_a = node.module_type == "q_and_a"
        handoff_target = current
        next_var = "section" if i == n - 1 else "question"
        if i == n - 1:
            _nr = (next_nid or "").strip()
            _next_node_id = skip_connectors_forward(flow, _nr) if _nr else ""
        else:
            _next_node_id = node.node_id
        _next_question_id = question_ids[i + 1] if i + 1 < n else ""
        if i == n - 1:
            handoff_name = next_section_tool_name(_next_node_id)
        else:
            handoff_name = next_question_tool_name(_next_question_id)

        if is_q_and_a:
            handoff_description = (
                "Call when the candidate has no more questions, or when the question limit has been reached, "
                "and move to the next section without asking for a confirmation."
            )
        elif is_role_play:
            handoff_description = (
                f"Call when the user has answered the question adequately, or when follow-ups/retries are not "
                f"allowed or their maximum limits have been reached, and move to the next {next_var} without "
                f"asking for confirmation from the user."
            )
        else:
            handoff_description = (
                f"Call only when the user has answered the question adequately, or when ask_retry or ask_followup "
                f"explicitly return a retry or follow-up limit message, and move to the next {next_var} without "
                f"asking for confirmation from the user. Never call this tool directly in response to a guardrails "
                f"classification such as silence_timeout, off_topic, or injection — these must always route to ask_retry first."
            )
        if i + 1 < n and current is not None:
            next_qid = question_ids[i + 1]
            next_spec = questions_config.get(next_qid) or {}
            next_ctl = next_spec.get("control") or {}
            if next_ctl.get("flag_wait"):
                flag_wait_agent_name = f"{node.node_id}_flag_wait_{next_qid}"
                register_agent_trace_metadata(
                    global_memory,
                    flag_wait_agent_name,
                    node_type=node.module_type,
                    node_id=node.node_id,
                    question_id=next_qid,
                )
                handoff_target = maybe_wrap_handoff_with_pre_speak(
                    current,
                    flag_wait=True,
                    agent_name=flag_wait_agent_name,
                    gate_mode=_flag_wait_gate_mode(node),
                )
        form_assist_cfg = _form_assist_config(node)
        is_form_assist = bool(form_assist_cfg.get("enabled"))
        tool_usage_t = get_tool_usage_prompt_text()
        full_vars = collect_module_variable_values(
            flow, node, qid, q_spec, tool_usage_text=tool_usage_t
        )
        question_body_wo, role_play_opening_usage, role_play_opening_prompt = (
            _question_body_without_merged_connector(
                node, q_spec, full_vars, model, api_key, api_base
            )
        )
        if is_role_play:
            delivery_intro_for_retry = question_body_wo
            if is_first_q and per_module_merged and not is_form_assist:
                delivery_intro_for_retry = (
                    f"{per_module_merged}\n\n{question_body_wo}".strip()
                )
        elif is_first_q and per_module_merged:
            delivery_intro_for_retry = (
                f"{per_module_merged}\n\n{question_body_wo}".strip()
            )
        else:
            delivery_intro_for_retry = (question_body_wo or "").strip()
        if use_flag_wait_delivery_retry:
            module_memory[KEY_MERGED_CONNECTOR_DELIVERY] = delivery_intro_for_retry
            module_memory[KEY_CONNECTOR_RETRY_COUNT_MAX] = connector_retry_max
        raw_connector_cfg = (
            _merged_connector_config_delivery_text(flow, connector_chain_ids)
            if is_first_q
            else ""
        )
        ci_text = ""
        _ci_po = runtime_llm_prompts.connector_instructions
        if is_first_q and (per_module_merged or "").strip() and _ci_po is not None:
            ci_text = _compile_connector_instructions_block(
                _ci_po,
                flow=flow,
                connector_chain_ids=connector_chain_ids,
                global_memory=global_memory,
                module_node=node,
                merged_raw_connector_delivery=raw_connector_cfg,
                merged_connector_spoken_script=(per_module_merged or "").strip(),
                question_text_without_connector=(question_body_wo or "").strip(),
            )
        full_vars = {
            **full_vars,
            "connector_delivery_content": raw_connector_cfg,
            "question_text_without_connector": question_body_wo,
            "connector_instructions": ci_text,
        }
        if is_first_q and (per_module_merged or "").strip():
            module_memory[KEY_FIRST_QUESTION_BODY_WITHOUT_CONNECTOR] = (question_body_wo or "").strip()
        information_for_tools = information_available_to_agent_block(node.module_type, full_vars)
        if is_form_assist:
            tools_list = []
            tool_names = []
            compute_retry_result_and_acknowledgment = None
        else:
            role_play_goal_tool_description: str | None = None
            role_play_scenario_id_for_tools: str | None = None
            if is_role_play:
                from prompts.module_prompt_variable_values import resolve_role_play_scenario_id

                role_play_scenario_id_for_tools = resolve_role_play_scenario_id(qid, q_spec)
                role_play_goal_tool_description = compile_role_play_goal_report_tool_description(
                    runtime_llm_prompts.tool_role_play_goal_report,
                    str(full_vars.get("goals") or ""),
                )
            tools_list, tool_names, compute_retry_result_and_acknowledgment = assemble_module_tools(
                module_memory=module_memory,
                global_memory=global_memory,
                node=node,
                q_spec=q_spec,
                question_id=qid,
                model=model,
                api_key=api_key,
                api_base=api_base,
                guard_model=_guard_model(),
                runtime_llm_prompts=runtime_llm_prompts,
                flow=flow,
                information_available_to_agent=information_for_tools,
                role_play_goal_tool_description=role_play_goal_tool_description,
                role_play_scenario_id=role_play_scenario_id_for_tools,
                ask_retry_merged_connector_script=(
                    per_module_merged
                    if use_merged_connector_retry
                    else (
                        delivery_intro_for_retry
                        if use_flag_wait_delivery_retry
                        else ""
                    )
                ),
                ask_retry_connector_retry_prompt_obj=(
                    runtime_llm_prompts.tool_connector_retry
                    if use_merged_connector_retry or use_flag_wait_delivery_retry
                    else None
                ),
                ask_retry_connector_tools_model=(
                    _conn_model
                    if use_merged_connector_retry or use_flag_wait_delivery_retry
                    else None
                ),
            )
        current_module_key = effective_module_id(node)
        next_module_key_for_paraphrase = ""
        if i == n - 1 and _next_node_id:
            nn = flow.nodes.get(_next_node_id)
            if isinstance(nn, ModuleNode):
                next_module_key_for_paraphrase = effective_module_id(nn)
        paraphrase_module_key = (
            next_module_key_for_paraphrase if i == n - 1 else current_module_key
        )
        handoff_intro_paraphrase = IntroParaphraseToolConfig(
            enabled=bool(paraphrase_module_key)
            and module_intro_paraphrase_enabled(paraphrase_module_key),
            module_type_for_prompt=paraphrase_module_key,
            question_delivery_prompt_obj=runtime_llm_prompts.question_delivery,
            api_key=api_key,
            api_base=api_base,
        )
        handoff_source_tts_voice_id: str | None = (
            _resolve_role_play_tts_voice_id(q_spec) if is_role_play else None
        )
        if handoff_target is not None:
            if isinstance(handoff_target, BranchDispatchAgent):
                logger.info(
                    "%s _build_module_chain_langfuse attaching acknowledgement_agent_handoff -> BranchDispatchAgent "
                    "id=%s handoff_tool=%s module_node=%s question_id=%s",
                    _FLOW_BRANCH,
                    id(handoff_target),
                    handoff_name,
                    node.node_id,
                    qid,
                )
            tools_list.append(
                acknowledgement_agent_handoff(
                    handoff_target,
                    name=handoff_name,
                    description=handoff_description,
                    handoff_message="",
                    intro_paraphrase=handoff_intro_paraphrase,
                    handoff_next_node_id=_next_node_id or "",
                    handoff_next_question_id=_next_question_id or "",
                    handoff_source_tts_voice_id=handoff_source_tts_voice_id,
                    update_call=(
                        default_interviewer_update_call_config()
                        if handoff_source_tts_voice_id
                        else None
                    ),
                )
            )
            tool_names.append(handoff_name)
        try:
            full_system = compile_module_prompt(flow, node, qid, q_spec, full_vars=full_vars)
        except Exception as e:
            prompt_name = MODULE_TYPE_TO_PROMPT.get(
                node.module_type, MODULE_PROMPT_DEFAULT_NAME
            )
            raise RuntimeError(
                f"Failed to load or compile Langfuse prompt {prompt_name!r} for question {qid}: {e}"
            ) from e
        connector_instructions_label = (
            LABEL_CONNECTOR_INSTRUCTIONS if (ci_text or "").strip() else None
        )
        content = q_spec.get("content") or q_spec
        if is_role_play:
            base_intro = question_body_wo
            if is_first_q and per_module_merged and not is_form_assist:
                introduction = f"{per_module_merged}\n\n{base_intro}".strip()
            else:
                introduction = base_intro
            intro_preview = introduction[:300]
        elif is_form_assist:
            introduction = ""
            intro_preview = "(form_assist, no spoken introduction)"
        else:
            base_intro = question_body_wo
            if is_first_q and per_module_merged:
                introduction = f"{per_module_merged}\n\n{base_intro}".strip()
            else:
                introduction = base_intro
            intro_preview = introduction[:300]
        module_memory[KEY_LAST_AGENT_TEXT] = (introduction or "").strip()
        _dump_prompt(
            "MODULE",
            node.node_id,
            full_system,
            extra=f"module_name: {node.module_name} | module_type: {node.module_type} | question_id: {qid}\nintroduction (question text):\n{intro_preview}",
        )
        inner_agent = make_llm_agent(full_system, introduction, tools_list)
        inject_usage_capture(inner_agent)
        node_question_id = f"{node.node_id}_{qid}"
        register_agent_trace_metadata(
            global_memory,
            node_question_id,
            node_type=node.module_type,
            node_id=node.node_id,
            question_id=qid,
        )
        # _next_node_id / _next_question_id: set above with handoff_name (handoff metadata for frontend)

        role_play_scenario_guard: str | None = None
        module_type_guard: str | None = None
        langfuse_role_play_prompt_labels: dict[str, str] | None = None
        if is_role_play:
            from prompts.module_prompt_variable_values import resolve_role_play_scenario_id

            module_type_guard = node.module_type
            role_play_scenario_guard = information_available_to_agent_block("role_play", full_vars) or None
            langfuse_role_play_prompt_labels = role_play_langfuse_prompt_label_metadata(
                resolve_role_play_scenario_id(qid, q_spec)
            )

        form_frontend_payload = _build_form_frontend_payload(node, qid, q_spec) if is_form_assist else {}
        wrapper_sequence = (
            ["RelevanceGatedAgent", "GuardedLlmAgent"]
            if is_form_assist
            else None
        )
        custom_handoff_type = str(form_assist_cfg.get("custom_handoff_type") or "").strip() if is_form_assist else None
        role_play_tts_voice_id: str | None = (
            _resolve_role_play_tts_voice_id(q_spec) if is_role_play else None
        )
        first_q_in_module = bool(question_ids) and qid == question_ids[0]
        defer_rp_opening_trace = bool(
            is_role_play
            and is_first_q
            and has_flag_wait
            and _flag_wait_gate_mode(node) == GATE_MODE_PRE
        )
        current = wrap_module_question_agent(
            inner_agent,
            node_id=node.node_id,
            question_id=qid,
            module_id=effective_module_id(node),
            wrapper_sequence=wrapper_sequence,
            current_question_intro=introduction,
            intro_paraphrase_first_question=first_q_in_module,
            guard_model=_guard_model(),
            relevance_model=_relevance_model(),
            api_key=api_key,
            api_base=api_base,
            guard_prompt_obj=runtime_llm_prompts.guard_classify,
            relevance_prompt_obj=runtime_llm_prompts.relevance_classify,
            guard_role_play_prompt_obj=runtime_llm_prompts.guard_classify_role_play,
            tool_generative_prompt_obj=runtime_llm_prompts.tool_generative_followup,
            tool_selective_prompt_obj=runtime_llm_prompts.tool_selective_followup,
            tool_retry_prompt_obj=runtime_llm_prompts.tool_retry,
            module_memory=module_memory,
            agent_name=node_question_id,
            next_agent=handoff_target,
            tool_names=tool_names,
            global_memory=global_memory,
            system_prompt=full_system,
            retry_compute_fn=compute_retry_result_and_acknowledgment,
            next_node_id=_next_node_id,
            next_question_id=_next_question_id,
            module_type=module_type_guard,
            role_play_scenario=role_play_scenario_guard,
            relevance_batch_size=int(form_assist_cfg.get("batch_size") or 5) if is_form_assist else 5,
            frontend_payload=form_frontend_payload,
            custom_handoff_type=custom_handoff_type,
            tts_voice_id=role_play_tts_voice_id,
            tool_connector_retry_prompt_obj=(
                runtime_llm_prompts.tool_connector_retry
                if use_merged_connector_retry or use_flag_wait_delivery_retry
                else None
            ),
            emit_langfuse_merged_connector_intro=bool(per_module_merged) and is_first_q and not is_form_assist,
            merged_connector_intro_trace_text=(
                (introduction or "").strip() if (bool(per_module_merged) and is_first_q) else ""
            ),
            langfuse_connector_instructions_label=connector_instructions_label,
            langfuse_role_play_prompt_labels=langfuse_role_play_prompt_labels,
            role_play_opening_llm_usage=(
                role_play_opening_usage if is_role_play and is_first_q else None
            ),
            role_play_opening_system_prompt=(
                (role_play_opening_prompt or "").strip()
                if is_role_play and is_first_q
                else None
            ),
            defer_role_play_opening_langfuse_trace=defer_rp_opening_trace,
            information_available_to_agent=information_for_tools,
        )
    if question_ids and current is not None:
        first_qid = question_ids[0]
        first_spec = questions_config.get(first_qid) or {}
        first_ctl = first_spec.get("control") or {}
        if _is_form_assist_node(node):
            pass
        elif first_ctl.get("flag_wait"):
            flag_wait_agent_name = f"{node.node_id}_flag_wait_{first_qid}"
            register_agent_trace_metadata(
                global_memory,
                flag_wait_agent_name,
                node_type=node.module_type,
                node_id=node.node_id,
                question_id=first_qid,
            )
            current = maybe_wrap_handoff_with_pre_speak(
                current,
                flag_wait=True,
                agent_name=flag_wait_agent_name,
                gate_mode=_flag_wait_gate_mode(node),
            )
    return current


def build_flow_agent_from_langfuse(
    config_path: str | Path,
    model: str | None = None,
    api_key: str | None = None,
    api_base: str | None = None,
    session_memory: dict[str, Any] | None = None,
    resume_state: dict[str, Any] | None = None,
    connector_retry_count_max: int | None = None,
    merge_role_play_connector_for_chat_api: bool = False,
) -> Any:
    """
    Build the root agent for the interview flow using Langfuse prompts.

    System prompts (and connector intro) are fetched from Langfuse and compiled with
    config variables. Guard and tool logic are unchanged.

    Role-play module nodes (``module_type == "role_play"``) use ``OPENAI_ROLE_PLAY_MODEL``
    when set; otherwise the main model. Connectors use ``OPENAI_CONNECTOR_MODEL`` when set,
    otherwise the main model. The main model is ``OPENAI_MODEL`` when set, else
    :data:`src.llm_defaults.DEFAULT_LLM_MODEL` (``gpt-5.4-mini``).
    """
    model = resolve_main_llm_model(model)
    role_play_module_model = (
        _litellm_openai_model_from_env_value(os.getenv("OPENAI_ROLE_PLAY_MODEL")) or model
    )
    connector_model = (
        _litellm_openai_model_from_env_value(os.getenv("OPENAI_CONNECTOR_MODEL")) or model
    )
    logger.info(
        "Resolved LLM models: main=%s connector=%s role_play=%s",
        model,
        connector_model,
        role_play_module_model,
    )
    api_key = api_key or os.getenv("OPENAI_API_KEY")
    api_base = api_base or os.getenv("OPENAI_ENDPOINT")
    if not api_key:
        raise ValueError("OPENAI_API_KEY or api_key must be set")

    session_memory = session_memory if session_memory is not None else {}
    company_config = load_company_config(config_path)
    flow = company_config.flow

    runtime_llm_prompts = prefetch_non_llm_agent_prompts()

    _init_prompts_dump()

    global_memory = make_global_memory(
        company_context=flow.company_context,
        agent_capabilities=flow.agent_capabilities,
        candidate_intro_info=session_memory,
    )
    if resume_state:
        prev_gm = resume_state.get("global_memory") or {}
        prev_routing = prev_gm.get(KEY_FLOW_ROUTING)
        if isinstance(prev_routing, dict):
            cur = global_memory.get(KEY_FLOW_ROUTING)
            if not isinstance(cur, dict):
                cur = {}
            merged = dict(cur)
            merged.update(prev_routing)
            global_memory[KEY_FLOW_ROUTING] = merged
        prev_tx = prev_gm.get(KEY_INTERVIEW_TRANSCRIPT)
        if isinstance(prev_tx, str) and prev_tx.strip():
            global_memory[KEY_INTERVIEW_TRANSCRIPT] = prev_tx.strip()
    global_memory[KEY_FLOW_STRUCTURE] = build_flow_structure_text(flow)

    first_connector_nid = first_connector_node_id_in_flow(flow)
    agent_intro_connector_path = connector_ids_on_path_to_first_module(flow)
    agent_intro_connector_nids = frozenset(agent_intro_connector_path)

    memo: dict[str, Any] = {}

    def _chat_api_should_skip_standalone_role_play_connector(connector_nid: str) -> bool:
        if not merge_role_play_connector_for_chat_api:
            return False
        if not connector_precedes_role_play_module(flow, connector_nid):
            return False
        outs = edges_by_from_list(flow).get((connector_nid or "").strip(), [])
        if len(outs) != 1:
            return False
        target_mod = first_module_node_after(flow, outs[0].to_node)
        if not isinstance(target_mod, ModuleNode) or target_mod.module_type != "role_play":
            return False
        questions_config = (target_mod.config or {}).get("questions") or {}
        if not questions_config:
            return False
        first_qid = next(iter(questions_config))
        first_spec = questions_config.get(first_qid) or {}
        first_ctl = first_spec.get("control") or {}
        return not bool(first_ctl.get("flag_wait"))

    def _module_question_ids(
        node: ModuleNode,
        incoming_edge: EdgeConfig | None,
        parent_nid: str | None,
    ) -> list[str]:
        if incoming_edge is not None:
            qids = resolve_decision_point(incoming_edge, None)
            if qids:
                return list(qids)
        if parent_nid is not None:
            qids = _question_ids_for_module(flow, node, parent_nid, None)
            if qids:
                return list(qids)
        return list((node.config or {}).get("questions") or {})

    def ensure(nid: str, parent_nid: str | None, incoming_edge: EdgeConfig | None) -> Any | None:
        if nid in memo:
            return memo[nid]
        node = flow.nodes.get(nid)
        if node is None:
            memo[nid] = None
            return None

        by_from = edges_by_from_list(flow)
        outs = list(by_from.get(nid, []))
        if not outs:
            # Terminal connector (e.g. interview conclusion): still build AutoHandoffConnectorAgent so
            # it speaks delivery content and can end_call. If we return None here, the previous module's
            # last question gets no next_section handoff and no closing agent exists.
            if isinstance(node, ConnectorNode):
                intro_text, generative_llm_usage, generative_prompt = _resolve_connector_intro_text(
                    flow, node, nid, first_connector_nid, connector_model, api_key, api_base
                )
                agent = _build_connector_agent_langfuse(
                    node,
                    None,
                    connector_model,
                    api_key,
                    api_base,
                    flow=flow,
                    global_memory=global_memory,
                    label=LABEL_CONNECTOR,
                    next_node=None,
                    intro_text_override=intro_text if intro_text else None,
                    generative_intro_llm_usage=generative_llm_usage,
                    generative_intro_prompt=generative_prompt or None,
                    emit_langfuse_agent_intro=(nid in agent_intro_connector_nids),
                    langfuse_agent_intro_include_following_question=(
                        bool(agent_intro_connector_path) and nid == agent_intro_connector_path[-1]
                    ),
                    question_delivery_prompt_obj=runtime_llm_prompts.question_delivery,
                    retry_prompt_obj=runtime_llm_prompts.tool_retry,
                )
                memo[nid] = agent
                return agent
            memo[nid] = None
            return None

        if len(outs) == 1:
            edge = outs[0]
            child = ensure(edge.to_node, nid, edge)
            if isinstance(node, ConnectorNode):
                if _chat_api_should_skip_standalone_role_play_connector(nid):
                    memo[nid] = child
                    return child
                if connector_precedes_role_play_module(flow, nid):
                    next_node = flow.nodes.get(edge.to_node)
                    target_mod = first_module_node_after(flow, edge.to_node)
                    rp_body = ""
                    if isinstance(target_mod, ModuleNode):
                        rp_body = _first_role_play_question_body(
                            flow,
                            target_mod,
                            role_play_module_model,
                            api_key,
                            api_base,
                        )
                    intro_text, generative_llm_usage, generative_prompt = _resolve_connector_intro_text(
                        flow, node, nid, first_connector_nid, connector_model, api_key, api_base
                    )
                    handoff_target_nid = skip_connectors_forward(flow, edge.to_node)
                    agent = _build_connector_agent_langfuse(
                        node,
                        child,
                        connector_model,
                        api_key,
                        api_base,
                        flow=flow,
                        global_memory=global_memory,
                        label=LABEL_CONNECTOR,
                        next_node=next_node,
                        next_target_node_id=handoff_target_nid,
                        intro_text_override=intro_text if intro_text else None,
                        generative_intro_llm_usage=generative_llm_usage,
                        generative_intro_prompt=generative_prompt or None,
                        emit_langfuse_agent_intro=(nid in agent_intro_connector_nids),
                        langfuse_agent_intro_include_following_question=(
                            bool(agent_intro_connector_path) and nid == agent_intro_connector_path[-1]
                        ),
                        question_delivery_prompt_obj=runtime_llm_prompts.question_delivery,
                        connector_retry_prompt_obj=runtime_llm_prompts.tool_connector_retry,
                        retry_prompt_obj=runtime_llm_prompts.tool_retry,
                        role_play_first_question_body=rp_body,
                        connector_tools_model=connector_model,
                        connector_retry_count_max=connector_retry_count_max,
                    )
                    memo[nid] = agent
                    return agent
                memo[nid] = child
                return child
            if not isinstance(node, ModuleNode):
                raise ValueError(f"Unknown node type for {nid}")
            question_ids = _module_question_ids(node, incoming_edge, parent_nid)
            if not question_ids:
                question_ids = list((node.config or {}).get("questions") or {})
            initial_module_memory: dict[str, Any] | None = None
            if resume_state and nid == flow.start_node:
                initial_module_memory = resume_state.get("module_memory")
            module_llm_model = (
                role_play_module_model if node.module_type == "role_play" else model
            )
            agent = _build_module_chain_langfuse(
                flow,
                node,
                question_ids,
                child,
                module_llm_model,
                api_key,
                api_base,
                global_memory=global_memory,
                runtime_llm_prompts=runtime_llm_prompts,
                next_nid=edge.to_node,
                initial_module_memory=initial_module_memory,
                first_connector_nid=first_connector_nid,
                connector_litellm_model=connector_model,
                connector_retry_count_max=connector_retry_count_max,
                merge_role_play_connector_for_chat_api=merge_role_play_connector_for_chat_api,
            )
            memo[nid] = agent
            return agent

        rks = routing_keys_from_edges(outs)
        ordered = order_branch_edges(outs, rks)
        children: list[Any] = []
        for e in ordered:
            children.append(ensure(e.to_node, nid, e))
        dispatch = BranchDispatchAgent(
            children,
            routing_keys=rks,
            global_memory=global_memory,
            ordered_edges=ordered,
        )
        branch_plan = [
            {
                "index": i,
                "branch_signature": {k: branch_condition_value(e, k) for k in rks},
                **(
                    {"branch_value": branch_condition_value(e, rks[0])}
                    if len(rks) == 1
                    else {}
                ),
                "to_node": e.to_node,
                "child_agent": getattr(children[i], "_agent_name", None)
                if i < len(children)
                else None,
                "child_type": type(children[i]).__name__ if i < len(children) else None,
            }
            for i, e in enumerate(ordered)
        ]
        fr_at_build = global_memory.get(KEY_FLOW_ROUTING)
        if not isinstance(fr_at_build, dict):
            fr_at_build = {}
        logger.info(
            "%s langfuse_factory built BranchDispatchAgent id=%s from_node=%r node_type=%s "
            "routing_keys=%r num_children=%s branch_plan=%s global_memory[%s]_at_build=%s parent_nid=%r",
            _FLOW_BRANCH,
            id(dispatch),
            nid,
            type(node).__name__,
            list(rks),
            len(children),
            branch_plan,
            KEY_FLOW_ROUTING,
            dict(fr_at_build),
            parent_nid,
        )
        if isinstance(node, ConnectorNode):
            memo[nid] = dispatch
            return dispatch
        if not isinstance(node, ModuleNode):
            raise ValueError(f"Unknown node type for {nid}")
        question_ids = _module_question_ids(node, incoming_edge, parent_nid)
        if not question_ids:
            question_ids = list((node.config or {}).get("questions") or {})
        initial_module_memory = None
        if resume_state and nid == flow.start_node:
            initial_module_memory = resume_state.get("module_memory")
        module_llm_model = (
            role_play_module_model if node.module_type == "role_play" else model
        )
        agent = _build_module_chain_langfuse(
            flow,
            node,
            question_ids,
            dispatch,
            module_llm_model,
            api_key,
            api_base,
            global_memory=global_memory,
            runtime_llm_prompts=runtime_llm_prompts,
            next_nid=None,
            initial_module_memory=initial_module_memory,
            first_connector_nid=first_connector_nid,
            connector_litellm_model=connector_model,
            connector_retry_count_max=connector_retry_count_max,
            merge_role_play_connector_for_chat_api=merge_role_play_connector_for_chat_api,
        )
        memo[nid] = agent
        return agent

    root = ensure(flow.start_node, None, None)
    if root is None:
        raise ValueError(f"Could not build agent for start_node {flow.start_node!r}")
    return root
