"""
Central registry of all Langfuse prompt names and labels used across the app.

Use this file as the single place to change which prompt or label is used for:
- LlmAgents: module system prompts (including optional ``{{connector_instructions}}`` compiled from the same Langfuse name ``Connector_Prompt`` when merged), connector prompts
- LiteLLM chat completions: input_guard, connector generative intro, tools (ask_followup, ask_retry),
  question delivery / spoken line (``QUESTION_DELIVERY_AGENT_PROMPT``)
- Role-play: scenario ids (RP_XXXX) map to Langfuse folders under ``ROLE_PLAY_LANGFUSE_ROOT`` with
  child prompts ``persona``, ``data``, ``goals``; the parent ``RolePlay Prompt`` assembles them.
  Opening-line generation still uses an inline LiteLLM system prompt (constants below).

Langfuse ops: for each entry in ``ROLE_PLAY_SCENARIO_ID_TO_FOLDER``, create prompts named
``RolePlay/<FolderName>/persona``, ``.../data``, ``.../goals`` (label ``LABEL_ROLE_PLAY_SEGMENTS``).
Copy text from legacy config or ``role_play.json`` until prompts exist, or agent build will fail on fetch.

Role-play goal milestones: create ``Tools/Role_Play_Goal_Report`` (must include ``{{goals}}``; compiled per
scenario for the ``report_role_play_goal`` tool schema; tool args: ``goal_number``, ``reason``) and ``Tools/Role_Play_Goal_Tool_Usage`` (static
text for ``goal_milestone_tool_usage`` in ``RolePlay Prompt``). Add ``{{goal_milestone_tool_usage}}`` to the
``RolePlay Prompt`` template in Langfuse. Put full milestone / handoff-disambiguation instructions in
those Langfuse prompts (the app only compiles ``Role_Play_Goal_Report`` with ``{{goals}}`` and injects
``Role_Play_Goal_Tool_Usage`` verbatim into ``goal_milestone_tool_usage``).

Role-play safety retries: ``ask_retry_role_play`` uses the tool docstring in
``tools/ask_retry_role_play.py``. Create ``Tools/Role_Play_Retry_Tool_Usage`` (injected as
``role_play_retry_tool_usage`` in ``RolePlay Prompt``).
The tool does not run an LLM; it only increments ``role_play_retry_count`` in module memory and returns
fixed guidance (or a handoff instruction when limits are exceeded).

Each prompt has its own label variable.
All other modules (langfuse_factory, input_guard, the tools package, guarded_llm_agent) import from here.
"""

from __future__ import annotations

# -----------------------------------------------------------------------------
# Input Guard (prompt object prefetched in build_flow_agent_from_langfuse; classify only compiles)
# LiteLLM: guard model classifies user input as normal / off_topic / injection.
# -----------------------------------------------------------------------------

GUARD_PROMPT_CLASSIFY: str = "Guardrails_classifier_prompt"
LABEL_GUARD_CLASSIFY: str = "production"  # Guardrails_classifier_prompt

# Role-play segments: scenario-aware on-topic vs meta/off-topic (Langfuse must define this prompt).
GUARD_PROMPT_CLASSIFY_ROLE_PLAY: str = "Guardrails_classifier_role_play"
LABEL_GUARD_CLASSIFY_ROLE_PLAY: str = "production"  # Guardrails_classifier_role_play

# Partial relevance gating for form-helper nodes.
RELEVANCE_GUARD_PROMPT_CLASSIFY: str = "Form_Helper_Relevance_Classifier"
LABEL_RELEVANCE_GUARD_CLASSIFY: str = "production"

# -----------------------------------------------------------------------------
# Connectors
# -----------------------------------------------------------------------------

CONNECTOR_PROMPT: str = "Connector_Prompt"
CONNECTOR_PROMPT_GENERATIVE: str = "Connector_Prompt_Generative"
# ``Connector_Prompt``: standalone ``AutoHandoffConnectorAgent`` system prompt (``compile_connector_prompt``).
CONNECTOR_INSTRUCTIONS_PROMPT: str = "Connector_Instructions"
# ``connector_instructions``: merged first-question ``{{connector_instructions}}`` block only.
LABEL_CONNECTOR: str = "production"  # Connector_Prompt
LABEL_CONNECTOR_INSTRUCTIONS: str = "production"  # connector_instructions (merged first question)
LABEL_CONNECTOR_GENERATIVE: str = "production"  # Connector_Prompt_Generative (first-connector intro)

# -----------------------------------------------------------------------------
# Question delivery / intro paraphrase (LiteLLM: OPENAI_DYNAMIC_INTRO_MODEL)
# Langfuse variables: module_type, transcript, planned_question, question (= planned_question),
# context_type (fixed full_transcript), first_question_flag, acknowledgement.
# -----------------------------------------------------------------------------

QUESTION_DELIVERY_AGENT_PROMPT: str = "Pre_Knock_Out_Intro_Agent"
LABEL_QUESTION_DELIVERY_AGENT: str = "production"

# -----------------------------------------------------------------------------
# Shared snippet compiled into every module system prompt ({{acknowledgement_instructions}})
# -----------------------------------------------------------------------------

ACKNOWLEDGEMENT_INSTRUCTIONS_PROMPT: str = "Acknowledgement_Instructions"
LABEL_ACKNOWLEDGEMENT_INSTRUCTIONS: str = "production"

# -----------------------------------------------------------------------------
# Module (LlmAgent) system prompts by module_type
# -----------------------------------------------------------------------------

MODULE_PROMPT_ICE_BREAKING: str = "Ice_breaking_prompt"
MODULE_PROMPT_KNOCK_OUT: str = "Screening_prompt"
MODULE_PROMPT_BEHAVIOURAL: str = "SIOD_prompt"
MODULE_PROMPT_LANGUAGE: str = "FS_prompt"
MODULE_PROMPT_Q_AND_A: str = "QnA_Prompt"
MODULE_PROMPT_ROLE_PLAY: str = "RolePlay Prompt"
MODULE_PROMPT_DEFAULT: str = "FS_prompt"

MODULE_TYPE_TO_PROMPT: dict[str, str] = {
    "ice_breaking": MODULE_PROMPT_ICE_BREAKING,
    "knock_out": MODULE_PROMPT_KNOCK_OUT,
    "behavioural": MODULE_PROMPT_BEHAVIOURAL,
    "language": MODULE_PROMPT_LANGUAGE,
    "q_and_a": MODULE_PROMPT_Q_AND_A,
    "role_play": MODULE_PROMPT_ROLE_PLAY,
}
MODULE_PROMPT_DEFAULT_NAME: str = MODULE_PROMPT_DEFAULT

LABEL_MODULE_ICE_BREAKING: str = "production"
LABEL_MODULE_KNOCK_OUT: str = "production"
LABEL_MODULE_BEHAVIOURAL: str = "production"
LABEL_MODULE_LANGUAGE: str = "production"
LABEL_MODULE_Q_AND_A: str = "production"
LABEL_MODULE_ROLE_PLAY: str = "production"
LABEL_MODULE_DEFAULT: str = "production"  # when module_type is not in MODULE_TYPE_TO_LABEL

# Map module_type (from config) → label for that module's prompt.
MODULE_TYPE_TO_LABEL: dict[str, str] = {
    "ice_breaking": LABEL_MODULE_ICE_BREAKING,
    "knock_out": LABEL_MODULE_KNOCK_OUT,
    "behavioural": LABEL_MODULE_BEHAVIOURAL,
    "language": LABEL_MODULE_LANGUAGE,
    "q_and_a": LABEL_MODULE_Q_AND_A,
    "role_play": LABEL_MODULE_ROLE_PLAY,
}

# -----------------------------------------------------------------------------
# Role play: per-scenario segments in Langfuse (RolePlay/<folder>/persona|data|goals)
# Scenario ids come from company config (content.scenario_id or question_id RP_XXXX).
# Folder names must match Langfuse prompt path segments under ROLE_PLAY_LANGFUSE_ROOT.
# -----------------------------------------------------------------------------

ROLE_PLAY_LANGFUSE_ROOT: str = "RolePlay"
ROLE_PLAY_SEGMENT_PERSONA: str = "persona"
ROLE_PLAY_SEGMENT_DATA: str = "data"
ROLE_PLAY_SEGMENT_GOALS: str = "goals"
LABEL_ROLE_PLAY_SEGMENTS: str = "production"

# RP_0001 … RP_0007 → Langfuse folder name (child prompts: persona, data, goals).
ROLE_PLAY_SCENARIO_ID_TO_FOLDER: dict[str, str] = {
    "RP_0001": "Missing Items Complaint",
    "RP_0002": "Car Insurance Claim Inquiry",
    "RP_0003": "5G Plan Upgrade",
    "RP_0004": "Package Return",
    "RP_0005": "Flight Rescheduling",
    "RP_0006": "Hotel Check-in",
    "RP_0007": "customer_focus",
    "RP_0008": "nimbit_sales",
    "RP_0009": "reskilling_potential_graduates",
    "RP_0010": "reskilling_potential_retail",
    "RP_0011": "achievement_contact_center",
    "RP_0012": "achievement_graduates",
    "RP_0013": "responsibility_graduates",
    "RP_0014": "home_depot",
}


def role_play_segment_prompt_name(folder: str, segment: str) -> str:
    """Full Langfuse prompt name, e.g. RolePlay/Restaurant Voucher Dispute Role Play/persona."""
    return f"{ROLE_PLAY_LANGFUSE_ROOT}/{folder}/{segment}"


def role_play_langfuse_prompt_label_metadata(scenario_id: str) -> dict[str, str]:
    """
    Langfuse label metadata for role_play module traces.

    Includes ``prompt_label`` (``RolePlay Prompt`` / ``LABEL_MODULE_ROLE_PLAY``), segment labels
    (persona / data / goal), folder names, and ``role_play_retry_instruction_label``.

    ``persona_folder``, ``data_folder``, and ``goal_folder`` are the Langfuse path folder names from
    ``ROLE_PLAY_SCENARIO_ID_TO_FOLDER`` (e.g. ``customer_focus`` for RP_0007).
    """
    sid = (scenario_id or "").strip()
    folder = ROLE_PLAY_SCENARIO_ID_TO_FOLDER.get(sid)
    if not folder:
        known = ", ".join(sorted(ROLE_PLAY_SCENARIO_ID_TO_FOLDER))
        raise KeyError(
            f"Unknown role_play scenario_id {sid!r}; add it to ROLE_PLAY_SCENARIO_ID_TO_FOLDER. Known: {known}"
        )
    segment_label = LABEL_ROLE_PLAY_SEGMENTS
    return {
        "prompt_label": LABEL_MODULE_ROLE_PLAY,
        "persona_label": segment_label,
        "persona_folder": folder,
        "data_label": segment_label,
        "data_folder": folder,
        "goal_label": segment_label,
        "goal_folder": folder,
        "role_play_retry_instruction_label": LABEL_TOOL_ROLE_PLAY_RETRY_USAGE,
    }


# -----------------------------------------------------------------------------
# Role play: build-time opening line (inline LiteLLM, not Langfuse)
# -----------------------------------------------------------------------------

ROLE_PLAY_OPENING_LINE_DEFAULT: str = "Hello?"
ROLE_PLAY_OPENING_PERSONA_MAX_CHARS: int = 1500
ROLE_PLAY_OPENING_TEMPERATURE: float = 0.0
ROLE_PLAY_OPENING_SEED_DEFAULT: int = 42

ROLE_PLAY_OPENING_SYSTEM: str = (
    "Write exactly one brief spoken line for the very start of the scenario in the persona of the role play character. Carefully refer to the provided persona for it - incase an opening line is already provided then directly use it"
)

# -----------------------------------------------------------------------------
# Tools (LiteLLM: ask_followup, ask_retry)
# Langfuse templates must include variables passed at compile time:
#   Retry_Tool: user_response, classification, information_available_to_agent, flow_structure, last_agent_text
#   Content-policy fallback uses the same Retry_Tool with classification=injection (no extra template variables).
#   Connector_Retry_Tool: user_response, classification, last_agent_text, flow_structure, company_context,
#     agent_capabilities, candidate_intro_info, interview_transcript, connector_intro_script
#   Connector_Prompt (merged first-question ``connector_instructions``): connector_delivery_content,
#     merged_connector_spoken_script, question_text_without_connector, module_name, module_type
#   Generative_Followup / Selective_Followup: existing vars plus last_agent_text (last agent message before user reply)
# -----------------------------------------------------------------------------

TOOL_PROMPT_FOLLOWUP_RETRY_USAGE: str = "Tools/Followup_Retry_Tool_Usage"
TOOL_PROMPT_GENERATIVE_FOLLOWUP: str = "Tools/Generative_Followup"
TOOL_PROMPT_SELECTIVE_FOLLOWUP: str = "Tools/Selective_Followup"
TOOL_PROMPT_RETRY: str = "Tools/Retry_Tool"
TOOL_PROMPT_CONNECTOR_RETRY: str = "Tools/Connector_Retry_Tool"
# Role-play goal milestone: Langfuse ``Tools/Role_Play_Goal_Report`` must define ``{{goals}}`` (compiled per scenario).
TOOL_PROMPT_ROLE_PLAY_GOAL_REPORT: str = "Tools/Role_Play_Goal_Report"
# Static snippet injected into ``RolePlay Prompt`` via ``goal_milestone_tool_usage`` (no template variables).
TOOL_PROMPT_ROLE_PLAY_GOAL_USAGE: str = "Tools/Role_Play_Goal_Tool_Usage"
TOOL_PROMPT_ROLE_PLAY_RETRY_USAGE: str = "Tools/Role_Play_Retry_Tool_Usage"
LABEL_TOOL_GENERATIVE_FOLLOWUP: str = "production"  # Tools/Generative_Followup
LABEL_TOOL_SELECTIVE_FOLLOWUP: str = "production"  # Tools/Selective_Followup
LABEL_TOOL_RETRY: str = "production"  # Tools/Retry_Tool
LABEL_TOOL_CONNECTOR_RETRY: str = "production"  # Tools/Connector_Retry_Tool
LABEL_TOOL_USAGE: str = "production"  # Tools/Followup_Retry_Tool_Usage (injected into module prompts)
LABEL_TOOL_ROLE_PLAY_GOAL_REPORT: str = "production"  # Tools/Role_Play_Goal_Report
LABEL_TOOL_ROLE_PLAY_GOAL_USAGE: str = "production"  # Tools/Role_Play_Goal_Tool_Usage
LABEL_TOOL_ROLE_PLAY_RETRY_USAGE: str = "production"  # Tools/Role_Play_Retry_Tool_Usage


def module_prompt_label(module_type: str) -> str:
    """Langfuse label for a module's main system prompt."""
    return MODULE_TYPE_TO_LABEL.get((module_type or "").strip(), LABEL_MODULE_DEFAULT)


def label_for_tool_prompt_type(tool_type: str) -> str | None:
    """Langfuse label for a tool prompt type (``MODULE_MEMORY_KEY_TOOL_PROMPT_TYPE`` values)."""
    key = (tool_type or "").strip().lower()
    mapping = {
        "generative followup": LABEL_TOOL_GENERATIVE_FOLLOWUP,
        "selective followup": LABEL_TOOL_SELECTIVE_FOLLOWUP,
        "retry tool": LABEL_TOOL_RETRY,
        "retry connector tool": LABEL_TOOL_CONNECTOR_RETRY,
    }
    return mapping.get(key)
