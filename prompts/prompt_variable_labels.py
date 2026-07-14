"""
Human-readable labels for module prompt variables.

Used when building ``information_available_to_agent`` for follow-up / retry tool LLM prompts
(``Label: value`` lines, one per variable defined for the module in ``prompts/module_prompt_variables.json``).
"""

from __future__ import annotations

# Variable name (JSON / Langfuse placeholder key) -> display label for the compiled block.
PROMPT_VARIABLE_LABELS: dict[str, str] = {
    "persona": "Persona",
    "languages": "Languages",
    "company_context": "Company_Context",
    "module_name": "Module_Name",
    "question_text": "Question_Text",
    "tool_usage": "Tool_Usage",
    "memory_key": "Memory_Key",
    "max_duration_seconds": "Max_Duration_Seconds",
    "criticality": "Criticality",
    "rubrics": "Rubrics",
    "delivery_mode": "Delivery_Mode",
    "faq_block": "FAQ_Block",
    "user_prompt": "User_Prompt",
    "faq_questions": "FAQ_Questions",
    "retry_prompt": "Retry_Prompt",
    "data": "Data",
    "goals": "Goals",
    "edge_case_handling": "Edge_Case_Handling",
    "goal_milestone_tool_usage": "Goal_Milestone_Tool_Usage",
    "role_play_retry_tool_usage": "Role_Play_Retry_Tool_Usage",
    "module_description": "Module_Description",
    "connector_delivery_content": "Connector_Delivery_Content",
    "question_text_without_connector": "Question_Text_Without_Connector",
    "connector_instructions": "Connector_Instructions",
}
