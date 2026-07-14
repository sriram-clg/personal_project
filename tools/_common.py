"""Shared helpers and constants for interview loopback tools."""

from __future__ import annotations

import os
import time
from typing import Any

import litellm

from src.memory import (
    KEY_FOLLOWUP_COUNT,
    KEY_FOLLOWUP_COUNT_MAX,
    KEY_FOLLOWUPS_ASKED,
    KEY_LAST_AGENT_TEXT,
)

FOLLOWUP_TYPE_GENERATIVE = "generative"
FOLLOWUP_TYPE_FROM_LIST = "from_list"

MODULE_MEMORY_KEY_TOOL_PROMPT_TYPE = "_langfuse_tool_prompt_type"
MODULE_MEMORY_KEY_TOOL_PROMPT_VARS = "_langfuse_tool_prompt_vars"
MODULE_MEMORY_KEY_LAST_TOOL_LLM_USAGE = "_last_tool_llm_usage"
MODULE_MEMORY_KEY_INPUT_GUARD_RESPONSE = "_input_guard_response"
TOOL_TYPE_GENERATIVE_FOLLOWUP = "generative followup"
TOOL_TYPE_SELECTIVE_FOLLOWUP = "selective followup"
TOOL_TYPE_RETRY = "retry tool"
TOOL_TYPE_RETRY_CONNECTOR = "retry connector tool"


def last_agent_text_from_module_memory(module_memory: dict[str, Any] | None) -> str:
    """Text of the last agent turn before the user's reply; set by GuardedLlmAgent each turn."""
    if not module_memory or not isinstance(module_memory, dict):
        return ""
    raw = module_memory.get(KEY_LAST_AGENT_TEXT)
    if isinstance(raw, str):
        return raw.strip()
    return str(raw).strip() if raw else ""


def tools_llm_model(fallback: str = "") -> str:
    """Resolve tool inner-LLM model: ``OPENAI_TOOLS_MODEL``, else ``fallback``, else main default."""
    explicit = (os.getenv("OPENAI_TOOLS_MODEL") or "").strip()
    if explicit:
        return explicit
    fb = (fallback or "").strip()
    if fb:
        return fb
    from src.llm_defaults import DEFAULT_LLM_MODEL

    return DEFAULT_LLM_MODEL


def tools_temperature() -> float:
    return float(os.getenv("TOOLS_TEMPERATURE"))


def messages_to_markdown(messages: list[dict[str, str]]) -> str:
    parts = []
    for msg in messages:
        role = (msg.get("role") or "system").capitalize()
        content = (msg.get("content") or "").strip()
        if content:
            parts.append(f"### {role}\n\n{content}")
    return "\n\n".join(parts) if parts else ""


def set_prompt_vars_on_module_memory(
    module_memory: dict[str, Any] | None,
    tool_type: str,
    variables: dict[str, Any],
) -> None:
    if not module_memory or not isinstance(module_memory, dict):
        return
    module_memory[MODULE_MEMORY_KEY_TOOL_PROMPT_TYPE] = tool_type
    module_memory[MODULE_MEMORY_KEY_TOOL_PROMPT_VARS] = {
        k: (v if isinstance(v, str) else str(v)) for k, v in variables.items()
    }


def build_tool_llm_usage(
    response: Any,
    model: str,
    *,
    llm_duration_ms: float | None = None,
) -> dict[str, Any]:
    """Token/cost from an inner tool LLM call. Set ``llm_duration_ms`` for nested generation spans; overall tool ``duration_ms`` is set in finalize_tool_langfuse_usage."""
    usage_dict: dict[str, Any] = {"model": model}
    if llm_duration_ms is not None:
        try:
            usage_dict["llm_duration_ms"] = float(llm_duration_ms)
        except (TypeError, ValueError):
            pass
    usage = getattr(response, "usage", None)
    if usage is not None:
        usage_dict["input_tokens"] = getattr(usage, "prompt_tokens", None) or (
            usage.get("prompt_tokens") if isinstance(usage, dict) else None
        )
        usage_dict["output_tokens"] = getattr(usage, "completion_tokens", None) or (
            usage.get("completion_tokens") if isinstance(usage, dict) else None
        )
    try:
        cost = litellm.completion_cost(completion_response=response)
        if cost is not None:
            usage_dict["cost"] = float(cost)
    except Exception:
        pass
    return usage_dict


def set_tool_llm_usage_on_module_memory(
    module_memory: dict[str, Any] | None, llm_usage: dict[str, Any]
) -> None:
    if not module_memory or not isinstance(module_memory, dict):
        return
    module_memory[MODULE_MEMORY_KEY_LAST_TOOL_LLM_USAGE] = llm_usage


def record_tool_loopback_duration_ms(env: Any, tool_call_id: str, duration_ms: float) -> None:
    """Store @loopback_tool wall time (ms) for Langfuse tool spans (keyed by tool_call_id)."""
    if env is None or not tool_call_id:
        return
    try:
        key = "_langfuse_tool_loopback_duration_ms"
        m = env.get(key) if hasattr(env, "get") else getattr(env, key, None)
        if not isinstance(m, dict):
            m = {}
        m[str(tool_call_id).strip()] = float(duration_ms)
        if hasattr(env, "__setitem__"):
            env[key] = m
        else:
            setattr(env, key, m)
    except Exception:
        pass


def finalize_tool_langfuse_usage(
    memory: dict[str, Any] | None,
    t_tool_start: float,
    *,
    env: Any = None,
    tool_call_id: str = "",
) -> None:
    """Set loopback body ``duration_ms`` on memory for Langfuse; optionally mirror to env by tool_call_id."""
    td = (time.perf_counter() - t_tool_start) * 1000.0
    if env is not None and tool_call_id:
        record_tool_loopback_duration_ms(env, tool_call_id, td)
    if not memory or not isinstance(memory, dict):
        return
    u = memory.get(MODULE_MEMORY_KEY_LAST_TOOL_LLM_USAGE)
    if isinstance(u, dict):
        u["duration_ms"] = td
    else:
        memory[MODULE_MEMORY_KEY_LAST_TOOL_LLM_USAGE] = {"duration_ms": td}


def _langfuse_env_from_agent_chain(agent: Any) -> Any:
    """Find the trace ``env`` Cartesia Line stores on the inner LLM agent.

    ``ctx.agent`` is often the outer wrapper (e.g. ``GuardedLlmAgent``) while
    ``_langfuse_env`` is set only on ``agent._inner``. Walking the chain fixes
    ``env is None`` inside loopback tools so nested generation spans can attach.
    """
    visited: set[int] = set()
    cur: Any = agent
    while cur is not None and id(cur) not in visited:
        visited.add(id(cur))
        e = getattr(cur, "_langfuse_env", None)
        if e is not None:
            return e
        nxt = getattr(cur, "_inner", None)
        if nxt is None:
            nxt = getattr(cur, "_llm_agent", None)
        if nxt is None:
            nxt = getattr(cur, "_wrapped", None)
        cur = nxt
    return None


def agent_system_prompt_text(agent: Any) -> str:
    """Best-effort full system prompt for an agent chain (e.g. Langfuse handoff tool output).

    Walks ``_inner`` / ``_llm_agent`` / ``_wrapped`` like :func:`_langfuse_env_from_agent_chain`
    and reads ``_system_prompt`` or ``config.system_prompt``.
    """
    seen: set[int] = set()
    cur: Any = agent
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        sp = getattr(cur, "_system_prompt", None)
        if isinstance(sp, str) and sp.strip():
            return sp.strip()
        cfg = getattr(cur, "config", None)
        if cfg is not None:
            csp = getattr(cfg, "system_prompt", None)
            if isinstance(csp, str) and csp.strip():
                return csp.strip()
        cur = getattr(cur, "_inner", None) or getattr(cur, "_llm_agent", None) or getattr(
            cur, "_wrapped", None
        )
    return ""


def get_langfuse_tool_context(
    ctx: Any,
    tool_name: str,
    tool_args: dict[str, Any],
    *,
    resolve: bool = True,
) -> tuple[Any, str]:
    """Return ``(env, tool_call_id)`` for Langfuse. When ``resolve`` is True, map ``ctx`` ids to the
    tool span key used by :func:`start_tool_span` (see :func:`resolve_tool_call_id_for_langfuse`).
    """
    env = None
    tool_call_id = ""
    try:
        env = getattr(ctx, "env", None)
        if env is None:
            agent = getattr(ctx, "agent", None)
            if agent is not None:
                env = _langfuse_env_from_agent_chain(agent)
        tool_call_id = (getattr(ctx, "tool_call_id", None) or getattr(ctx, "id", None) or "") or ""
        if isinstance(tool_call_id, str):
            tool_call_id = tool_call_id.strip()
        else:
            tool_call_id = str(tool_call_id) if tool_call_id else ""
        if resolve and env is not None and tool_name:
            from src.logging.observability_tracing import resolve_tool_call_id_for_langfuse

            tool_call_id = resolve_tool_call_id_for_langfuse(env, tool_name, tool_call_id)
    except Exception:
        pass
    return (env, tool_call_id)


def compile_prompt_obj_to_system_messages(prompt_obj: Any, **variables: Any) -> list[dict[str, str]]:
    """Compile a Langfuse tool prompt and return a single system-role LiteLLM message."""
    string_vars = {k: (v if isinstance(v, str) else str(v)) for k, v in variables.items()}
    compiled = prompt_obj.compile(**string_vars)
    return compiled_to_messages(compiled)


def compile_followup_system_prompt_markdown(
    tool_type: str,
    variables: dict[str, Any],
    prompt_obj: Any,
) -> str:
    if tool_type == TOOL_TYPE_GENERATIVE_FOLLOWUP:
        string_vars = {
            "candidate_response": variables.get("candidate_response", "(empty)"),
            "boundary_prompt": variables.get("boundary_prompt", ""),
            "information_available_to_agent": variables.get("information_available_to_agent", ""),
            "last_agent_text": variables.get("last_agent_text", ""),
        }
    elif tool_type == TOOL_TYPE_SELECTIVE_FOLLOWUP:
        string_vars = {
            "candidate_response": variables.get("candidate_response", "(empty)"),
            "followup_options": variables.get("followup_options", ""),
            "information_available_to_agent": variables.get("information_available_to_agent", ""),
            "last_agent_text": variables.get("last_agent_text", ""),
        }
    else:
        return ""
    return messages_to_markdown(
        compile_prompt_obj_to_system_messages(prompt_obj, **string_vars)
    )


# Backward-compatible alias
compile_followup_prompt_to_markdown = compile_followup_system_prompt_markdown


def compile_retry_system_prompt_markdown(
    variables: dict[str, Any],
    prompt_obj: Any,
) -> str:
    string_vars = {
        "user_response": variables.get("user_response", "(empty or silence)"),
        "classification": variables.get("classification", "not specified"),
        "information_available_to_agent": variables.get("information_available_to_agent", ""),
        "flow_structure": variables.get("flow_structure", ""),
        "last_agent_text": variables.get("last_agent_text", ""),
    }
    return messages_to_markdown(
        compile_prompt_obj_to_system_messages(prompt_obj, **string_vars)
    )


compile_retry_prompt_to_markdown = compile_retry_system_prompt_markdown


def compile_connector_retry_system_prompt_markdown(
    variables: dict[str, Any],
    prompt_obj: Any,
) -> str:
    """Markdown trace for ``ask_retry_connector`` Langfuse compile (Tools/Connector_Retry_Tool)."""
    string_vars = {
        "user_response": variables.get("user_response", "(empty or silence)"),
        "classification": variables.get("classification", "not specified"),
        "last_agent_text": variables.get("last_agent_text", ""),
        "flow_structure": variables.get("flow_structure", ""),
        "company_context": variables.get("company_context", ""),
        "agent_capabilities": variables.get("agent_capabilities", ""),
        "candidate_intro_info": variables.get("candidate_intro_info", ""),
        "interview_transcript": variables.get("interview_transcript", ""),
        "connector_intro_script": variables.get("connector_intro_script", ""),
    }
    return messages_to_markdown(
        compile_prompt_obj_to_system_messages(prompt_obj, **string_vars)
    )


compile_connector_retry_prompt_to_markdown = compile_connector_retry_system_prompt_markdown


def system_messages(system_prompt: str) -> list[dict[str, str]]:
    """LiteLLM messages for a standalone system-only prompt."""
    content = (system_prompt or "").strip()
    return [{"role": "system", "content": content}] if content else []


def compiled_to_system_prompt_text(compiled: Any) -> str:
    """Merged system prompt text from a Langfuse compile result."""
    msgs = compiled_to_messages(compiled)
    if msgs:
        return (msgs[0].get("content") or "").strip()
    if isinstance(compiled, str):
        return compiled.strip()
    return str(compiled).strip()


def compiled_to_messages(compiled: Any) -> list[dict[str, str]]:
    """Turn a Langfuse compiled prompt into LiteLLM messages (single system message only)."""
    if isinstance(compiled, str):
        content = compiled.strip()
        return [{"role": "system", "content": content}] if content else []
    if isinstance(compiled, list):
        parts = [
            (msg.get("content") or "").strip()
            for msg in compiled
            if (msg.get("content") or "").strip()
        ]
        combined = "\n\n".join(parts).strip()
        return [{"role": "system", "content": combined}] if combined else []
    return []


def normalize_followup_type(raw: str | None) -> str:
    if not raw or not str(raw).strip():
        return FOLLOWUP_TYPE_GENERATIVE
    t = str(raw).strip().lower()
    if t in ("fixed", "selective", FOLLOWUP_TYPE_FROM_LIST):
        return FOLLOWUP_TYPE_FROM_LIST
    return FOLLOWUP_TYPE_GENERATIVE
