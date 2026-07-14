"""
Cartesia Voice Agent App.
Config can be loaded dynamically via:
  1. Calls API start event metadata (flow_config field)
  2. POST /api/config/load (from FlowForge)
  3. Falls back to DEFAULT_CONFIG_PATH (company_configs/TP_DynamicFlow2.json) if neither is available.
Run: uvicorn main:app.fastapi_app --host 0.0.0.0 --port 8001
"""

import dataclasses
import json
import logging
import os
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

load_dotenv()

from fastapi.middleware.cors import CORSMiddleware
from line.events import (
    AgentHandedOff,
    AgentSendCustom,
    AgentTurnEnded,
    CallEnded,
    CallStarted,
    UserDtmfSent,
    UserTextSent,
    UserTurnEnded,
    UserTurnStarted,
)
try:
    from line.events import UserCustomSent
except ImportError:
    UserCustomSent = None  # older line SDK without custom client events
try:
    from line.events import LogMetric
except ImportError:
    LogMetric = None  # type: ignore[misc, assignment]

# Input event type strings (harness -> agent); used to forward event name to frontend via AgentSendCustom.
_INPUT_EVENT_TYPES = frozenset({
    "call_started",
    "call_ended",
    "agent_handed_off",
    "user_turn_started",
    "user_dtmf_sent",
    "user_text_sent",
    "user_turn_ended",
    "agent_turn_started",
    "agent_text_sent",
    "agent_dtmf_sent",
    "agent_turn_ended",
    "user_custom_sent",
})

# Extra input event classes merged into each agent's run_filter for VoiceAgentApp
# (see line.voice_agent_app.ConversationRunner._start_agent_task: every matching event
# cancels the previous agent task before starting a new process()).
#
# UserTurnStarted is excluded from run_filter and handled only via cancel_filter so
# in-flight agent work (e.g. silence nudge sleep) is interrupted without starting a
# new process() turn. make_silence_nudge_cancel_filter still updates SilenceNudgeAgent
# state (_user_speaking, watch generation) on that cancel path.
#
# We intentionally do NOT widen with AgentTextSent, AgentTurnStarted, or AgentDtmfSent:
# those are TTS/harness replay messages that can arrive while an LLM stream is still
# active and would cancel it mid-stream. They still land on ConversationRunner.history
# and appear on event.history for the next run (e.g. UserTurnEnded). Wrappers that must
# receive process() for those types should list them explicitly on run_filter.
_RUN_FILTER_WIDEN_CLASSES = (
    CallStarted,
    CallEnded,
    AgentHandedOff,
    UserDtmfSent,
    UserTextSent,
    UserTurnEnded,
    AgentTurnEnded,
) + ((UserCustomSent,) if UserCustomSent is not None else ())
from line.voice_agent_app import CallRequest, VoiceAgentApp, AgentEnv, PreCallResult

from wrappers.duration_aware_agent import DurationAwareAgent
from wrappers.speed_wrapper_agent import SpeedWrapper
from wrappers.silence_nudge_agent import SilenceNudgeAgent, make_silence_nudge_cancel_filter
from src.langfuse_factory import build_flow_agent_from_langfuse
from src.llm_defaults import resolve_main_llm_model
from src.api import config_store
from src.api.router import router as config_router
from src.api.sessions import router as sessions_router
from src.db.sessions import resolve_unique_user_project_id, upsert_user_session
from src.logging.flow_logger import dump_conv_history_to_log
from src.logging.litellm_call_log import (
    ensure_cartesia_silence_stderr_logging,
    install_litellm_call_logging,
)
from src.logging.observability_tracing import (
    end_call_session,
    extract_tts_delivered_text,
    finalize_traces_on_call_end,
    flush as observability_flush,
    reconcile_last_trace_with_tts_delivery,
    start_call_session,
)
from src.frontend_error_agent import FrontendErrorOnlyAgent
from src.frontend_errors import yield_frontend_error
from voice_config import get_pre_call_config
import requests
import random

# Flow steps (user_turn, agent_turn, tool_called, global_memory) go only to flow.log
_FLOW_LOG_PATH = Path(__file__).parent / "flow.log"
_flow_log = logging.getLogger("flow")
_flow_log.setLevel(logging.INFO)
_flow_log.propagate = False  # only our handlers, no root logger
if not _flow_log.handlers:
    _flow_log.addHandler(
        logging.FileHandler(_FLOW_LOG_PATH, encoding="utf-8")
    )
    _flow_log.handlers[-1].setFormatter(logging.Formatter("%(message)s"))

# Branch-dispatch tracing (stdlib loggers with message prefix "[FlowBranch]") — not visible by default
# because the Line SDK uses Loguru; route these to flow_branch.log (and optionally stderr).
_FLOW_BRANCH_LOG_PATH = Path(
    os.getenv("FLOW_BRANCH_LOG_PATH", str(Path(__file__).parent / "flow_branch.log"))
)
_FLOW_BRANCH_LOGGER_NAMES = (
    "wrappers.branch_dispatch_agent",
    "wrappers.guarded_llm_agent",
    "src.langfuse_factory",
    "tools.store_flow_routing",
    "src.flow.decision",
)


class _FlowBranchFilter(logging.Filter):
    """Keep only branch-routing trace lines (shared prefix)."""

    _prefix = "[FlowBranch]"

    def filter(self, record: logging.LogRecord) -> bool:
        return record.getMessage().startswith(self._prefix)


def _configure_flow_branch_logging() -> None:
    if os.getenv("FLOW_BRANCH_LOG", "true").lower() in ("0", "false", "no"):
        return
    root = logging.getLogger()
    if any(getattr(h, "_flow_branch_sink", False) for h in root.handlers):
        return
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")

    fh = logging.FileHandler(_FLOW_BRANCH_LOG_PATH, encoding="utf-8")
    fh.setLevel(logging.INFO)
    fh.addFilter(_FlowBranchFilter())
    fh.setFormatter(fmt)
    fh._flow_branch_sink = True  # type: ignore[attr-defined]
    root.addHandler(fh)

    if os.getenv("FLOW_BRANCH_LOG_STDERR", "").lower() in ("1", "true", "yes"):
        sh = logging.StreamHandler(sys.stderr)
        sh.setLevel(logging.INFO)
        sh.addFilter(_FlowBranchFilter())
        sh.setFormatter(fmt)
        sh._flow_branch_sink = True  # type: ignore[attr-defined]
        root.addHandler(sh)

    for name in _FLOW_BRANCH_LOGGER_NAMES:
        logging.getLogger(name).setLevel(logging.INFO)


_configure_flow_branch_logging()

DEFAULT_CONFIG_PATH = Path(__file__).parent / "company_configs" / "TP_DynamicFlow2.json"
# Defaults for Cartesia chat testing when metadata has no user_id/project_id
DEFAULT_USER_ID = f"cartesia_chat_user_{str(uuid.uuid4())}_{random.randint(1,10000000)}"
DEFAULT_PROJECT_ID = f"cartesia_chat_project_{str(uuid.uuid4())}"

_CALL_METADATA_KEYS = [
    "id", "agent_id", "agent_name", "start_time", "telephony_params",
    "status", "deployment_id", "deployment_version_id", "deployment_region",
]

logger = logging.getLogger(__name__)


def retrieve_call_metadata_by_id(call_id: str) -> dict[str, Any] | None:
    """
    Fetch GET /agents/calls/{call_id} (with retries) and return a subset of keys for
    Playground. Returns None on failure.
    """
    from src.cartesia_call_metadata import retrieve_call_metadata_by_id as _fetch_full

    full = _fetch_full(call_id)
    if full is None:
        return None
    return {key: full.get(key) for key in _CALL_METADATA_KEYS}


def _event_without_user_custom_in_history(event: Any) -> Any:
    """
    Return an event with UserCustomSent stripped from history.
    LlmAgent's history builder does not recognize UserCustomSent and raises warning;
    we filter it out at the top level so the inner agent never sees it in history.
    No-op when UserCustomSent is not available (older line SDK).
    """
    if UserCustomSent is None:
        return event
    history = getattr(event, "history", None)
    if not history:
        return event
    filtered = [e for e in history if not isinstance(e, UserCustomSent)]
    if len(filtered) == len(history):
        return event
    if dataclasses.is_dataclass(event) and not isinstance(event, type):
        return dataclasses.replace(event, history=filtered)
    if hasattr(event, "__dict__"):
        d = dict(vars(event))
        d["history"] = filtered
        return type(event)(**d)
    return event


class _SessionTracingWrapper:
    """
    Wraps the root agent: sets session_id (Langfuse Session Id) and optionally
    user_id_project_id on env (MongoDB + Langfuse trace metadata). On call end,
    finalizes and flushes Langfuse immediately before yielding the ``call_ended``
    custom event. The Line runner stops the agent generator right after that yield
    on websocket disconnect, so post-yield or finally-block cleanup never runs.
    Optionally propagates call_metadata (from Cartesia Calls API) into env.

    For per-question ``control.flag_wait``, ``PreSpeakGateAgent`` shows UI instructions and
    proceeds only when the frontend sends ``UserCustomSent`` with type
    ``TakeButtonAcknowledgementAck`` (no timeout auto-advance).

    On ``call_started``, echoes ``AgentSendCustom`` metadata including ``session_id`` (same as
    Langfuse session) for the frontend, then ``LogMetric(name="callstarted", value=time.time())``
    so Cartesia transcript records call-open time next to that custom event.
    """

    def __init__(
        self,
        inner,
        call_metadata: dict[str, Any] | None = None,
        *,
        session_id: str | None = None,
        user_id_project_id: str | None = None,
        resumed_conv_history: list[Any] | None = None,
        langfuse_env: Any | None = None,
    ):
        self._inner = inner
        self._session_id = session_id or ("call_" + str(uuid.uuid4()))
        self._call_metadata = call_metadata
        self._user_id_project_id = user_id_project_id
        self._resumed_conv_history = resumed_conv_history
        # Line's ConversationRunner passes a fresh TurnEnv() per websocket event.
        # Langfuse trace refs and deferred .end() state must live on the call-scoped
        # AgentEnv from get_agent(), not on the ephemeral TurnEnv, or AgentTurnEnded
        # reconciliation and Sessions grouping break across events.
        self._langfuse_env = langfuse_env
        if langfuse_env is not None:
            self._bind_call_env(langfuse_env)

    def _call_env(self, turn_env: Any) -> Any:
        """Persistent env for session/Langfuse/Mongo state across per-event TurnEnv instances."""
        return self._langfuse_env if self._langfuse_env is not None else turn_env

    def _bind_call_env(self, env: Any) -> None:
        """Attach call-scoped identifiers used by Langfuse tracing and MongoDB."""
        if hasattr(env, "__setitem__"):
            env["session_id"] = self._session_id
            if self._call_metadata:
                env["call_metadata"] = self._call_metadata
            if self._user_id_project_id is not None:
                env["user_id_project_id"] = self._user_id_project_id
            if self._resumed_conv_history is not None:
                env["resumed_conv_history"] = self._resumed_conv_history
        else:
            setattr(env, "session_id", self._session_id)
            if self._call_metadata:
                setattr(env, "call_metadata", self._call_metadata)
            if self._user_id_project_id is not None:
                setattr(env, "user_id_project_id", self._user_id_project_id)
            if self._resumed_conv_history is not None:
                setattr(env, "resumed_conv_history", self._resumed_conv_history)

    async def process(self, env, event):
        pe = self._call_env(env)
        self._bind_call_env(pe)
        event = _event_without_user_custom_in_history(event)
        event_type = getattr(event, "type", None)
        if isinstance(event, CallStarted) and not event_type:
            event_type = "call_started"
        if isinstance(event, CallEnded) and not event_type:
            event_type = "call_ended"
        if event_type in _INPUT_EVENT_TYPES:
            meta: dict[str, Any] = {"type": event_type}
            if event_type == "call_started":
                meta["session_id"] = self._session_id
                start_call_session(pe)
            # Must run BEFORE yield: on disconnect the Line runner sets shutdown_event and
            # breaks out of ``async for output in agent_callable(...)`` right after mapping
            # this custom event — the generator never resumes, so post-yield code never runs.
            # All flushing logics must be put in this if block
            if event_type == "call_ended":
                print("Finalizing observability traces on CallEnd event")
                finalize_traces_on_call_end(pe, event)
                end_call_session(pe)
                observability_flush()
                print("Observability backends flushed")
            yield AgentSendCustom(metadata=meta)
            if event_type == "call_started" and LogMetric is not None:
                yield LogMetric(name="callstarted", value=float(time.time()))
        # Align Langfuse trace's response with TTS-delivered audio. Cartesia's
        # AgentTurnEnded.content is the authoritative ledger of AgentTextSent
        # chunks the harness confirmed reached audio (interrupted chunks are
        # absent). Run before forwarding so we reconcile against the trace
        # committed by the previous agent turn — never against a trace the
        # inner agent may open while handling this event.
        if isinstance(event, AgentTurnEnded):
            delivered = extract_tts_delivered_text(event)
            if delivered is not None:
                reconcile_last_trace_with_tts_delivery(pe, delivered)
        dump_conv_history_to_log(event)
        from src.deferred_handoff_custom import (
            drain_deferred_agent_handoff_customs_nowait,
            flush_deferred_agent_handoff_customs,
            pending_deferred_handoff_customs,
        )

        try:
            async for x in self._inner.process(pe, event):
                for deferred in drain_deferred_agent_handoff_customs_nowait(pe):
                    yield deferred
                yield x
        except Exception as e:
            logger.exception("Agent process failed: %s", e)
            msg = str(e).lower()
            if "langfuse" in msg:
                code, component, failure_id = 503, "langfuse", "prompt_fetch_failed"
            else:
                code, component, failure_id = 500, "agent", "shl_code_failure"
            for err_ev in yield_frontend_error(code, component, failure_id):
                yield err_ev
            raise
        if pending_deferred_handoff_customs(pe) > 0:
            async for deferred in flush_deferred_agent_handoff_customs(pe):
                yield deferred


def _strip_quotes(val: str | None) -> str | None:
    if val and len(val) >= 2 and val[0] == '"' and val[-1] == '"':
        return val[1:-1]
    return val


def _connector_retry_count_max_from_call(metadata: Any) -> int | None:
    """
    When the chat simulator sets ``metadata.simulator_connector_retry_max``, use that value
    at agent build time instead of ``CONNECTOR_RETRY_COUNT_MAX`` env (voice paths omit this key).
    """
    if not isinstance(metadata, dict):
        return None
    if "simulator_connector_retry_max" not in metadata:
        return None
    try:
        return max(0, int(metadata["simulator_connector_retry_max"]))
    except (TypeError, ValueError):
        return 0


def _config_from_metadata(call_request: CallRequest) -> Path | None:
    """Extract flow_config from Calls API start event metadata, write to temp file."""
    metadata = getattr(call_request, "metadata", None)
    if not isinstance(metadata, dict):
        return None
    flow_config = metadata.get("flow_config")
    if not isinstance(flow_config, dict):
        return None

    tmp = tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", prefix="call_config_", delete=False, dir="/tmp"
    )
    json.dump(flow_config, tmp)
    tmp.close()
    path = Path(tmp.name)
    print(f"[get_agent] Using config from call metadata → {path}")
    return path


# class LoggingAgent:
#     def __init__(self, inner, path="history_sample.txt"):
#         self.inner = inner
#         self.name = "Next Agent"
#         self.path = path
#         # Track yielded events not yet reflected in event.history of next input
#         self._pending_outputs = []
#         self._handoff_marks = []  # list of (index_in_history, agent_name)

#     def _format(self, e):
#         return f"{type(e).__name__}: {e}\n"

#     def _rewrite(self, history, current_event):
#         """Rebuild the entire file from CallStarted -> now."""
#         with open(self.path, "w") as f:
#             f.write("===== Full Event History (reconstructed) =====\n")
#             for idx, e in enumerate(history):
#                 # Insert handoff markers at the recorded positions
#                 for mark_idx, mark_name in self._handoff_marks:
#                     if mark_idx == idx:
#                         f.write(f"\n--- Handoff: now handled by agent '{mark_name}' ---\n")
#                 f.write(self._format(e))
#             # Current event (not yet inside its own history)
#             f.write(self._format(current_event))
#             # Any outputs we've yielded this turn that aren't in history yet
#             for e in self._pending_outputs:
#                 f.write(self._format(e))

#     async def process(self, env, event):
#         history = list(getattr(event, "history", None) or [])

#         # Record a handoff marker at the current end of history
#         if isinstance(event, AgentHandedOff):
#             self._handoff_marks.append((len(history), self.name))

#         # Reset pending outputs at the start of a new input
#         self._pending_outputs = []

#         # Write file from CallStarted through this incoming event
#         self._rewrite(history, event)

#         async for out in self.inner.process(env, event):
#             self._pending_outputs.append(out)
#             # Re-emit the file so tool calls/returns appear immediately
#             self._rewrite(history, event)
#             yield out

async def get_agent(env: AgentEnv, call_request: CallRequest):
    """
    Build the root agent for the interview flow.
    Priority: call metadata > API-loaded config > default file.
    When call_id is 'unknown', fetches the latest call metadata from the
    Cartesia Calls API and attaches it to all Langfuse traces for this session.
    """
    config_path = (
        _config_from_metadata(call_request)
        or config_store.get_config_path()
        or DEFAULT_CONFIG_PATH
    )
    # config_path = DEFAULT_CONFIG_PATH
    print(f"[get_agent] config_path={config_path}")
    agent_call_id = call_request.agent_call_id
    print(f"[get_agent] call_id={call_request.call_id}  agent_call_id={agent_call_id}")

    # For DB and env: use call_id when present, else random id for Cartesia chat testing
    if agent_call_id and str(agent_call_id).lower() != "unknown":
        session_id = agent_call_id
    else:
        session_id = str(uuid.uuid4())

    call_metadata: dict[str, Any] | None = None
    if not agent_call_id or str(agent_call_id).lower() == "unknown":
        call_metadata = {
            "id": "chat-cli",
            "agent_id": "unknown",
            "agent_name": "unknown",
            "start_time": "unknown",
            "telephony_params": {},
            "status": "unknown",
            "deployment_id": "unknown",
            "deployment_version_id": "chat-cli",
            "deployment_region": "unknown",
        }
    else:
        call_metadata = retrieve_call_metadata_by_id(agent_call_id)
        if call_metadata:
            print(f"[get_agent] Retrieved Cartesia call metadata for agent_call_id {agent_call_id}: {call_metadata}")
        else:
            print(f"[get_agent] Could not retrieve Cartesia call metadata for agent_call_id {agent_call_id}")

    api_base = _strip_quotes(os.getenv("OPENAI_ENDPOINT"))
    api_key = _strip_quotes(os.getenv("OPENAI_API_KEY"))

    model = resolve_main_llm_model(_strip_quotes(os.getenv("OPENAI_MODEL")))

    # Resolve unique Mongo session key; repeat callers get a suffixed key instead of resuming.
    user_id_project_id: str | None = None
    base_user_id_project_id: str | None = None
    call_number: int | None = None
    metadata = getattr(call_request, "metadata", None) or {}
    connector_retry_count_max = _connector_retry_count_max_from_call(metadata)
    is_chat_api_call = bool(isinstance(metadata, dict) and metadata.get("cartesia_chat_api"))
    if isinstance(metadata, dict):
        user_id = metadata.get("user_id")
        project_id = metadata.get("project_id")
        use_defaults = user_id is None or project_id is None
        if use_defaults:
            user_id = user_id if user_id is not None else DEFAULT_USER_ID
            project_id = project_id if project_id is not None else DEFAULT_PROJECT_ID
        base_user_id_project_id = f"{user_id}_{project_id}"
        user_id_project_id, call_number, mongo_err = await resolve_unique_user_project_id(
            base_user_id_project_id,
            env=env,
        )
        if mongo_err is not None:
            logger.error("Session key allocation failed (MongoDB): %s", mongo_err)
            err_agent = FrontendErrorOnlyAgent(503, "backend", "session_key_allocation_failed")
            return _wrap_for_voice(err_agent, call_metadata, session_id, user_id_project_id, env)
        if call_number > 1:
            logger.info(
                "Prior session exists for %r; starting call #%s as %r",
                base_user_id_project_id,
                call_number,
                user_id_project_id,
            )

    # Always start a fresh flow (no resume)
    try:
        agent = build_flow_agent_from_langfuse(
            config_path=config_path,
            model=model,
            api_key=api_key,
            api_base=api_base,
            connector_retry_count_max=connector_retry_count_max,
            merge_role_play_connector_for_chat_api=is_chat_api_call,
        )
    except Exception as e:
        return _agent_for_build_failure(e, call_metadata, session_id, user_id_project_id, env)

    if user_id_project_id:
        project_config = metadata.get("project_config") if isinstance(metadata, dict) else None
        if not isinstance(project_config, dict):
            load_path = DEFAULT_CONFIG_PATH if (metadata and (metadata.get("user_id") is None or metadata.get("project_id") is None)) else config_path
            try:
                with open(load_path, encoding="utf-8") as f:
                    project_config = json.load(f)
            except Exception as e:
                logger.warning("Could not load project_config from %s: %s", load_path, e)
                project_config = {}
        await upsert_user_session(
            user_id_project_id,
            session_id=session_id,
            project_config=project_config,
            session_mode="new",
            base_user_id_project_id=base_user_id_project_id,
            call_number=call_number,
        )

    _register_eval_context_for_call(env, config_path)
    return _wrap_built_agent(
        agent,
        call_metadata=call_metadata,
        session_id=session_id,
        user_id_project_id=user_id_project_id,
        langfuse_env=env,
    )


def _agent_for_build_failure(
    exc: Exception,
    call_metadata: dict[str, Any] | None,
    session_id: str,
    user_id_project_id: str | None,
    env: AgentEnv,
) -> Any:
    logger.exception("build_flow_agent_from_langfuse failed: %s", exc)
    msg = str(exc).lower()
    if "langfuse" in msg or "prompt" in msg:
        err_agent = FrontendErrorOnlyAgent(503, "langfuse", "prompt_fetch_failed")
    elif "validation" in msg or "config" in msg or isinstance(exc, (ValueError, json.JSONDecodeError)):
        err_agent = FrontendErrorOnlyAgent(422, "config", "flow_config_validation_failed")
    else:
        err_agent = FrontendErrorOnlyAgent(500, "agent", "shl_code_failure")
    return _wrap_for_voice(err_agent, call_metadata, session_id, user_id_project_id, env)


def _register_eval_context_for_call(env: AgentEnv, config_path: str | Path) -> None:
    """Register company config + module tools for per-turn Braintrust ``scorer_data`` attachment."""
    try:
        from src.config.loader import load_company_config
        from src.logging.tracing_eval_context import register_session_eval_context_on_env
        from tools.tools_wrapper_config import MODULE_TOOLS

        cc = load_company_config(config_path)
        register_session_eval_context_on_env(
            env,
            company_config_raw=cc.raw,
            module_tools_map=MODULE_TOOLS,
        )
    except Exception as exc:
        logger.warning("Failed to register session eval context: %s", exc)


def _wrap_built_agent(
    agent: Any,
    *,
    call_metadata: dict[str, Any] | None,
    session_id: str,
    user_id_project_id: str | None,
    langfuse_env: AgentEnv,
    resumed_conv_history: list[Any] | None = None,
) -> Any:
    try:
        from src.logging.tracing_node_type import find_global_memory_from_agent, sync_trace_registry_env

        gm = find_global_memory_from_agent(agent)
        if gm is not None:
            sync_trace_registry_env(langfuse_env, gm)
    except Exception:
        pass
    agent = DurationAwareAgent(agent)
    silence_nudge = SilenceNudgeAgent(agent)
    wrapped = _SessionTracingWrapper(
        SpeedWrapper(silence_nudge),
        call_metadata=call_metadata,
        session_id=session_id,
        user_id_project_id=user_id_project_id,
        resumed_conv_history=resumed_conv_history,
        langfuse_env=langfuse_env,
    )
    return _wrap_for_voice(wrapped, call_metadata, session_id, user_id_project_id, langfuse_env, silence_nudge)


def _wrap_for_voice(
    wrapped: Any,
    call_metadata: dict[str, Any] | None,
    session_id: str,
    user_id_project_id: str | None,
    langfuse_env: AgentEnv,
    silence_nudge: Any | None = None,
) -> Any:
    if silence_nudge is None:
        if hasattr(wrapped, "run_filter"):
            run_filter = [
                t
                for t in set(wrapped.run_filter) | set(_RUN_FILTER_WIDEN_CLASSES)
                if t is not UserTurnStarted
            ]
            return (wrapped, run_filter, make_silence_nudge_cancel_filter(wrapped))
        return wrapped
    if hasattr(silence_nudge, "run_filter"):
        run_filter = [
            t
            for t in set(silence_nudge.run_filter) | set(_RUN_FILTER_WIDEN_CLASSES)
            if t is not UserTurnStarted
        ]
        return (wrapped, run_filter, make_silence_nudge_cancel_filter(silence_nudge))
    return wrapped


async def pre_call_handler(call_request: CallRequest):
    """Pre-call config for TTS and STT. Constants live in voice_config.py (project root)."""
    return PreCallResult(config=get_pre_call_config())

app = VoiceAgentApp(get_agent=get_agent, pre_call_handler=pre_call_handler)

app.fastapi_app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Content-Type", "Authorization"],
)

app.fastapi_app.include_router(config_router)
app.fastapi_app.include_router(sessions_router)

install_litellm_call_logging()
ensure_cartesia_silence_stderr_logging()

if __name__ == "__main__":
    app.run()
