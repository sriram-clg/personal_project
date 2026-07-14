# Nextgen Cartesia Architecture

This document explains how the Nextgen Assessment Orchestrator (Cartesia) is put together, why each major component exists, and how the components interact. It provides a high-level mental model—from building an interview flow through turn-by-turn execution.

## Glossary

| Term | Definition |
| --- | --- |
| **Agent** | A unit of the conversation responsible for delivering a specific question. Each question in the config is an agent, implemented in Cartesia by the `LlmAgent` class. |
| **Wrapper** | A custom agent class that adds functionality around an agent for more control. Wrappers observe events flowing in and out of the agent. Multiple wrappers may be stacked, each serving a specific purpose. |
| **Tool** | A callable function the agent can invoke to perform structured actions (for example, follow-ups, retries, or flow control). Tools bring deterministic control to the interview flow. |
| **Events** | Typed Python objects for communication between the agent and the Cartesia platform. The agent receives input events from the harness and yields output events to control the conversation. See the [Line SDK events reference](https://docs.cartesia.ai/line/sdk/events). |

## Tools overview

Tools are functions exposed to the question LLM so it can perform structured actions. They are **loopback tools** (Line SDK pattern): execution happens inside the agent runtime and can update memory or return instructions for the LLM to speak next.

Tools live under `tools/` and are instantiated per question by `tools/tools_wrapper_config.py`. See [§4 Tools (detailed)](#4-tools-loopback-tool-calls--usage-and-arguments) for arguments, memory keys, and outputs.

| Tool | Name | Purpose |
| --- | --- | --- |
| Follow-up | `ask_followup` | Generate or pick a follow-up when the answer needs probing. |
| Retry | `ask_retry` | Re-prompt when the response is insufficient, off-topic, injection-like, or silence. |
| Branching decision | `store_flow_routing` | Persist routing into `global_memory["flow_routing"]` for later branching. |
| Candidate info | `store_candidate_info` | Save name, education, specialization, experience into global memory. |
| Speaking duration | `check_user_speaking_duration` | Enforce minimum speak time (uses `DurationAwareAgent`). |
| Role-play retry | `ask_retry_role_play` | Role-play-specific safety retry handling. |
| Role-play goal | `report_role_play_goal` | Report role-play milestone/goal completion. |
| Q&A | `accept_candidate_question` | Handle candidate questions in Q&A modules and enforce end conditions. |

## Wrappers overview

Wrappers add runtime behavior around agents. Implementations live in `wrappers/`:

| Wrapper | Module | Purpose |
| --- | --- | --- |
| Guardrails | `guarded_llm_agent.py` | Input guardrails, transcript/memory updates, tool spans, DB persistence, Langfuse alignment. |
| Form assistance | `relevance_gated_agent.py` | Process partial transcripts for form-assist modules. |
| Pre-speak gate | `pre_speak_gate_agent.py` | Wait for frontend acknowledgement before continuing (`flag_wait`). |
| Duration | `duration_aware_agent.py` | Track user speaking duration on `env`. |
| Silence nudge | `silence_nudge_agent.py` | Schedule silence timeouts and inject synthetic user-turn events. |
| Output validation | `output_stream_guard_agent.py` | Hold-buffered streaming output guard: background safe/unsafe checks; on unsafe, rewrite or pivot before TTS. |
| Branch dispatch | `branch_dispatch_agent.py` | Route to branch children using `global_memory["flow_routing"]`. |

Session-level wrappers (`_SessionTracingWrapper`, `SilenceNudgeAgent`, `OutputStreamGuardAgent`, `DurationAwareAgent`) are applied in `main.get_agent`; see [§1.7](#17-wrapper-attachment-which-wrappers-apply-where) and [§2.2](#22-root-wrappers-what-they-do-at-runtime).

## Architecture overview

The architecture can be broadly divided into two parts:

1. **Build architecture** — How a frontend-provided config (flow graph) is transformed into a runnable chain of agents, with tools, wrappers, prompts, memory, and pre-call settings prepared before the interview begins.
2. **Main architecture** — Turn-by-turn runtime behavior: components, wrappers, tools across assessment modules, and how they interact (guardrails, silence handling, thinking time, and similar features).

## 1. Build architecture

### 1.1 Config Acquisition (Frontend / Call Metadata / Fallback)

The root agent is built inside `main.get_agent(env, call_request)`.

Config selection priority:

1. `flow_config` from call metadata (platform `call_started` metadata path).
2. Config loaded via API route (FlowForge / local config loader).

`main.get_agent` also derives a stable `session_id` and (when available) a `user_id_project_id` used for:

- MongoDB session persistence and resume.
- Langfuse trace metadata (grouping and filtering).

### 1.2 Pre-Call Configuration (TTS / STT)

`main.pre_call_handler` returns a `PreCallResult` whose `config` dict is built by `voice_config.get_pre_call_config()`. This runs before the interview begins and sets platform audio behavior for the call.

Configurable fields (edit constants in `voice_config.py`):

- **TTS** (`config.tts`):
  - `voice_id`: Cartesia voice UUID for default speech.
  - `model`: TTS model id (e.g. `sonic-3.5`).
  - `language`: TTS language code (e.g. `en`).
  - `pronunciation_dict_id` (optional): pronunciation dictionary id when configured.
- **STT** (`config.stt`):
  - `language`: STT language code (e.g. `en`).

Per-question overrides (e.g. role-play `tts_voice_id` / `voice_id` in question content) are applied at runtime via `AgentUpdateCall` on handoff, not in pre-call config.

### 1.3 Building the Flow Agent Graph (Langfuse Factory)

The core build function is:

- `src/langfuse_factory.build_flow_agent_from_langfuse(config_path, model, api_key, api_base, session_memory, resume_state)`

Build inputs:

- Flow graph: loaded from config JSON (`src/config/load_company_config`).
- Main LLM model: `OPENAI_MODEL` when set, else `gpt-5.4-mini` (`src/llm_defaults.DEFAULT_LLM_MODEL`; converted to LiteLLM `openai/...` form).
- Langfuse prompt objects:
  - Prefetched once via `prefetch_runtime_llm_prompts()`.
- Optional `session_memory` (candidate intro info) and `resume_state`.

Build outputs:

- A single “root agent” (an object supporting `process(env, event)`), which internally contains:
  - Connector agents, question agents, and routing dispatchers, connected as a chain/graph.
  - Wrapper layers around question agents and around the root.

### 1.4 Prompt Prefetching (Langfuse)

`prefetch_runtime_llm_prompts()` fetches prompt objects (by name + label) from Langfuse once during build, including:

- Guard classification prompts (general and role-play).
- Output guard classifier prompt (`Guardrails_output_classifier_prompt`).
- Tool prompts for follow-up and retry tools.
- Connector instructions prompt (optional).
- Question delivery prompt (intro paraphrase).
- Role-play tool prompts.

Build-time caching:

- Langfuse prompt objects are cached in `_PROMPT_CACHE`.
- Some compiled “usage text” blocks are cached (tool usage, acknowledgement instructions, role-play usage texts).

### 1.5 Memory Construction (Global vs Module)

Global memory is constructed once per call:

- `src/memory.make_global_memory(company_context, agent_capabilities, candidate_intro_info)`
- Global keys include:
  - `company_context`, `agent_capabilities`, `candidate_intro_info`
  - `flow_structure` (a natural-language, parseable flow summary used by retry logic)
  - `flow_routing` (branch routing results)
  - `interview_transcript` (cumulative transcript lines)

Module memory is created per question-agent instance:

- `src/memory.make_module_memory(followup_count_max, retry_count_max, question_params, module_description, connector_retry_count_max, merged_connector_delivery)`
- Module memory holds per-question counters and snapshots:
  - follow-up and retry counters (+ max)
  - role-play retry counters
  - “retry reason” breakdown counters (silence/off-topic/injection)
  - `question_params` (for tools and paraphrasing)
  - last-user-duration and last-agent-text (set at runtime)
  - fields for the “merged connector delivery” path on the first question

Why this split exists:

- Global memory captures “call-wide state” needed across modules (routing decisions, transcript, candidate info).
- Module memory captures “question-local state” so tools and wrappers can enforce limits and remain deterministic for that question.

### 1.6 Tool Attachment: Choosing Which Tools Go on Which Agent

Tools are attached per question agent inside the factory’s module-chain builder:

- `tools/tools_wrapper_config.assemble_module_tools(...)`:
  - Reads `module_tools_wrappers.json`.
  - Builds concrete tool callables for a given question using:
    - `module_memory` + `global_memory`.
    - Prompts fetched from Langfuse (passed via `runtime_llm_prompts`).
    - Flow routing metadata (int vs str mode), label maps, synonyms.
  - Returns:
    - `tools_list`: callables to expose to the LLM.
    - `tool_names`: string names used for tracing and matching.
    - Some tools return helper compute fns (notably retry tools).

### 1.7 Wrapper Attachment: Which Wrappers Apply Where

Wrappers and wrapper-like agents attach at **five layers** in the built call graph. Platform events flow **outer → inner** at each layer. Only layers 2 and 4 use the `module_wrappers` JSON table; the others are applied by `main.get_agent` or `langfuse_factory` from flow topology and question `control` flags.

| # | Layer | What runs (outermost first) | Where applied |
| --- | --- | --- | --- |
| 1 | **Call-wide (session)** | `_SessionTracingWrapper` → `SilenceNudgeAgent` → `OutputStreamGuardAgent` → `DurationAwareAgent` → … | `main.get_agent`, after `build_flow_agent_from_langfuse` |
| 2 | **Branch routing** | `BranchDispatchAgent` → chosen child chain (sticky) | `langfuse_factory`, when a node has multiple outgoing edges |
| 3 | **Connector node** | `AutoHandoffConnectorAgent` (not a `GuardedLlmAgent` stack) | Terminal / standalone connector nodes in the flow graph |
| 4 | **Per-question (module)** | From `module_wrappers` in JSON (first name = outermost); factory applies inside-out | `wrap_module_question_agent` for each question `LlmAgent` |
| 5 | **Handoff boundary** | `PreSpeakGateAgent` outside the handoff **target** when `control.flag_wait` is set | `langfuse_factory.maybe_wrap_handoff_with_pre_speak` (not in `module_wrappers.json`) |

**How the layers nest:** Layer 1 wraps the entire flow returned by the factory (layers 2–4 inside it). On a branch node, layer 2 sits above the selected child. Module questions are built as layer 4 stacks around each `LlmAgent`. Layer 5 may wrap the agent that receives the next `CallStarted` after a handoff, independent of layer 4.

**Per-question stacks** (layer 4 only; `tools/module_tools_wrappers.json`):

| Case | Stack (outer → inner) |
| --- | --- |
| Default (most modules) | `GuardedLlmAgent` → `LlmAgent` |
| Form assist | `RelevanceGatedAgent` → `GuardedLlmAgent` → `LlmAgent` (JSON: `["RelevanceGatedAgent", "GuardedLlmAgent"]`) |
| Missing `module_wrappers` entry | `GuardedLlmAgent` only (then `LlmAgent` inside the factory) |

Applied by `tools/tools_wrapper_config.wrap_module_question_agent(inner_agent, node_id, question_id, module_id, ...)`.

### 1.8 Building the Module Chain (One Agent Per Question, Linked by Handoff Tools)

Inside `src/langfuse_factory._build_module_chain_langfuse(...)`:

- Each question becomes a `line.llm_agent.LlmAgent` with:
  - `system_prompt`: compiled via Langfuse module prompt template.
  - `introduction`: the spoken question text (with special handling described below).
  - `tools`: loopback tools assembled for that module/question.
  - `extra.stream_options.include_usage=True` so usage can be captured for tracing.
- The question agents are linked so that the LLM can “handoff” to the next question or next section by calling a stable function-tool name.

Stable handoff tool naming is defined in `src/handoff_tool_names.py`:

- `next_question_<qid>` to advance within a module.
- `next_section_<node_id>` to advance to the next node (skipping connectors when appropriate).

Handoff tool implementation:

- The factory uses `src/acknowledgement_agent_handoff.acknowledgement_agent_handoff(...)` which:
  - Requires an `acknowledgement` argument generated by the model.
  - Optionally runs intro paraphrasing on the next question before forwarding `CallStarted`.

### 1.9 Connector Handling (Standalone vs Merged Connector Delivery)

Connectors have two major build-time patterns:

1. **Standalone connector agents**
   - A connector node becomes an `AutoHandoffConnectorAgent` (from `agents/connector_agent.py`).
   - It speaks intro text and hands off.
   - It can include retry handling for interruptions and can trigger Langfuse “agent intro” traces.

2. **Merged connector delivery into the first question**
   - For non-role-play modules, consecutive connectors immediately “above” a module can be merged and spoken as part of the first question’s `introduction`.
   - The merge logic uses topology helpers:
     - `collect_consecutive_connector_chain_ids_above(...)`
     - `merge_connector_delivery_contents(...)`
   - The merged connector block is stored in module memory so tools (especially retry logic) can treat “candidate interrupted during connector delivery” differently.

### 1.10 Branching Build: BranchDispatchAgent

When a node has multiple outgoing edges, the factory builds:

- A `wrappers/branch_dispatch_agent.BranchDispatchAgent` that:
  - Looks at `global_memory["flow_routing"]`.
  - Resolves which branch matches (supports multiple routing keys with AND semantics).
  - Picks a child agent once (sticky) and forwards subsequent events only to that chosen child.

Branch ordering is stable and important:

- `src/flow/decision.order_branch_edges(...)` sorts branch edges deterministically (by int code or normalized string token, then `to_node`).
- Tools use the same ordering to interpret numeric branch selections in string-token mode.

Why a dispatcher wrapper exists:

- The platform hands the root agent a stream of events; we need a single “handoff target” object even when the flow fans out.
- Sticky resolution prevents “branch wobble” if routing memory changes mid-turn or if multiple events arrive after a choice has been made.

### 1.11 Resume Build Path (MongoDB)

In `main.get_agent`, if a `user_id_project_id` is provided:

- MongoDB is queried for existing session state via `src/db/sessions.get_session_by_user_project`.
- If a stored state exists and includes `node_id`, the service builds a “resumed config” by:
  - Setting `start_node` to the stored `node_id` (with connector remap via `skip_connectors_forward`).
  - Optionally trimming the module’s questions so the resumed question id is the first to ask (`src/flow/resume_config_trim.py`).
  - Building the agent chain with `resume_state` and `session_memory`.
  - Restoring event history into all agents so the SDK’s history-based behaviors remain coherent.

Resume output:

- The agent chain starts at the resumed node/question and continues as normal.

## 2. Main architecture

Main architecture answers: “What happens turn-by-turn during a call?”

### 2.1 Events: What the Platform Sends, What We Emit

The system is built on the Line/Cartesia `VoiceAgentApp`. The platform sends typed events (from `line.events`), including:

- `CallStarted`, `CallEnded`
- `UserTurnStarted`, `UserTextSent`, `UserDtmfSent`, `UserTurnEnded`
- `AgentTurnStarted`, `AgentTextSent`, `AgentTurnEnded`
- Tool events: `AgentToolCalled`, `AgentToolReturned`
- Custom events: `UserCustomSent` (frontend acknowledgements), `AgentSendCustom` (server -> frontend)
- Metrics: `LogMetric` (when available)

The agent chain processes these events and yields output events such as:

- `AgentSendText`: speak to the user (TTS).
- `AgentSendCustom`: send metadata to the frontend UI.
- `AgentUpdateCall`: change voice/language settings.
- `LogMetric`: internal markers for speaking/listening transitions.
- Handoff outputs: `AgentHandedOff` (the platform indicates the handoff occurred).

### 2.2 Root Wrappers: What They Do at Runtime

**Call-wide stack** (`main.get_agent`, outermost receives platform events first):

1. `_SessionTracingWrapper` — tracing, env, call-end flush, frontend echo.
2. `SilenceNudgeAgent` — silence scheduling and synthetic user-turn injection.
3. `OutputStreamGuardAgent` — hold-buffered output validation on every `AgentSendText` (see [§2.6](#26-outputstreamguardagent-output-validation)).
4. `DurationAwareAgent` — user speak-duration measurement on `env`.
5. **Inner flow chain** — connectors, `BranchDispatchAgent` (when branching), question agents (per-question wrapper stack below), linked by handoff tools.

**Per active question** (inside the flow chain; see also [§1.7](#17-wrapper-attachment-which-wrappers-apply-where)):

- Default: `GuardedLlmAgent` → `LlmAgent`.
- Form assist: `RelevanceGatedAgent` → `GuardedLlmAgent` → `LlmAgent`.
- When the next step uses `control.flag_wait`, `PreSpeakGateAgent` wraps the **handoff target** agent at that boundary (before `CallStarted` is forwarded).

#### 2.2.1 `_SessionTracingWrapper` (Call-scoped env + safe finalization)

This wrapper exists because the SDK may stop executing the agent generator immediately after a disconnect. It ensures we do critical flush/finalize work *before* yielding the final “call ended” outputs.

Responsibilities:

- Persist `session_id`, `call_metadata`, `user_id_project_id`, and optional `resumed_conv_history` onto a call-scoped env.
- Echo selected incoming platform events back to the frontend as `AgentSendCustom` metadata.
- On `call_ended`, finalize and flush Langfuse traces before yielding the corresponding custom event.
- Filter `UserCustomSent` out of `event.history` before the inner LLM sees it (some SDK versions do not recognize it).
- Run TTS-delivery reconciliation against Langfuse tracing (align trace output to what was actually delivered as audio).

#### 2.2.2 `DurationAwareAgent` (User speaking duration in env)

This wrapper tracks:

- When the user starts speaking (via `UserTurnStarted` cancel-only path and/or events).
- When the user stops speaking (`UserTurnEnded`).

It writes:

- `env["last_user_speak_duration_sec"]`
- `env["last_user_speak_duration_context"]` (a natural-language sentence)

Downstream usage:

- `GuardedLlmAgent` prepends the duration context to the user message so the inner LLM can make better decisions.
- `check_user_speaking_duration` tool can consult the duration for language modules.

#### 2.2.3 `SilenceNudgeAgent` (Server-side silence behavior)

This wrapper schedules a “nudge” after:

- The agent finishes speaking (`AgentTurnEnded` plus platform speaking metrics).
- Neither agent nor user is currently speaking.
- An additional `SILENCE_NUDGE_SECONDS` of quiet passes.

Preferred behavior:

- Find the active `GuardedLlmAgent` inside the current chain (or chosen branch) and inject a synthetic `UserTurnEnded` with a special marker text.
- This allows the *module LLM* to decide how to handle silence using the tools it has (often `ask_retry`) and the module’s retry limits.

Fallback:

- If no guarded agent can be found, or environment flags request it, speak fixed `SILENCE_NUDGE_TEXT` with a capped number of prompts.

Why this exists:

- Silence is a core “voice UX” problem; delegating to the module LLM keeps behavior consistent with the module’s rules and tool availability.

### 2.3 Per-Question Wrapper: GuardedLlmAgent (The Core Runtime Orchestrator)

`wrappers/guarded_llm_agent.GuardedLlmAgent` is the most important runtime component for question agents. It sits “around” a question `LlmAgent` and intercepts user input to provide:

1. **Input guarding**:
   - Off-topic detection
   - Prompt injection / rubric probing detection
   - Silence-timeout classification (server-injected marker)
   - Content-policy fallback handling (LiteLLM safety errors)

2. **Memory updates**:
   - Updates current node/question IDs in global memory.
   - Updates module memory counters (`retry_count`, etc.) in case of content policy violation at LiteLLM level.
   - Maintains `interview_transcript` (global memory) by appending turns and by syncing from merged history when needed.
   - Tracks `last_agent_text` and `last_user_utterance` for tool prompts and paraphrasing.

3. **Tool lifecycle integration**:
   - Starts and ends Langfuse tool spans for every tool call.
   - For LLM-generating tools (`ask_followup`, `ask_retry`) it records nested generation spans including prompt text and usage.

4. **Persistence (resume state)**:
   - Produces a “handoff snapshot” that includes:
     - `node_id`, `question_id`
     - `global_memory`, `module_memory`
     - Serialized merged history (`conv_history`)
   - Persists it to MongoDB via `src/db/sessions.update_session_state`.

Why guard logic is a wrapper rather than inside prompts:

- The platform is event-driven; the system must enforce behaviors regardless of how the LLM responds.
- Wrappers can inject synthetic events and can safely handle tool call boundaries.

### 2.4 RelevanceGatedAgent (Form Assist Mode)

`wrappers/relevance_gated_agent.RelevanceGatedAgent` is used for `form_assist` modules to avoid speaking unless the user asks something relevant while filling a form.

Runtime behavior:

- Buffers `UserTextSent` partial transcripts in batches.
- Classifies each batch for relevance using a separate relevance guard LLM prompt.
- Only forwards relevant batches to the inner agent.
- Sends `AgentSendCustom` events to the frontend:
  - Entering “form mode”
  - Classification outcomes for partial batches

Why it exists:

- Form entry produces lots of partial transcripts; the interview agent should not interrupt unless the user is actually asking for help.

### 2.5 PreSpeakGateAgent (Frontend Acknowledgement Gate)

`wrappers/pre_speak_gate_agent.PreSpeakGateAgent` gates the agent’s speaking based on a frontend “Take button acknowledgement” custom event.

Two modes:

- `gate_mode="pre"` (role-play): emits TakeButton first, waits for ack, then forwards `CallStarted` to the inner agent (so the first speak is gated).
- `gate_mode="post"` (behavioral flag_wait): lets the inner agent speak first, then after a clean `AgentTurnEnded` emits TakeButton and waits for ack before continuing.

This is driven by per-question `control.flag_wait` in config and is applied at build-time by the factory to the relevant handoff boundary.

Why it exists:

- Some interview steps require explicit user acknowledgment before proceeding (UI-mediated pacing).

### 2.6 OutputStreamGuardAgent (Output validation)

Call-wide wrapper in `main.get_agent` (between `SilenceNudgeAgent` and `DurationAwareAgent` on the inward stack). It checks **agent speech** on the way to TTS; **input** guarding stays in `GuardedLlmAgent`.

While the main question LLM streams its reply, a small background model (Langfuse `Guardrails_output_classifier_prompt`, default `gpt-5.4-mini`) inspects the cumulative text the agent has produced so far — in context of what the candidate last said and what the current interview question is. Each inspection returns **safe** or **unsafe**. These checks run in parallel with streaming and do not block the main LLM; if the classifier times out or errors, the system treats the speech as **safe** so a guard failure does not silence the interview.

Runtime behavior:

- **Hold buffer** — The first few streaming chunks are briefly withheld before text-to-speech. That window gives the classifier time to flag unsafe content before the candidate hears it.
- **When checks run** — On sentence boundaries (including awkward glued splits like `it.Could`), when the reply grows by a meaningful amount without a clean sentence break, and briefly at turn end so nothing is skipped while an earlier check is still running. There is a per-turn cap on how many checks may run.
- **If safe** — Held chunks are released and the reply continues to TTS as normal.
- **If unsafe** — Held text is discarded, the rest of that turn’s stream is stopped, and the agent speaks a safe replacement instead: preferably a short LLM rewrite of the unsafe fragment, or otherwise a neutral pivot phrase from configuration.

Observability:

- Langfuse records numbered `output_guard_1`…`output_guard_N` spans (with nested generations) under each `call_turn`, including the growing partial agent text for each check.

Disabled if the Langfuse prompt is missing or `OUTPUT_GUARD_ENABLED=false`. Env details: README.

Why it exists:

- Input guardrails catch bad *candidate* behavior; output validation catches bad *agent* behavior before it becomes audio — including on connector intros and handoff lines, not only inside question modules.

## 3. Events architecture

### 3.1 `run_filter` vs `cancel_filter`

The Line runner uses two filters:

- `run_filter`: which inbound events should start a new `process()` turn for the agent.
- `cancel_filter`: which inbound events should cancel an in-flight `process()` (without starting a new one).

This is critical for voice systems:

- The user can barge in while the agent is speaking or while an LLM stream is still running.
- Some inbound events are “replay/ledger” events and should not cancel an LLM stream mid-generation.

This project explicitly widens the run filter with a curated list (`_RUN_FILTER_WIDEN_CLASSES` in `main.py`) and avoids widening with events like `AgentTextSent` that might arrive during streaming.

### 3.2 Synthetic Events: Silence and Connector Auto-Handoff

Two special synthetic “user turn” markers are used (in `src/cartetia_silence.py`):

- `__CARTETIA_NO_USER_RESPONSE__`: injected when server silence nudge triggers.
- `__CARTETIA_CONNECTOR_AUTO_HANDOFF__`: used for connector auto-handoff after intro delivery.

These markers are:

- Inserted into both `event.content` and `event.history` in the exact shape expected by the SDK’s message builder (so LLM generation can proceed even when the last real message was assistant output).
- Never intended to be shown to the user; wrappers strip/interpret them.

## 4. Tools (loopback tool calls) — usage and arguments

This section expands on the [tools overview](#tools-overview) with arguments, memory keys, and outputs per tool.

### 4.1 `ask_followup`

Purpose:

- Generate or pick a follow-up question when the user’s answer needs probing (relevant but incomplete, vague, or missing rubric criteria). Not for silence, off-topic, injection, or guardrail classifications.

**Tool argument (from the question LLM):**

- `user_response`: the candidate’s last utterance.

**Build-time / config inputs** (`assemble_module_tools`):

- `followup_type`: `generative` or `from_list` (defaults to `from_list` when fixed follow-ups are configured).
- `fixed_followups`: predefined follow-up strings (list mode).
- `rubrics`: rubrics text for generative mode.
- `information_available_to_agent`: compiled module context block (FAQ, rubrics, etc.) passed into Langfuse tool prompts.

**Module memory used:**

- `followup_count`, `followup_count_max` (limits and handoff when exhausted).
- `followups_asked` (indices already used in list mode).
- `last_agent_text`, `module_description` (appended into `information_available_to_agent` for prompts).

**Provided to the tool LLM** (Langfuse `Tools/Generative_Followup` or `Tools/Selective_Followup`):

- `candidate_response` (from `user_response`).
- `information_available_to_agent` (including module description when present).
- `last_agent_text`.
- Generative only: `rubrics`.
- List mode only: `followup_options` (numbered unasked items).

**Outputs:**

- `Ask: "<text>"` — exact follow-up for the agent to speak.
- Or limit messages instructing immediate `next_question_*` / `next_section_*` handoff.

### 4.2 `ask_retry`

Purpose:

- Decide how to re-prompt the candidate when the response is insufficient, off-topic, injection-like, or silence. Also handles merged-connector interrupt redelivery.

**Tool arguments (from the question LLM):**

- `user_response`: the candidate’s last utterance.
- `classification`: guard/tool classification (e.g. silence, off_topic, injection).
- `retry_context`: `after_question` (default) or `during_connector` (first question with merged connector delivery only).

**Build-time inputs:**

- `information_available_to_agent`: module context for standard retries.
- `merged_connector_script` / module `merged_connector_delivery` for connector-phase retries.
- Langfuse prompts: `Tools/Retry_Tool` (standard), optional `Tools/Connector_Retry_Tool` (connector interrupt line).

**Module memory used:**

- `retry_count`, `retry_count_max`; `connector_retry_count`, `connector_retry_count_max` (connector phase).
- `merged_connector_delivery`, `first_question_body_without_connector`, `question_params`, `last_agent_text`, `module_description`.
- Retry reason breakdown counters (silence / off-topic / injection).

**Provided to the standard retry LLM** (`Tools/Retry_Tool`):

- `user_response`, `classification`.
- `information_available_to_agent` (plus `module_description` when set).
- `flow_structure` (from global memory, enriched with current section position and remaining sections).
- `last_agent_text`.

**Provided to the connector interrupt LLM** (`Tools/Connector_Retry_Tool`, when configured):

- `user_response`, `classification`, `last_agent_text`, `connector_intro_script`.
- From global memory: `flow_structure` (enriched), `company_context`, `agent_capabilities`, `candidate_intro_info`, `interview_transcript` (last 12k chars).

**Outputs:**

- Standard: generated retry line (or handoff instruction when limits hit).
- Connector phase: redelivery steps (optional `Speak this: "…"` prefix from connector retry LLM) without duplicating full connector script in the tool return.
- `compute_retry_result_and_acknowledgment` is also used by `GuardedLlmAgent` input guard paths (may return an acknowledgement string separately from the tool return).

### 4.3 Handoff tools (`next_question_*` / `next_section_*`)

Purpose:

- Advance the interview to the next question within a module or to the next flow node (section). Handoffs are function tools added at build time in `langfuse_factory`, not via `module_tools_wrappers.json`.

**Stable names** (`src/handoff_tool_names.py`):

- `next_question_<qid>` — next question in the current module.
- `next_section_<node_id>` — next node/section (connectors may be skipped per routing).

**Tool argument:**

- `acknowledgement`: short affirmation the model generates per system-prompt acknowledgement instructions (may be spoken, used for intro paraphrase, or both).

**Implementation** (`src/acknowledgement_agent_handoff.py`):

- Registers as `ToolType.HANDOFF` (same pattern as Line `agent_as_handoff`).
- On handoff: optionally runs **intro paraphrase** (LiteLLM + Langfuse) on the next question’s introduction using `acknowledgement`.
- Optionally yields `AgentSendText` for the acknowledgement (`speak_acknowledgement`; connectors often disable this).
- Optional `AgentUpdateCall` (voice/language) for per-question TTS overrides (e.g. role-play voices).
- Forwards `CallStarted` to the target agent; platform emits `AgentHandedOff`.

**Runtime side effects** (`GuardedLlmAgent`):

- Langfuse tool spans for handoff tools (includes target system prompt when available).
- MongoDB session snapshot via `update_session_state`.
- `AgentSendCustom` handoff metadata to the frontend (`node_id`, `question_id`, routing context).

### 4.4 `store_flow_routing`

Purpose:

- Persist a routing decision into global memory (`global_memory["flow_routing"]`) so branching can happen later.

Supports two branch modes:

- `int` mode: store integer branch codes.
- `str` mode: store normalized canonical tokens (with synonym matching), plus optional numeric indices.

Why it exists:

- Branch decisions are often made early (e.g., KO questions) but used later by dispatchers.
- Separating “decide and store” from “dispatch and route” keeps the flow deterministic.

### 4.5 `store_candidate_info`

Purpose:

- Save user-provided details (name, education, specialization, experience) into global memory so later prompts can personalize.

### 4.6 `check_user_speaking_duration`

Purpose:

- Used mostly in language modules to ensure the candidate spoke long enough (using duration computed by `DurationAwareAgent`).

### 4.7 Role-play tools

- **`ask_retry_role_play`**: Records a role-play **safety** retry (injection, jailbreak, or clearly out-of-scenario input). Updates `role_play_retry_count` / max and reason-breakdown counters only — **no tool-side LLM generation**. The agent stays in character and redirects naturally; the tool does not return a scripted line to read verbatim. When limits are hit, instructs handoff via `next_question_*` / `next_section_*`.
- **`report_role_play_goal`**: Analytics-only milestone reporting when a numbered scenario goal is first satisfied. Args: `goal_number` (1-based), `reason` (short log line). Dedupes via `_role_play_reported_goal_numbers` in module memory; returns empty string (not spoken to the candidate). Requires `role_play_goal_tool_description` and `scenario_id` at build time.

### 4.8 `accept_candidate_question`

Purpose:

- In **Q&A** modules (`q_and_a`), accept and count candidate questions about the role/process/company. Reuses `retry_count` / `retry_count_max` from module memory as the question budget.

Responsibilities:

- Increment accepted-question count when the candidate asks something answerable from FAQ/instructions.
- Return whether another question is allowed or the module must hand off (`next_section_*`).
- When the candidate has no more questions, the agent should call `next_section_*` directly without this tool.

## 5. Langfuse tracing and LLM usage

Tracing is centralized in `src/logging/langfuse_tracing.py`.

Trace model:

- **Session**: one session per call (`session_id`).
- **Trace**: one trace per user turn (“call_turn”).
- **Observations/spans**:
  - input guard classification span + nested generation
  - output guard classification spans (`output_guard_1`…`output_guard_N`) + nested generations per streaming check
  - tool spans (as_type="tool") and tool nested generations for LLM tools
  - agent_turn generation span (main LLM stream duration)
  - MongoDB spans for read/write/dump

Usage capture:

- `src/llm_usage_capture.py` patches the Line provider stream to:
  - keep the final LiteLLM chunk (where usage is reported when `include_usage=True`).
  - record stream duration (ms) to env.
  - make the “last response” available for later extraction.
- `wrappers/llm_usage_from_inner._agent_usage_from_inner(...)` extracts:
  - input/output tokens
  - cost (via LiteLLM `completion_cost` when available)
  - model, duration

LiteLLM call logging:

- `src/logging/litellm_call_log.py` monkeypatches `litellm.completion` and `litellm.acompletion` and logs:
  - start/end/cancel/error
  - sanitized kwargs summary (no prompt bodies or secrets)
  - stream lifecycle events (incomplete, cancelled) from the streaming wrapper

## 6. MongoDB session store

MongoDB persistence is implemented in `src/db/sessions.py` using `motor`.

Document model (per `user_id_project_id`):

- `session_id`: list of call IDs (append on resume segments).
- `project_config`: config snapshot for the user/project.
- `state`: list of state snapshots (one per segment; append first, then replace last as it updates).
- `created_at`, `updated_at`

Two persistence operations:

- `upsert_user_session(...)` at call start (new vs resume).
- `update_session_state(...)` during the interview to dump the latest snapshot.

State snapshot contents (produced from wrappers, primarily `GuardedLlmAgent`):

- `node_id`, `question_id`
- `global_memory`, `module_memory`
- `conv_history`: serialized event history (so resume can restore context)

Serialization helpers:

- `src/db/serialize.py` converts SDK events into JSON-safe dict structures and back.

Why MongoDB is part of the core architecture:

- The interview is long-running and must survive disconnects.
- Resume requires both “where we were in the graph” and “what conversational context existed.”

## 7. Frontend integration

The backend communicates to the frontend using `AgentSendCustom` messages. Key metadata “type” values include:

- `TakeButtonAcknowledgemt` (typo preserved in code): show a “Take” / acknowledgement UI element (sent by `PreSpeakGateAgent`).
- `agent_state`: `speaking`, `listening`, `thinking` updates (sent by `DurationAwareAgent`).
- `frontend_mode`: used by `RelevanceGatedAgent` to switch UI into form mode.
- `partial_relevance`: used by `RelevanceGatedAgent` to report batch classifications.
- Input echo: `_SessionTracingWrapper` echoes inbound event type (e.g., `call_started`, `call_ended`) to the frontend for observability.

Inbound from frontend:

- `UserCustomSent` with `metadata.type="TakeButtonAcknowledgementAck"` is required to release certain gated steps.

## 8. End-to-end walkthrough

This section provides a single narrative path through the system.

1. A call starts and the platform sends `CallStarted`.
2. `main.get_agent` selects a config and builds the root agent via `build_flow_agent_from_langfuse`.
3. Global wrappers are applied (outermost first): `_SessionTracingWrapper` → `SilenceNudgeAgent` → `OutputStreamGuardAgent` → `DurationAwareAgent` → flow chain.
4. The first connector(s) and/or first question are delivered:
   - Connector intros may be standalone connector agents or merged into the first question’s introduction.
5. The user speaks; `UserTurnEnded` arrives.
6. `DurationAwareAgent` computes speak duration and writes it to `env`.
7. The question chain reaches the current question’s `GuardedLlmAgent`:
   - It builds the cumulative user text and classifies it.
   - It updates memory and transcript.
   - If needed, it calls tools like `ask_retry` or `ask_followup`.
8. The inner `LlmAgent` streams `AgentSendText`; `OutputStreamGuardAgent` may hold, classify, and cut unsafe speech (safe rewrite or pivot) before TTS. Usage capture records main-LLM usage and duration.
9. When the agent is done speaking, `AgentTurnEnded` arrives.
10. If silence follows, `SilenceNudgeAgent` may inject a synthetic silence event so the module LLM can decide how to re-prompt.
11. When the model is satisfied, it calls the appropriate handoff tool:
   - `next_question_<qid>` or `next_section_<nid>`
   - The acknowledgement handoff may paraphrase the next question intro and/or gate it behind a frontend acknowledgement.
12. Periodically (and especially around handoff boundaries), MongoDB state is dumped so a disconnect can be resumed.
13. On `CallEnded`, Langfuse traces are finalized and flushed *before* yielding the final custom event, ensuring observability is not lost on disconnect.

