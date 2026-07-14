# Nextgen Assessment Orchestrator — General Architecture

This document describes the **system design** of the Nextgen Assessment Orchestrator: how a configurable interview flow becomes a runnable agent chain, and how runtime behavior is controlled through wrappers, tools, and memory. It is intentionally **platform- and vendor-neutral** where possible.

For Cartesia/Line SDK specifics (event types, pre-call TTS/STT, call metadata), see [`Architecture_doc.md`](Architecture_doc.md). For per-wrapper event flow, see [`Wrappers_and_Event_Flow.md`](Wrappers_and_Event_Flow.md).

---

## 1. What this system does

The orchestrator runs **structured voice (or voice-like) interviews** defined as a **directed flow graph**:

- **Nodes** are sections: question modules, connectors (transitions), or branch points.
- **Edges** link nodes in sequence or with conditions.
- Each **question** is a dedicated conversational agent with its own prompt, tools, limits, and optional wrapper stack.
- **Control** is layered: LLM generation for natural dialogue, plus deterministic wrappers and tools for guardrails, counters, routing, and handoffs.

The voice runtime (today: Cartesia Line SDK `VoiceAgentApp`) delivers **typed events** (user spoke, agent spoke, call started/ended) to a root `process(env, event)` agent. The orchestrator responds with **output events** (speak text, custom UI metadata, handoff, metrics).

---

## 2. Two phases: build time and runtime

| Phase | When | What happens |
| --- | --- | --- |
| **Build** | Before or at call start | Load flow config → prefetch prompts → build agent graph (connectors, questions, branch dispatchers) → attach tools and wrappers → optionally restore resume state |
| **Runtime** | Each turn during the call | Events flow outer wrappers → flow graph → per-question wrappers → inner `LlmAgent` → tools and handoffs update memory and tracing |

**Entry points**

| Concern | Primary module |
| --- | --- |
| Call entry, session wrappers | `main.py` (`get_agent`, `pre_call_handler`) |
| Graph build | `src/langfuse_factory.py` (`build_flow_agent_from_langfuse`) |
| Tool/wrapper registry | `tools/tools_wrapper_config.py`, `tools/module_tools_wrappers.json` |
| Config load | `src/config/` |

---

## 3. Core concepts

| Term | Meaning |
| --- | --- |
| **Flow graph** | JSON blueprint: nodes (modules, connectors), edges, questions, rubrics, control flags |
| **Agent** | Object implementing `process(env, event)`; yields output events. A **question agent** is typically a platform `LlmAgent` with system prompt, introduction, and tools |
| **Agent chain** | Question agents in a module linked by **handoff tools** (`next_question_*`, `next_section_*`). The graph may also include connector agents and branch dispatchers |
| **Wrapper** | Agent that wraps an inner agent, intercepting events and outputs. Wrappers **stack** (outer → inner). Used for guardrails, silence, duration, UI gates, branching |
| **Tool** | Callable the question LLM can invoke (**loopback tools**): update memory, call a secondary LLM, or advance the flow via handoff |
| **Global memory** | Call-wide dict: company context, transcript, routing decisions, candidate profile |
| **Module memory** | Per-question dict: retry/follow-up counters, question params, last utterances |
| **Handoff** | Transfer control to the next question or next graph node; may paraphrase the next intro and gate on frontend acknowledgement |

---

## 4. Flow graph model

```
                    ┌─────────────┐
                    │  start_node │
                    └──────┬──────┘
                           │
         ┌─────────────────┼─────────────────┐
         ▼                 ▼                 ▼
   ┌───────────┐    ┌────────────┐    ┌──────────────┐
   │ Connector │    │   Module   │    │ Branch node  │
   │  (intro)  │    │ (questions)│    │ (multi-edge) │
   └─────┬─────┘    └─────┬──────┘    └──────┬───────┘
         │                │                   │
         │                │         ┌─────────┴─────────┐
         │                │         ▼                   ▼
         └────────────────┴──►  next node(s)  ◄── routing memory
```

- **Module node**: one or more questions; each question → one wrapped `LlmAgent` in a **linear chain** within the module.
- **Connector node**: speaks a bridge script, then hands off (standalone `AutoHandoffConnectorAgent`, or text **merged** into the first question of the next module).
- **Branch node**: multiple outgoing edges; `BranchDispatchAgent` picks one child from `global_memory["flow_routing"]` (sticky for the rest of the call segment).

Routing is **decoupled**: an early question may call `store_flow_routing`; a later branch node reads it. That supports “decide now, route later” without timing bugs.

---

## 5. Agent chain architecture

### 5.1 Linear chain (default)

Within a module, agents are wired so the LLM advances by calling handoff tools:

| Handoff tool pattern | Advances to |
| --- | --- |
| `next_question_<question_id>` | Next question in the same module |
| `next_section_<node_id>` | Next flow node (may skip connectors per topology helpers) |

Handoffs are built in `src/langfuse_factory.py` via `src/acknowledgement_agent_handoff.py`:

- Require an `acknowledgement` string from the model.
- Optionally **paraphrase** the next question intro (modules listed under `paraphrasing` in JSON).
- Optionally speak acknowledgement, update TTS voice (`AgentUpdateCall`), forward `CallStarted` to the target agent.

### 5.2 Connectors

| Pattern | Behavior |
| --- | --- |
| **Standalone connector** | `AutoHandoffConnectorAgent` speaks intro, may auto-handoff after delivery |
| **Merged connector** | Consecutive connector scripts above a module are merged into the **first question’s** introduction; retry logic can treat “interrupt during connector” separately |

### 5.3 Branching

When a node has multiple outgoing edges:

1. `order_branch_edges` sorts edges deterministically.
2. `store_flow_routing` (on an earlier question) writes `global_memory["flow_routing"]`.
3. `BranchDispatchAgent` resolves the matching child once and forwards all later events to that child only.

### 5.4 Hybrid orchestration

- **Most flows**: effectively a **linear chain** of pre-linked agents.
- **Branching flows**: **orchestrator-style** dispatch at branch nodes, with routing state stored in global memory.

---

## 6. Wrapper layers (control plane)

Wrappers implement **policy outside the main LLM prompt** so behavior holds even when the model ignores instructions.

### 6.1 Layer diagram (outer → inner)

```
Platform events
       │
       ▼
┌──────────────────────────────────────────────────────────┐
│ SESSION (main.get_agent)                                  │
│   _SessionTracingWrapper                                  │
│   → SilenceNudgeAgent                                     │
│   → DurationAwareAgent                                    │
└───────────────────────────┬──────────────────────────────┘
                            ▼
┌──────────────────────────────────────────────────────────┐
│ GRAPH (langfuse_factory)                                  │
│   BranchDispatchAgent (if multi-edge)                       │
│   AutoHandoffConnectorAgent (connector nodes)             │
└───────────────────────────┬──────────────────────────────┘
                            ▼
┌──────────────────────────────────────────────────────────┐
│ PER QUESTION (module_wrappers in JSON)                    │
│   RelevanceGatedAgent (form_assist only, optional)       │
│   → GuardedLlmAgent (default)                             │
│   → LlmAgent (platform question agent)                    │
└───────────────────────────┬──────────────────────────────┘
                            ▼
┌──────────────────────────────────────────────────────────┐
│ HANDOFF BOUNDARY (when control.flag_wait)                 │
│   PreSpeakGateAgent on handoff target                     │
└──────────────────────────────────────────────────────────┘
```

### 6.2 Wrapper responsibilities (summary)

| Wrapper | Scope | Role |
| --- | --- | --- |
| `_SessionTracingWrapper` | Session | Env/session IDs, Langfuse flush on call end, frontend event echo, history sanitization |
| `SilenceNudgeAgent` | Session | After agent finishes speaking and user stays quiet, inject synthetic user turn so the **module LLM** can call `ask_retry` (or fallback nudge text) |
| `DurationAwareAgent` | Session | Measure user speak duration → `env` for guards and `check_user_speaking_duration` |
| `BranchDispatchAgent` | Graph | Route to one branch child using `flow_routing` |
| `AutoHandoffConnectorAgent` | Connector | Speak connector intro, hand off to next section |
| `GuardedLlmAgent` | Question | **Input guardrails**, memory/transcript updates, tool tracing, MongoDB resume snapshots |
| `RelevanceGatedAgent` | Question (form assist) | Buffer partial transcripts; only forward **relevant** batches to inner agent |
| `PreSpeakGateAgent` | Handoff target | Wait for frontend “Take” acknowledgement (`UserCustomSent`) before/after first speak |

### 6.3 GuardedLlmAgent — central runtime orchestrator

`GuardedLlmAgent` wraps the question `LlmAgent` and is the main **input control** layer:

1. **Input guarding** (separate classifier LLM, `agents/input_guard.py`): off-topic, prompt injection, silence markers, content-policy errors.
2. **Memory**: update global/module memory, append `interview_transcript`, track `last_agent_text` / last user utterance.
3. **Tools**: Langfuse spans for every tool call; nested generations for LLM-backed tools (`ask_followup`, `ask_retry`).
4. **Persistence**: snapshot `node_id`, `question_id`, memories, serialized `conv_history` → MongoDB for resume.

Guard logic lives in a **wrapper** (not only in the system prompt) so enforcement is event-driven and independent of model compliance.

---

## 7. Tools (LLM-callable actions)

Tools are **loopback**: they run in-process, mutate memory, may call a **secondary LLM** (follow-up/retry), and return instructions for the main agent to speak or hand off.

Configured per module in `tools/module_tools_wrappers.json` (`module_tools`). **Handoff tools are not listed there**; the factory appends them per question.

### 7.1 Tool catalog

| Tool name | Module assignment (typical) | Purpose |
| --- | --- | --- |
| `ask_followup` | ice_breaking, knock_out, behavioural, language | Probe incomplete answers (generative or pick from list); enforces `followup_count_max` |
| `ask_retry` | ice_breaking, knock_out, behavioural, language | Re-prompt for silence, off-topic, injection, insufficient answer; connector-interrupt path on merged intro |
| `ask_retry_role_play` | role_play | Safety retry counter only (no tool LLM); agent stays in character |
| `report_role_play_goal` | role_play | Analytics milestone when a scenario goal is met (not spoken) |
| `accept_candidate_question` | q_and_a | Accept/count candidate questions; budget via retry counters |
| `check_user_speaking_duration` | language | Enforce minimum speak time using duration from `DurationAwareAgent` |
| `store_candidate_info` | ice_breaking | Persist name, education, specialization, experience → global memory |
| `store_flow_routing` | (auto when question has `memory_key`) | Write branch choice → `global_memory["flow_routing"]` |
| `end_call` | connectors / some modules | Terminate call (platform SDK) |
| `next_question_<qid>` | *(factory)* | Handoff to next question in module |
| `next_section_<node_id>` | *(factory)* | Handoff to next flow node |

### 7.2 Tool arguments (LLM-facing)

| Tool | Key arguments |
| --- | --- |
| `ask_followup` | `user_response` |
| `ask_retry` | `user_response`, `classification`, `retry_context` (`after_question` \| `during_connector`) |
| `ask_retry_role_play` | (classification-driven; increments counters, may instruct handoff) |
| `report_role_play_goal` | `goal_number`, `reason` |
| `accept_candidate_question` | (candidate question text per tool schema) |
| `check_user_speaking_duration` | (reads module memory / env duration) |
| `store_candidate_info` | profile fields per tool schema |
| `store_flow_routing` | routing value (int or normalized string per branch mode) |
| `next_question_*` / `next_section_*` | `acknowledgement` |

### 7.3 What tools return

- **Speak instructions**: e.g. `Ask: "…"` for follow-ups/retries.
- **Handoff instructions**: when limits exhausted — instruct model to call `next_question_*` or `next_section_*`.
- **Empty / side-effect only**: e.g. `report_role_play_goal`, successful `store_*` tools.

`ask_retry` also exposes `compute_retry_result_and_acknowledgment` used directly by `GuardedLlmAgent` on guard classifications (not only via explicit tool calls).

---

## 8. Memory model

### 8.1 Global memory (`src/memory.py`)

Shared for the entire call. Notable keys:

| Key | Use |
| --- | --- |
| `company_context`, `agent_capabilities` | Static interview context |
| `candidate_intro_info` | Updated via `store_candidate_info` |
| `flow_structure` | Natural-language map of sections (retry tool context) |
| `flow_routing` | Branch decisions (`store_flow_routing`) |
| `interview_transcript` | Cumulative agent/user lines |
| `current_node_id`, `current_question_id` | Position (set by guard each turn) |

### 8.2 Module memory

Fresh per question agent. Notable keys:

| Key | Use |
| --- | --- |
| `followup_count`, `followup_count_max`, `followups_asked` | Follow-up limits and list deduping |
| `retry_count`, `retry_count_max` | Standard retries |
| `connector_retry_count`, `merged_connector_delivery` | Merged-connector interrupt handling |
| `role_play_retry_count` | Role-play safety retries |
| `retry_reason_*_count` | Observability by classification |
| `question_params`, `module_description` | Tool/guard context |
| `last_agent_text`, `last_user_speak_duration_sec` | Per-turn tool/guard inputs |

---

## 9. Runtime event model (abstract)

**Inbound** (platform → agent): call lifecycle, user turn start/end, partial/final user text, tool called/returned, custom client events (e.g. UI acknowledgement).

**Outbound** (agent → platform): agent text (TTS), custom metadata to frontend, call/voice updates, handoff completion, metrics.

**Synthetic user turns** (`src/cartetia_silence.py`): special marker strings (e.g. no user response, connector auto-handoff) injected into `event.content` and `event.history` so the LLM can run after assistant-only history. Wrappers interpret these; they are not shown to the candidate.

**Run vs cancel filters** (`main.py`): which inbound events start a new `process()` turn vs cancel in-flight work — important for barge-in without killing an active LLM stream on replay events.

---

## 10. Build pipeline (config → runnable agent)

1. **Resolve config**: call metadata → API-loaded config → default file (`main.get_agent`).
2. **Resume** (optional): load MongoDB snapshot → trim config to resumed node/question → restore `conv_history` on all agents.
3. **`build_flow_agent_from_langfuse`**:
   - Load flow via `load_company_config`.
   - `prefetch_runtime_llm_prompts()` — guard, tool, connector, delivery prompts (Langfuse).
   - `make_global_memory` + per-question `make_module_memory`.
   - For each module question: compile system prompt, attach `assemble_module_tools`, `wrap_module_question_agent`.
   - Link handoff tools; build connectors and `BranchDispatchAgent` where needed.
   - Apply `PreSpeakGateAgent` when `control.flag_wait`.
4. **Session wrappers** in `main.get_agent`: `DurationAwareAgent` → `SilenceNudgeAgent` → `_SessionTracingWrapper`.

Prompt compilation uses Langfuse templates with variables from company config and memory (`prompts/`, `src/langfuse_factory.py`).

---

## 11. Cross-cutting features

| Feature | Mechanism |
| --- | --- |
| **Input guardrails** | `GuardedLlmAgent` + `agents/input_guard.py`; drives `ask_retry` / limits |
| **Output safety (provider)** | LiteLLM content-policy handling in guard; may force handoff when retries exhausted |
| **Silence handling** | `SilenceNudgeAgent` → synthetic user turn → module LLM + `ask_retry` |
| **Speaking duration** | `DurationAwareAgent` + `check_user_speaking_duration` (language modules) |
| **Form assist** | `RelevanceGatedAgent` filters partial STT; frontend `frontend_mode` / `partial_relevance` custom events |
| **UI pacing** | `PreSpeakGateAgent` + frontend `TakeButtonAcknowledgement` |
| **Branching** | `store_flow_routing` + `BranchDispatchAgent` |
| **Resume** | MongoDB `state` snapshots from `GuardedLlmAgent`; config trim + history restore |
| **Observability** | Langfuse traces (`src/logging/langfuse_tracing.py`), LiteLLM call logging, token/cost capture (`src/llm_usage_capture.py`) |
| **Frontend sync** | `AgentSendCustom` — agent state, handoff metadata, form mode, input echo |

---

## 12. Module types (tools and wrappers)

From `tools/module_tools_wrappers.json`:

| Module id | Tools | Wrappers (outer → inner) |
| --- | --- | --- |
| `ice_breaking` | followup, retry, store_candidate_info | GuardedLlmAgent |
| `knock_out` | followup, retry | GuardedLlmAgent |
| `behavioural` | followup, retry | GuardedLlmAgent |
| `language` | followup, check_user_speaking_duration, retry | GuardedLlmAgent |
| `role_play` | ask_retry_role_play, report_role_play_goal | GuardedLlmAgent |
| `q_and_a` | accept_candidate_question | GuardedLlmAgent |
| `company_introduction`, `section_introduction`, `interview_conclusion` | (none) | GuardedLlmAgent |
| `form_assist` | (none) | RelevanceGatedAgent → GuardedLlmAgent |

Intro **paraphrase on handoff**: `ice_breaking`, `knock_out` (JSON `paraphrasing` list).

---

## 13. Repository map (where to look)

| Area | Location |
| --- | --- |
| App entry, session wrappers | `main.py` |
| Flow build | `src/langfuse_factory.py` |
| Handoffs | `src/acknowledgement_agent_handoff.py`, `src/handoff_tool_names.py` |
| Connectors | `agents/connector_agent.py` |
| Input / relevance guards | `agents/input_guard.py`, `agents/relevance_guard.py` |
| Wrappers | `wrappers/` |
| Tools | `tools/*.py`, `tools/module_tools_wrappers.json` |
| Memory | `src/memory.py` |
| Flow topology / branch order | `src/flow/` |
| Session DB | `src/db/sessions.py`, `src/db/serialize.py` |
| Tracing | `src/logging/langfuse_tracing.py` |
| Prompts | `prompts/langfuse_prompts.py` |
| Frontend contract | `docs/FRONTEND_AGENT_SEND_CUSTOM.md` |

---

## 14. End-to-end turn (simplified)

1. User finishes speaking → `UserTurnEnded`.
2. Session wrappers update duration, tracing, silence timers.
3. Event reaches current question’s `GuardedLlmAgent` → input guard → memory/transcript update.
4. Inner `LlmAgent` may call tools (`ask_retry`, `ask_followup`, …) or stream reply text.
5. Agent turn ends; silence wrapper may schedule a synthetic silence turn.
6. Model calls `next_question_*` or `next_section_*` → acknowledgement handoff, optional paraphrase/gate → next agent `CallStarted`.
7. Snapshots written to MongoDB around handoffs for resume.
8. On call end, tracing finalizes before last outbound events.

---

## 15. Related documentation

| Document | Focus |
| --- | --- |
| [`Architecture_doc.md`](Architecture_doc.md) | Deep dive including Cartesia/Line SDK, pre-call audio, tool argument details |
| [`Wrappers_and_Event_Flow.md`](Wrappers_and_Event_Flow.md) | Per-wrapper event direction and stack for a single turn |
| [`Presentation_Architecture_Overview.md`](Presentation_Architecture_Overview.md) | Narrative / mental-model walkthrough |
| [`FRONTEND_AGENT_SEND_CUSTOM.md`](FRONTEND_AGENT_SEND_CUSTOM.md) | Frontend custom message types |
| [`README.md`](../README.md) | Setup, env vars, operational notes |
