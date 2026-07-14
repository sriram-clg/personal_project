# Interview Orchestrator — High-Level Context

This document explains what this repository builds, how an interview is structured, and why almost nothing is hardcoded. It is written for another LLM that needs to reason about the system without diving into implementation details.

---

## What this system is for

This is a **voice interview orchestrator** for structured candidate assessments.

A single deployment can run many different interviews — hiring screens, knock-out questions, behavioural probes, language checks, role-play scenarios, candidate Q&A, form assistance, and closing sections — all driven by **configuration**, not by code changes.

The orchestrator’s job is to:

1. Take a **flow blueprint** (graph of sections and questions).
2. Compile it into a **chain of conversational agents** before or at call start.
3. Run a **real-time voice conversation** where each question is handled by a dedicated agent with the right tools, limits, and guardrails.
4. Advance through the interview deterministically via **handoffs**, while letting the LLM handle natural dialogue within each step.

Think of it as: **config defines the interview script and rules; code defines the execution engine.**

---

## Core idea: config in, agent graph out

Nothing about a specific interview — which questions exist, what module type they use, retry limits, follow-up policy, rubrics, company context, branching — is baked into application logic.

At build time the system:

- Loads a **flow config** (JSON graph).
- Resolves **module behavior** (which tools and wrappers apply per module type).
- Fetches and compiles **prompt templates** with variables from config and memory.
- Wires **one LLM agent per question**, linked by handoff tools, plus connector and branch agents where needed.

At runtime the system only executes that graph: events flow through wrappers → current question agent → tools update memory and may trigger handoffs.

---

## Interview structure: flow graph

An interview is a **directed graph**:

| Graph element | Role |
| --- | --- |
| **Module node** | A section with one or more questions (e.g. ice-breaking, behavioural, role-play). |
| **Connector node** | A spoken transition between sections (welcome, section intro, closing). |
| **Edge** | Links nodes in sequence; edges can carry branch labels for conditional routing. |
| **Question** | The atomic unit of conversation — each gets its own agent, prompt, control policy, and tool set. |

Typical shape:

```
start → connector (welcome) → module (questions in order) → connector (closing) → end
                                      ↓
                              branch node (optional)
                              routes to one child path
```

Within a **module**, questions form a **linear agent chain**: the LLM advances by calling handoff tools (`next_question_*`, `next_section_*`) after the current question is satisfactorily answered.

**Branching** is decoupled: an early question may record a routing decision in shared memory; a later branch node reads that decision and forwards all subsequent events to the chosen path. The decision and the dispatch happen at different times — this avoids timing bugs in voice flows.

---

## Module types: different agents for different interview modes

Each module node has a **module type** (e.g. `ice_breaking`, `knock_out`, `behavioural`, `language`, `role_play`, `q_and_a`, `form_assist`). The module type determines:

- Which **tools** the question LLM can call.
- Which **wrapper stack** wraps the question agent.
- How **input guardrails** and retries behave.

Module behavior is declared in `tools/module_tools_wrappers.json`, keyed by module id (config can override `module_type` via `config.module_id`).

| Module type | Typical purpose | Tools available |
| --- | --- | --- |
| `ice_breaking` | Warm-up, capture candidate profile | `ask_followup`, `ask_retry`, `store_candidate_info` |
| `knock_out` | Must-pass screening questions | `ask_followup`, `ask_retry` |
| `behavioural` | STAR-style competency questions | `ask_followup`, `ask_retry` |
| `language` | Spoken language assessment | `ask_followup`, `ask_retry`, `check_user_speaking_duration` |
| `role_play` | In-character scenario simulation | `ask_retry_role_play`, `report_role_play_goal` |
| `q_and_a` | Candidate asks the interviewer | `accept_candidate_question` |
| `company_introduction`, `section_introduction`, `interview_conclusion` | Scripted delivery, no loopback tools | (handoff only) |
| `form_assist` | Help candidate fill a form via voice | (no loopback tools; uses relevance gating wrapper) |

**Handoff tools** (`next_question_*`, `next_section_*`, `end_call`) are attached automatically per question by the factory — they are not listed in the module tools JSON.

---

## Per-question agent anatomy

Every question agent is roughly:

```
[Optional wrappers: RelevanceGatedAgent →] GuardedLlmAgent → LlmAgent (platform)
```

- **LlmAgent**: the conversational model with a compiled system prompt, question content, rubrics, and callable tools.
- **GuardedLlmAgent**: intercepts each user turn, runs an input classifier (on-topic / off-topic / injection), updates memory and transcript, enforces retry/follow-up limits, and may inject retry speech without relying on the main model to comply.
- **RelevanceGatedAgent** (form assist only): buffers partial speech-to-text and only forwards relevant utterances to the inner agent.

Session-level wrappers sit outside the whole flow: silence nudging, speaking-duration tracking, and tracing.

---

## Dynamic configuration: what comes from config

### Flow config (per interview / per company)

Loaded from call metadata, an API upload, or a fallback file. Defines:

- `company_context` — company name, role, job description, location.
- `agent_capabilities` — interviewer persona, supported languages.
- `nodes` — each module or connector with its questions and delivery text.
- `edges` — graph topology and branch labels.
- Per-question `content` — question text, user prompt, expected answer, persona/data/goals (role-play), frontend instructions.
- Per-question `control` — criticality, retry policy (`max_retries`, retry prompt), follow-up policy (`type`, `follow_up_list`, `max_followups`, `boundary_prompt`), time constraints, `flag_wait` (UI pacing), rubrics.

### Module registry (per module type, shared across flows)

`tools/module_tools_wrappers.json`:

- `module_tools` — which loopback tools each module type gets.
- `module_wrappers` — wrapper stack per module type (outermost first).
- `paraphrasing` — which modules paraphrase the next question intro on handoff.

### Prompt templates (external, versioned)

System prompts, guard classifiers, tool prompts (follow-up generation, retry re-phrasing), connector delivery, and acknowledgement instructions are **templates** compiled at build time with variables from config and runtime memory. Changing interview wording or guard behavior does not require code changes.

### Environment overrides

Some operational knobs (models, timeouts, optional JSON path overrides) come from environment variables, but **interview structure and behavior** remain config-driven.

---

## Tools: the control surface the LLM must use correctly

Tools are **loopback functions** the question LLM invokes during a turn. They mutate memory, may call a **secondary LLM** (for generative follow-ups/retries), and return instructions for what to say or whether to hand off.

These are the most important tools to understand when reviewing or extending the system:

### `ask_followup`

Used when the candidate’s answer is incomplete but on-topic.

- Reads follow-up policy from question `control.followup` in config (`type`: generative vs fixed list, `max_followups`, `boundary_prompt`, `follow_up_list`).
- May run a small LLM to generate a probe, or pick from a configured list.
- Enforces `followup_count` against `followup_count_max`; when exhausted, instructs handoff instead of another probe.

### `ask_retry`

Used when the candidate is silent, off-topic, injecting prompts, or gave an insufficient answer.

- Takes `classification` and `retry_context` (`after_question` vs `during_connector` for merged connector intros).
- May run a retry LLM with full flow context (section position, transcript, question params).
- Enforces `retry_count` against `retry_count_max` from config `control.retry_policy`.
- Also invoked **directly by the input guard wrapper** on guard classifications — not only when the main LLM explicitly calls the tool.

### `ask_retry_role_play`

Role-play variant: increments a safety retry counter only (no retry LLM). Keeps the agent in character. When limits are hit, returns handoff guidance.

### `report_role_play_goal`

Side-effect tool for role-play goal milestones (analytics, not spoken to the candidate).

### `accept_candidate_question`

Q&A module: accepts and counts candidate questions against a budget.

### `check_user_speaking_duration`

Language module: compares measured speak time (from session wrapper) against configured minimum duration.

### `store_candidate_info` / `store_flow_routing`

Persist structured data to **global memory** — candidate profile fields and branch routing decisions.

### Handoff tools (factory-generated)

- `next_question_<id>` — advance within the module.
- `next_section_<node_id>` — advance to the next graph node.
- Require an `acknowledgement` string; may trigger intro paraphrase and UI gate before the next question speaks.

**When reviewing LLM behavior or writing evals, always check whether the agent called the right tool, respected counters, and handed off at the right time.**

---

## Memory: two scopes

| Scope | Lifetime | Examples |
| --- | --- | --- |
| **Global memory** | Entire call | company context, transcript, candidate profile, `flow_routing`, current node/question ids, flow structure summary |
| **Module memory** | Per question agent | retry/follow-up counts, follow-ups already asked, question params, last agent text, speaking duration, role-play retry count |

Counters in module memory are the **source of truth** for limits. Wrappers and tools increment them; the main LLM cannot bypass them by ignoring instructions.

---

## Build time vs runtime

| Phase | What happens |
| --- | --- |
| **Build** | Resolve config → prefetch prompts → build agent graph → attach tools and wrappers per module → optionally restore prior session state |
| **Runtime** | Voice platform sends events (user spoke, agent spoke, call started/ended) → wrappers process → current agent runs → tools/handoffs update state → agent speaks or transfers control |

Synthetic user turns (e.g. silence markers, connector auto-handoff) are injected so the LLM can act when there is no real candidate utterance. Wrappers interpret these; they are not shown to the candidate.

---

## Control philosophy

The system uses a **layered control model**:

1. **Config** — defines structure, limits, and content.
2. **Wrappers** — enforce policy on every event (guards, silence, duration, relevance, UI pacing).
3. **Tools** — give the LLM explicit, countable actions (follow up, retry, store, hand off).
4. **Main LLM** — natural dialogue within the bounds set above.

The main model is not trusted to self-enforce retries, follow-up caps, or routing. Wrappers and tools make those guarantees.

---

## What to verify when working on this codebase

- **Config coverage**: Does the flow JSON define all questions, controls, and branch edges needed for the scenario?
- **Module mapping**: Does each node’s `module_type` (or `config.module_id`) match the intended entry in `module_tools_wrappers.json`?
- **Tool usage in traces**: For a given turn, did the agent call `ask_followup` vs `ask_retry` vs handoff? Were counters respected?
- **Guard path**: Did off-topic or silent input go through the guard → retry pipeline, not straight to handoff?
- **Branching**: Was `store_flow_routing` written before the branch node, and did `BranchDispatchAgent` pick the correct child?
- **Role-play**: Are goal reports and role-play retries using the role-play-specific tools, not standard retry?
- **Merged connectors**: Does retry context distinguish `during_connector` vs `after_question` on the first question of a module?

---

## Repository map (orientation only)

| Area | Purpose |
| --- | --- |
| `main.py` | Call entry, config resolution, session wrappers |
| `src/langfuse_factory.py` | Builds the full agent graph from config |
| `src/config/` | Flow config types and loader |
| `tools/` | Loopback tool implementations (`ask_followup`, `ask_retry`, …) |
| `tools/module_tools_wrappers.json` | Module → tools/wrappers registry |
| `tools/tools_wrapper_config.py` | Wires tools and wrappers onto question agents |
| `wrappers/` | GuardedLlmAgent, silence, duration, branch dispatch, relevance gate, pre-speak gate |
| `agents/` | Connector agent, input guard classifier |
| `company_configs/` | Example flow configs for local/dev |
| `prompts/` | Prompt name registry and variable compilation helpers |

---

## Summary

This repo implements a **config-driven voice interview engine**: a flow graph becomes a chain of specialized per-question agents, each with module-specific tools and wrappers. Follow-ups, retries, routing, and handoffs are explicit tool calls backed by counters and wrapper enforcement — not prompt-only suggestions. The design goal is one runtime that can run arbitrarily many assessment designs by swapping configuration and prompt templates, without changing orchestration code.
