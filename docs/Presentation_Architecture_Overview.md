# Nextgen Cartetia — Architecture Mental Model

> A walkthrough of how the system is designed, why decisions were made, and how everything fits together.

---

## 1. Choice of Agent Architecture: Orchestrator vs Linear Chain

One of the first design questions for any multi-step AI system is: **who is in charge?**

### Linear Chain
In a linear chain, agents are arranged in a fixed sequence — Agent A finishes, passes control to Agent B, which passes to Agent C, and so on. Every interview follows the same path.

### Orchestrator
In an orchestrator model, a central coordinator decides at runtime which agent to activate next, based on decisions made during the conversation.

### What Cartetia Uses: Both, Depending on the Flow

Cartetia is built with a **flow graph** — a structure that looks like a map of the interview, where each node is a question or a section, and edges connect them in sequence or through conditional branches.

- For **most interviews**, it is effectively a linear chain: one question follows the next in order, and handoffs are pre-determined.
- For **branching interviews**, an orchestrator-style dispatcher steps in. When an early question captures a routing decision (like a candidate's specialization or a KO answer), a dispatcher reads that decision and routes control to the correct branch of the interview — at the right moment, not necessarily immediately.

This hybrid approach gives us the **predictability of a chain** for straightforward flows and the **flexibility of an orchestrator** when interviews need to diverge based on candidate responses. The routing decision and the routing execution are cleanly separated — the decision can be made early, stored, and acted on later, which prevents timing issues.

---

## 2. Config Graph + Flow Forge

### The Config Graph

The entire structure of an interview — every question, every section, every branch — is defined in a **config graph** before the call begins. Think of it as a blueprint:

- Each **node** represents a section or a standalone question grouping.
- Each **edge** connects one node to the next, either unconditionally (a simple sequence) or conditionally (a branch that activates based on something said earlier in the interview).
- Some nodes are **connectors** — transitional agents that speak a bridging phrase to move naturally between sections without asking a question.
- Some nodes are **question modules** — the actual interview agents.

The graph is directional and acyclic: the interview always moves forward.

### Flow Forge

Flow Forge Context and UI

---

## 3. The Atomic Unit of Conversation: A Single Node

Every question in the interview is handled by a dedicated **node** — a self-contained conversational unit. Understanding what lives inside a single node is key to understanding how Cartetia controls the conversation.

### What a Node Contains

```
┌─────────────────────────────────────────────────────────────┐
│                        Single Node                          │
│                                                             │
│  ┌──────────────────┐   ┌──────────────────────────────┐    │
│  │  System Prompt   │   │       Available Tools        │    │
│  │                  │   │                              │    │
│  │ • Role & persona │   │ • Ask Follow-up              │    │
│  │ • Question text  │   │ • Ask Retry                  │    │
│  │ • Rubrics        │   │ • Store Routing Decision     │    │
│  │ • Instructions   │   │ • Store Candidate Info       │    │
│  └──────────────────┘   │ • Check Speaking Duration    │    │
│                         │ • Move to Next Question/Sec  │    │
│  ┌──────────────────┐   └──────────────────────────────┘    │
│  │     Memory       │                                       │
│  │                  │                                       │
│  │ Global (G):      │                                       │
│  │ • Company context│                                       │
│  │ • Full transcript│                                       │
│  │ • Routing state  │                                       │
│  │ • Candidate Info │                                       │
│  │                  │                                       │
│  │ Module (M):      │                                       │
│  │ • Retry counter  │                                       │
│  │ • Follow-up ctr  │                                       │
│  │ • Question params│                                       │
│  └──────────────────┘                                       │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

### System Prompt
Each node has its own system prompt — the set of instructions that defines the agent's identity, its question, evaluation rubrics, and behavioral rules for that specific turn. It is not a generic prompt; it is compiled specifically for that question and that candidate context.

### Available Tools
Tools are the agent's action vocabulary. Instead of just speaking, the agent can **call a tool** to perform a structured action. This is how deterministic control is introduced into what would otherwise be a purely generative system. The agent can:
- Ask for more depth from the candidate (follow-up)
- Re-prompt if the answer was off-topic or insufficient (retry)
- Decide to route the interview to a specific branch
- Capture candidate profile details (name, experience, specialization)
- Move on to the next question or section

### Available Memory: Global (G) + Module (M) + Candidate Info

Memory is split into two levels intentionally:

**Global memory** is shared across the entire call. It holds things every part of the interview might need: the company's context, the running interview transcript, the candidate's profile information, and any routing decisions that have been made. When the candidate tells the agent their specialization, that goes into global memory so a question three sections later can reference it naturally.

**Module memory** is local to the current node. It holds counters (how many retries have happened, how many follow-ups have been asked), the current question's parameters, and the last things the agent and candidate said. It resets when the node hands off to the next.

This separation ensures that **call-wide state is shared** where needed, while **question-local state stays isolated** and cannot "bleed" across questions.

---

## 4. Defining Control: Guardrails + Input Validation + Output Validation + Counters

### The Core Challenge

In a voice AI interview, the candidate is a real person who might go off-topic, ask the agent to ignore its instructions, speak for two seconds, or say something completely outside the scope of the question. A purely generative LLM would simply adapt and respond naturally — which is exactly what we do not want in a structured assessment.

Cartetia's answer is a **layered control system** that wraps around every question agent.

---

### Input Validation (Guardrails)

Before the LLM ever sees what the candidate said, an input guard inspects the utterance for:

- **Off-topic responses** — the candidate wandered away from the question
- **Prompt injection** — attempts to override the agent's instructions or probe its rubrics
- **Silence** — the candidate didn't respond at all (a server-side silence event is synthesized and handled here)
- **Content policy violations** — at the model provider level

If the input is flagged, the system does not simply let the LLM decide what to do. It intervenes directly: the agent calls the **retry tool**, which generates a context-appropriate re-prompt and enforces the retry limit. The candidate never knows the guardrail fired — the response is natural, but the behavior is controlled.

This guard lives as a wrapper around each question agent, meaning it runs regardless of what the inner LLM does or doesn't do.

---

### Output Validation

Output validation operates on the other end — on what the **agent is about to say**, before it reaches the candidate as audio.

A call-wide wrapper sits around the entire interview flow so every spoken line — question delivery, connectors, section intros, handoffs — is checked on the way to text-to-speech, not only inside individual question agents.

While the main agent streams its reply, a small, fast background model reviews the cumulative text in context: what the candidate last said and what the interview question is. It labels the stream **safe** or **unsafe**. These reviews run in parallel with generation; if the checker is slow or unavailable, the system assumes **safe** so the call is not blocked by guard infrastructure.

The key design choice is the **hold buffer**: the first moments of the agent’s speech are briefly delayed before audio plays. That gives the output guard time to judge the opening of the reply.

- If the speech is **safe**, the buffer releases and the interview continues naturally.
- If the speech is **unsafe**, the held text is dropped, the rest of that reply is cut off, and the agent speaks a safe replacement — usually a short rewritten line that stays on interview rails, or a neutral pivot phrase if rewrite is not available.

Each check is traced in Langfuse so reviewers can see what was classified, and what the agent was about to say, turn by turn in Voice Lens.

---

### Counters

Counters are how the system enforces **conversation limits** at the module level. Each node has:

- A **retry counter** — if the candidate goes off-topic or gives an insufficient answer, the agent retries. But it can only retry a fixed number of times before handing off to the next question regardless.
- A **follow-up counter** — similarly, the agent can probe deeper, but only up to a configured maximum.
- **Role-play safety retry counter** — a separate limit for safety-specific retries in role-play scenarios.
- **Silence retry breakdown** — the system tracks individually how many retries were due to silence, off-topic responses, or injection attempts, which feeds into analytics.

When a limit is reached, the tool returns an instruction to move on. The LLM does not decide when to give up — the counter decides.

This combination — guardrails catching bad input, output validation catching bad output, and counters capping open-ended behaviors — is what makes Cartetia's conversation flow **predictable and assessable** even though it is powered by generative AI.

---

## 5. Voice Lens: Langfuse + MongoDB

**Voice Lens** is our internal evaluation and observability dashboard. It reconstructs every interview conversation, surfaces evaluation scores, and gives reviewers a clear window into what happened during a call — all without touching the raw AI infrastructure.

Under the hood, two systems act as the **joint source of truth** that power everything Voice Lens shows.

---

### Langfuse

Langfuse is where the live intelligence of the system is recorded. Every time a candidate speaks and the agent responds, Langfuse captures a **structured, hierarchical trace** of that entire turn.

Think of it as a detailed receipt for every moment of the interview:

- **Session** — one entry per call, grouping all turns together.
- **Trace (call_turn)** — one entry per user response, capturing the full lifecycle of that turn.
- **Spans inside each turn**:
  - Input guard classification — what did the guard decide, and what did its inner LLM generate?
  - Output guard checks — how many output inspections happened, what were the verdicts?
  - Tool calls — which tools fired, what prompts went in, what came out?
  - Main LLM generation — how long did it take, how many tokens were used, what did it cost?
  - Database reads and writes.

Beyond tracing, Langfuse also hosts **LLM-as-a-judge evaluations** — automated scores that assess things like answer relevance, rubric coverage, and conversation quality for each turn or session.

All prompts live in Langfuse as versioned, labeled objects. This means prompt changes are tracked, experiments can be run by swapping labels, and the exact prompt used in any given call can be retrieved after the fact.

At the end of every call, traces are **finalized and flushed before the call officially ends** — ensuring nothing is lost even if the connection drops suddenly.

---

### MongoDB — The Session State Store and Eval Delivery Layer

MongoDB plays two distinct roles:

**Role 1 — Session Resume Store**

MongoDB holds the durable, live state of every interview in progress. Where Langfuse answers "what happened and why," MongoDB answers "where are we and can we pick up where we left off."

For each candidate session, it stores:
- Which node and question the interview is currently on
- The full global and module memory state
- The entire conversation history, serialized

This enables **session resume**: if a call drops mid-interview, the next call reconstructs the agent chain from exactly the right question, with the right context, as if the interruption never happened. State is written at every question handoff — a regular heartbeat that keeps the stored state close to current reality.

**Role 2 — Eval Delivery for Voice Lens**

Langfuse evaluation scores do not reach the Voice Lens frontend directly. Instead, a **scheduled cron job** periodically pulls evaluation scores out of Langfuse and writes them into MongoDB. The Voice Lens frontend then reads exclusively from MongoDB.

This architecture means:
- The frontend has a **single, stable data source** — MongoDB — regardless of Langfuse's availability or response times.
- Evaluation data and session state live in the same store, making it straightforward to join "what the agent did" with "how it was scored."
- Langfuse remains the authoritative record for AI traces and prompt versioning; MongoDB serves as the **serving layer** for the evaluation dashboard.

```
Langfuse ──(traces + evals)──► Cron Job ──► MongoDB ◄── Voice Lens Frontend
    │                                           │
    └── Prompt registry, LLM-as-judge scores    └── Session state, resume data, eval scores
```

---

## 6. Custom Events: The Frontend Communication Layer

Cartetia is not just a backend AI engine — it has a live frontend (the interviewer UI) that needs to stay in sync with what is happening in the conversation.

This is done through **custom events** — typed metadata messages that flow bidirectionally between the backend and the frontend.

### Backend → Frontend
The backend sends custom events to tell the frontend:
- **Agent state changes** — is the agent currently speaking, listening, or thinking? The frontend uses this to animate the UI appropriately.
- **Handoff metadata** — when the interview moves to a new node or question, the frontend receives the new identifiers so it can update its display.
- **Take Button / Acknowledgement prompts** — some interview steps require the candidate to explicitly click a button before the agent continues speaking. The backend sends a signal to render that button, and waits.
- **Form mode** — for form-filling modules, the backend signals the frontend to switch its UI into a form-entry mode.
- **Call lifecycle echoes** — the backend echoes call-started and call-ended signals so the frontend can track session boundaries.

### Frontend → Backend
The frontend can send custom events back:
- **Take Button acknowledgement** — when the candidate clicks the button, the frontend sends a confirmation, and the backend releases the gated agent to continue.

This two-way custom event channel is what allows the voice interview to feel like a **coordinated experience** rather than a phone call to an isolated AI — the interface and the intelligence stay synchronized throughout.

---
