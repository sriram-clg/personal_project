# `AgentSendCustom` → frontend `custom` events

The Cartesia Line stack serializes `AgentSendCustom` as a WebSocket (or chat API) message whose top-level discriminator is typically `type: "custom"` (or `event: "custom"`, depending on client). The **application payload** lives in **`metadata`**. Clients should read `metadata.type` for routing.

This document lists **only** `metadata` objects produced in **this repository** (not other Line SDK internals). Field values shown as placeholders use `<…>`; optional keys are noted.

---

## Wire shape (reference)

```json
{
  "type": "custom",
  "metadata": {
    "type": "<app_subtype>",
    …
  }
}
```

Some clients expose the inner object as `msg.metadata`; others merge fields. Always branch on **`metadata.type`** (the inner string).

---

## 1. Harness echo (`metadata.type` = harness event name)

**Source:** `main.py` — class `_SessionTracingWrapper.process`

**When:** For each inbound harness event whose `getattr(event, "type", None)` is in `_INPUT_EVENT_TYPES`, **before** `yield`ing from the inner agent.

**Exact `type` strings (only these echo):**

`call_started`, `call_ended`, `agent_handed_off`, `user_turn_started`, `user_dtmf_sent`, `user_text_sent`, `user_turn_ended`, `agent_turn_started`, `agent_text_sent`, `agent_dtmf_sent`, `agent_turn_ended`, `user_custom_sent`

**Metadata (exact keys):**

| Keys | When |
|------|------|
| `type` | Always; same string as the harness event (see list above). |
| `session_id` | **Only** when `type === "call_started"`. Value: Langfuse / session id from the wrapper (`"call_" + uuid` or injected). |

**Examples:**

```json
{ "type": "user_turn_ended" }
```

```json
{ "type": "call_started", "session_id": "<session_uuid>" }
```

---

## 2. `agent_state`

**Sources:** `wrappers/duration_aware_agent.py`, `wrappers/guarded_llm_agent.py` (and paths that call the same patterns: content-policy fallback, silence timeout, inner streams).

**When:**

| `state` | Emitted when |
|---------|----------------|
| `"listening"` | `DurationAwareAgent` receives **`UserTurnStarted`**. |
| `"thinking"` | `DurationAwareAgent` receives **`UserTurnEnded`** (after optional `LogMetric`, before inner). |
| `"speaking"` | `GuardedLlmAgent` (and related paths) is about to / is streaming agent speech: first **`AgentSendText`** chunk for that turn, after optional `LogMetric(name="agentstartedspeaking", …)`; also content-policy fallback before `AgentSendText`. |

**Metadata (exact keys):**

```json
{
  "type": "agent_state",
  "state": "listening" | "thinking" | "speaking"
}
```

---

## 3. `transcript`

**Sources:** `wrappers/guarded_llm_agent.py`, `agents/connector_agent.py`, `src/agent_streaming_transcript.py` (`yield_speech_as_streaming_transcript_chunks`).

**When:**

- **Partial live caption:** For each non-empty TTS text chunk, before/with `AgentSendText`.
- **Flush:** After streaming, either `partial: false` with `text: ""` **or** a single final `partial: false` with the **full** joined text (if no partial stream occurred).

**Metadata (exact keys):**

```json
{
  "type": "transcript",
  "role": "agent",
  "text": "<string>",
  "partial": true | false
}
```

In this repo, **`role` is always `"agent"`** for emitted transcript customs. `text` may be empty when `partial` is `false` (flush sentinel).

---

## 4. `tool_call`

**Source:** `wrappers/guarded_llm_agent.py` only (custom duplicate). `AutoHandoffConnectorAgent` forwards raw `AgentToolCalled` to the SDK but **does not** emit this custom shape.

**When:** Inner `GuardedLlmAgent._inner` yields **`AgentToolCalled`**, including when the call is a **handoff tool** (then this custom is emitted **before** `agent_handoff`). Handoff signaled only by **`AgentHandedOff`** does **not** get a synthetic `tool_call` from `_prepare_langfuse_for_handoff_tool_call` (that helper returns `None` unless the signal is `AgentToolCalled`).

**Metadata (exact keys):**

```json
{
  "type": "tool_call",
  "tool_name": "<string>",
  "tool_args": { }
}
```

`tool_args` is the object from the Line event, possibly empty `{}`.

---

## 5. `tool_returned`

**Source:** `wrappers/guarded_llm_agent.py` (silence-timeout path and main `UserTurnEnded` path).

**When:** Inner yields **`AgentToolReturned`** and the wrapper records the tool span.

**Metadata (exact keys):**

```json
{
  "type": "tool_returned",
  "tool_name": "<string>",
  "result": "<string>"
}
```

`result` comes from Line’s `AgentToolReturned.result`, coerced to `""` if missing.

---

## 6. `agent_handoff`

**Source:** `wrappers/guarded_llm_agent.py` — `GuardedLlmAgent._handoff_metadata()`

**When:** Handoff detected (`_is_handoff(out)`): **`AgentHandedOff`** or **`AgentToolCalled`** whose name is a configured handoff tool. Emitted **after** optional TTS restore (`AgentUpdateCall`) and **after** scheduling Mongo session write; on silence-timeout synthetic turn, same pattern.

**Metadata (exact keys):**

```json
{
  "type": "agent_handoff",
  "node_id": "<string>",
  "question_id": "<string>",
  "frontend_mode": "<string>"
}
```

**Optional key:**

- `frontend` — included **only** if the next agent’s `_frontend_payload` is a non-empty `dict` (from `_frontend_meta_for_agent` / `_frontend_payload` on the wrapped agent). Shape is application-defined.

Typical `frontend_mode` values from the next agent: `"interview"` (default) or `"form"` when the next wrapped agent sets `_frontend_mode`.

---

## 7. `frontend_mode` (two different emission sites)

### 7a. Custom handoff (`UserCustomSent` → custom handoff type)

**Source:** `wrappers/guarded_llm_agent.py` — `process`, branch `self._custom_handoff_requested(event)`

**When:** Inbound **`UserCustomSent`** whose `metadata.type` equals the module’s configured `custom_handoff_type` (form assist), **and** a `next_agent` exists. Fires **after** `agent_handoff` custom in the same turn.

**Metadata (exact keys):**

```json
{
  "type": "frontend_mode",
  "mode": "<same as agent_handoff.frontend_mode>",
  "node_id": "<string>",
  "question_id": "<string>",
  "frontend": { }
}
```

`frontend` is always present; it is `handoff_meta.get("frontend") or {}` (may be empty object).

### 7b. Form-assist / form helper (`RelevanceGatedAgent`)

**Source:** `wrappers/relevance_gated_agent.py` — `_emit_form_mode_once`

**When:** First time the gate enters “form mode”:

- On **`CallStarted`**, if form mode not yet entered; or  
- On the first **`UserTextSent`** in that call, if form mode not yet entered.

**Metadata (exact keys):**

```json
{
  "type": "frontend_mode",
  "mode": "form",
  "node_id": "<string>",
  "question_id": "<string>",
  "custom_handoff_type": "<string>",
  "frontend": { }
}
```

- `custom_handoff_type`: from flow config `config.form_assist.custom_handoff_type` (may be **`""`**).
- `frontend`: built in `src/langfuse_factory.py` — `_build_form_frontend_payload`: merges `config.form_assist.frontend` with defaults:
  - `title` — default `node.module_name` or `"Form Helper"`
  - `description` — default question `question_text` or `"Complete the form and ask for help if needed."`
  - `submit_label` — default `"Continue"`
  - `fields` — from `form_assist.frontend.fields` or question `content.form_fields` or `[]`

**Flow config:** `module_type` is typically **`form_assist`** with `node.config.form_assist.enabled: true`; wrapper stack is **`RelevanceGatedAgent` → `GuardedLlmAgent`** (`src/langfuse_factory.py`).

---

## 8. `partial_relevance`

**Source:** `wrappers/relevance_gated_agent.py` — `_emit_partial_relevance`

**When:** After each relevance classification of a buffered partial batch (`UserTextSent` batch full or `UserTurnEnded` flush).

**Metadata (exact keys):**

```json
{
  "type": "partial_relevance",
  "classification": "relevant" | "ignore",
  "node_id": "<string>",
  "question_id": "<string>",
  "batch_size": <number>,
  "text": "<string>",
  "trigger": "batch_full" | "turn_end_flush",
  "forwarded_text_this_turn": <boolean>,
  "llm_usage": { }
}
```

`llm_usage` is `{}` if the classifier returned none.

---

## 9. `show_instructions`

**Source:** `agents/connector_agent.py` — `AutoHandoffConnectorAgent`

**When:** **`enable_instructions_gate`** is true **and** instructions not yet shown:

- First inbound **`CallStarted`** to the connector, **or**
- First **`AgentTurnEnded`** before agreement (same gate).

Then the agent **returns** without speaking until the user sends **`UserCustomSent`** with `metadata.action === "agreed"` (see connector code).

**Metadata (exact keys):**

```json
{
  "type": "show_instructions",
  "action": "show_instructions",
  "instructions": "<string>"
```

`instructions` is `self._intro_text` or the fallback `"Please read and agree to continue."`

**Role play note:** In `src/langfuse_factory.py`, **`build_connector_agent_langfuse`** passes **`enable_instructions_gate=False`**. So **default built flows do not use `show_instructions` for role play**. That event is for connector-level legal/intro gating when explicitly enabled on `AutoHandoffConnectorAgent`.

---

## 10. `TakeButtonAcknowledgemt` (typo preserved)

**Source:** `wrappers/pre_speak_gate_agent.py` — `PreSpeakGateAgent`

**Constant:** `DEFAULT_FRONTEND_WAIT_TYPE = "TakeButtonAcknowledgemt"` (spelling intentional in code comments).

**When:** First **`CallStarted`** reaches the agent while the gate is in phase `idle`. The wrapper sets phase to `waiting`, sets `env["cartetia_awaiting_take_button_ack"] = True`, yields **only** this custom, and **returns** — it does **not** forward `CallStarted` to the inner agent yet.

**Metadata (exact keys):**

```json
{
  "type": "TakeButtonAcknowledgemt"
}
```

Unless `PreSpeakGateAgent` is constructed with a different `frontend_signal_type`, there are **no** other keys.

**Release:** The frontend must send **`UserCustomSent`** with:

```json
{ "type": "TakeButtonAcknowledgementAck" }
```

(in `metadata`), matching `INBOUND_ACK_TYPE` in `pre_speak_gate_agent.py`. Then the gate forwards a **fresh `CallStarted` with empty history** to the inner agent, which produces normal **`AgentSendText`** / **`transcript`** / etc.

**Flow config:** `questions.<qid>.control.flag_wait: true`. Applied in `src/langfuse_factory.py` via `maybe_wrap_handoff_with_pre_speak` for the **first** question in a module (if not form-assist) and when the **next** question in the chain uses `flag_wait` (wraps the **handoff target**).

---

# Product scenarios (which event?)

## A. “Instructions” for role play (default factory)

- **Not** `show_instructions` — connector is built with **`enable_instructions_gate=False`**.
- Role play content is delivered by the **module agent** (`module_type == "role_play"`) after normal **`CallStarted`** / handoff, using **`AgentSendText`** and **`transcript`** customs from `GuardedLlmAgent` / connector patterns — not a separate “instructions” custom for role play in the default build.

## B. Form-filling / form helper node

1. **`frontend_mode`** (subsection **7b**) — `metadata.mode === "form"` plus `node_id`, `question_id`, `custom_handoff_type`, `frontend` payload. **First** emission on **`CallStarted`** or first **`UserTextSent`**.
2. **`partial_relevance`** — optional diagnostics each time partial batches are classified.
3. On successful custom handoff (if configured): **`agent_handoff`** then **`frontend_mode`** (subsection **7a**).

Enable with **`node.config.form_assist.enabled: true`** (see `_is_form_assist_node` / `_form_assist_config` in `src/langfuse_factory.py`).

## C. SIOD / behavioral-style “think, then press OK when ready” (`flag_wait`)

There is **no** `siod` string in code; the implemented pattern for “wait for user readiness” is:

| Step | Event / behavior |
|------|-------------------|
| 1 | User is handed off into a question wrapped with **`PreSpeakGateAgent`** (`control.flag_wait: true`). |
| 2 | On **`CallStarted`**, client receives **`custom`** with **`metadata: { "type": "TakeButtonAcknowledgemt" }`** only. **No question audio yet** from the gated inner agent at this step. |
| 3 | Frontend shows OK / instructions (sample: `static/index_voice_frontend.html` uses random copy for this type). |
| 4 | User presses OK → client sends **`UserCustomSent`** with **`metadata.type: "TakeButtonAcknowledgementAck"`**. |
| 5 | Gate clears history and runs inner **`CallStarted`** → **spoken segment** via **`AgentSendText`** + **`transcript`** (+ `agent_state` / `LogMetric` as elsewhere). |

So in the **current** implementation, the **“press OK”** moment is **before** the gated question’s first TTS, not after it. (Role play segments often use `flag_wait` between segments; see `src/langfuse_factory.py` around `next_ctl.get("flag_wait")` and `first_ctl.get("flag_wait")`.)

---

## `frontend_error`

**Source:** `src/frontend_errors.py` — registry from `docs/error_codes_frontend.csv`.

**When:** Fatal or warning errors that must be shown to the candidate (HTTP-style `code`, human `message`). Gated by env `FRONTEND_ERRORS_ENABLED` (default on). LLM rows stream only after graceful retries are exhausted.

**Metadata (exact keys):**

```json
{
  "type": "frontend_error",
  "schema_version": 1,
  "error_id": "<uuid>",
  "code": 503,
  "http_meaning": "Service Unavailable — upstream dependency down",
  "component": "langfuse",
  "failure_id": "prompt_fetch_failed",
  "failure_description": "<internal description>",
  "message": "<candidate-facing text>",
  "stream_to_frontend": true,
  "severity": "fatal",
  "recoverable": true,
  "suggested_action": "rejoin",
  "occurred_at": "<ISO-8601>"
}
```

**`suggested_action` values:** `rejoin` | `contact_recruiter` | `check_microphone` | `none`

**`severity` values:** `fatal` (tear down session UI) | `warning` (e.g. `silence_timeout` — banner, keep WS)

**Client routing:** Branch on `metadata.type === "frontend_error"`. Display `message` and optional `code` for support; do not show `failure_description` or `http_meaning` to candidates.

**HTTP mirror:** `POST /api/config/load` may return `detail` with the same object shape on 422.

**Generated registry for external frontends:** `docs/generated/frontend_errors.json` (run `python scripts/codegen_frontend_errors.py`).

---

## Raw Line events (not `AgentSendCustom`)

The same streams may also include **`AgentToolCalled`**, **`AgentToolReturned`**, **`AgentHandedOff`**, **`AgentSendText`**, **`LogMetric`**, **`AgentUpdateCall`** as separate top-level message types from the Line serializer. Treat those as parallel channels to `custom`.

---

## File index (implementation)

| `metadata.type` | Primary file(s) |
|-----------------|-----------------|
| Harness echo | `main.py` |
| `agent_state` | `wrappers/duration_aware_agent.py`, `wrappers/guarded_llm_agent.py` |
| `transcript` | `wrappers/guarded_llm_agent.py`, `agents/connector_agent.py`, `src/agent_streaming_transcript.py` |
| `tool_call` / `tool_returned` | `wrappers/guarded_llm_agent.py` |
| `agent_handoff` | `wrappers/guarded_llm_agent.py` (`_handoff_metadata`) |
| `frontend_mode` | `wrappers/guarded_llm_agent.py`, `wrappers/relevance_gated_agent.py` |
| `partial_relevance` | `wrappers/relevance_gated_agent.py` |
| `show_instructions` | `agents/connector_agent.py` |
| `TakeButtonAcknowledgemt` | `wrappers/pre_speak_gate_agent.py` |
| `frontend_error` | `src/frontend_errors.py` (emitters across stack) |
