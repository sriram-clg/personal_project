# Next-Gen Screener (Cartesia Flow)

**Version 1.1.7** — Config-driven voice screening interviews built on the [Cartesia Line SDK](https://docs.cartesia.ai/line/sdk/overview). The app constructs a chain of agents at runtime from a JSON flow config. **Langfuse** manages prompts, **LiteLLM** runs model calls, and optional **MongoDB** stores per-call session documents (including `created_at` / `updated_at`; see [Session resume](#session-resume-mongodb)). For system design, see **[Cartesia-specific architecture](docs/Architecture_doc.md)** and the vendor-neutral **[General architecture](docs/General_Architecture.md)** overview.

---

## Changelog

### [1.1.7] — 2026-06-11

- **TTS speed SSML once per agent turn** (`wrappers/speed_wrapper_agent.py`):
  - **`SpeedWrapper`** prepends **`<speed ratio="…"/>`** on the **first non-empty** **`AgentSendText`** of each agent speech turn (after **`CallStarted`**, **`UserTurnEnded`**, or **`AgentTurnEnded`**), not on every streamed LLM delta.
  - Matches [Cartesia SSML speed guidance](https://docs.cartesia.ai/build-with-cartesia/capability-guides/ssml-tags); per-chunk tagging caused glued-word TTS artifacts.
  - Disable with **`TTS_SPEED_SSML_DISABLED=1`**; ratio from **`TTS_SPEED_RATIO`** / **`voice_config.TTS_SPEED_RATIO`** (default **`0.75`**).
  - Tests: **`tests/test_tts_speed_ssml.py`** (`OncePerTurnSpeedTagger`).
- **Removed MongoDB call resume from `get_agent`** (`main.py`, `src/db/sessions.py`, `src/db/__init__.py`):
  - Every inbound call now starts a **fresh** flow; prior snapshots are not restored (removed **`_apply_history_update_to_all`**, config trim, and **`resume_state`** build path).
  - Repeat callers for the same user/project pair get a **unique session key** via **`resolve_unique_user_project_id`**: first call uses **`{user_id}_{project_id}`**, later calls use **`{base}_{n}`** (`n` = 2, 3, …) with **`call_number`** tracked on the document.
  - **`upsert_user_session`** accepts optional **`base_user_id_project_id`** and **`call_number`** on new sessions; Mongo key allocation failures surface **`session_key_allocation_failed`** (503) instead of **`session_resume_check_failed`**.
  - New helpers: **`find_sessions_for_base_user_project`**, **`resolve_unique_user_project_id`**.
- **Language-module speaking thresholds and guard routing** (`tools/check_user_speaking_duration.py`, `tools/ask_followup.py`, `tools/ask_retry.py`, `tools/tools_wrapper_config.py`, `prompts/langfuse_prompts.py`):
  - **`check_user_speaking_duration`** runs only when **`input_guard`** classification is **`normal`**; **`off_topic`**, **`injection`**, and **`silence_timeout`** are redirected to **`ask_retry`** (parses **`MODULE_MEMORY_KEY_INPUT_GUARD_RESPONSE`**).
  - Minimums raised to **25 seconds** speaking duration and **50 words** (from **`KEY_LAST_USER_UTTERANCE`** in global memory); both must pass before **`next_question`** / **`next_section`**; otherwise **`ask_followup`** is instructed.
  - Tool receives **`global_memory`** at instantiation; exports **`MIN_SPEAKING_WORD_COUNT_LANGUAGE`**.
  - **`ask_followup`** / **`ask_retry`** docstrings clarify language-module ordering (retry before duration check when classification is not normal).
  - Langfuse labels for testing: **`LABEL_MODULE_LANGUAGE`** and **`LABEL_TOOL_USAGE`** → **`test`**.
  - Tests: **`tests/test_check_user_speaking_duration.py`**.
- **Role-play retry tool guidance** (`tools/ask_retry_role_play.py`):
  - Docstring expanded to five cases, including **repetition / stalling** (recycling prior points or echoing the agent without new progression); instructs reviewing the last 3–4 turns and treating recurring non-progression as **`goal_deviation`**.

### [1.1.6] — 2026-06-05

- **TTS speed SSML tags** (`src/tts_speed_ssml.py`, `wrappers/speed_wrapper_agent.py`, `main.py`, `voice_config.py`, `tools/tools_wrapper_config.py`, `src/logging/langfuse_tracing.py`):
  - Session-scoped **`SpeedWrapper`** prepends Cartesia **`<speed ratio="…"/>`** SSML to every **`AgentSendText`** before TTS (default ratio **`0.75`** via env **`TTS_SPEED_RATIO`** or **`voice_config.TTS_SPEED_RATIO`**).
  - Applied outside module agents so inner agents, Langfuse traces, and frontend transcripts see untagged text; only the TTS queue receives the SSML prefix.
  - Helpers: **`apply_tts_speed_tag`**, **`speed_tag_for_ratio`**, **`strip_tts_speed_ssml_prefix`**; idempotent when text already carries the tag.
  - TTS reconciliation and **`call_turn` `response`** strip the speed prefix via **`strip_tts_speed_ssml_prefix`** so observability matches spoken content without SSML noise.
  - Tests: **`tests/test_tts_speed_ssml.py`**.
- **Langfuse `agent_turn` cost and token accuracy** (`src/llm_usage_capture.py`, `src/logging/langfuse_tracing.py`, `wrappers/llm_usage_from_inner.py`, `wrappers/guarded_llm_agent.py`, `agents/connector_agent.py`):
  - Removed inferred-cost / **`_last_response`** / duration-only fallbacks; **`agent_turn`** token counts and cost come only from LiteLLM stream chunks with **`include_usage: true`** (via **`usage_dict_from_litellm_chunk`**).
  - Langfuse attrs bind on the patched Line **`LlmAgent`** (**`bind_langfuse_to_llm_agent`** / **`resolve_langfuse_llm_agent`**) so **`_UsageCaptureStreamWrapper`** can start **`agent_turn`** and accumulate usage on the call-scoped env for the full wrapper chain.
  - **`start_agent_turn_span`** is idempotent within a turn (loopback tool flows that call **`_llm.chat()`** more than once keep one span and merge usage via **`_merge_llm_usage_dicts`**).
  - **`finish_agent_turn_trace`** / **`_agent_usage_from_inner`** read accumulated env usage only when **`is_agent_chat_invoked_this_turn`** — static **`introduction`** and other direct-text paths log **`agent_turn`** without tokens/cost.
  - Connector intro **`log_intro_trace`** uses the same **`start_agent_turn_span`** / **`finish_agent_turn_trace`** lifecycle as user turns (**`llm_usage=None`**); build-time generative intro LLM cost stays on **`connector_intro_generation`** when present.
  - Optional debug JSON log: set **`LLM_AGENT_USAGE_JSON=1`** (or a file path) → **`logs/llm_agent_litellm_usage.json`** (**`src/logging/llm_agent_usage_json.py`**); **`logs/`** added to **`.gitignore`**.
  - Tests: **`tests/test_intro_agent_turn_span.py`**, **`tests/test_llm_agent_usage_json.py`**, **`tests/test_llm_usage_from_inner.py`**.

### [1.1.5] — 2026-06-04

- **Frontend error registry and candidate-facing failures** (`src/frontend_errors.py`, `src/frontend_error_agent.py`, `main.py`, `src/api/router.py`, `wrappers/guarded_llm_agent.py`, `wrappers/silence_nudge_agent.py`):
  - Central registry loaded from **`docs/error_codes_frontend.csv`** (codes, components, `failure_id`, candidate **`message`**, and per-row **`stream_to_frontend`** flags).
  - **`AgentSendCustom`** events with **`metadata.type: "frontend_error"`** (`schema_version: 1`, **`error_id`**, **`severity`**, **`suggested_action`**, **`recoverable`**, **`occurred_at`**) stream to the client when enabled; LLM rows stream only after graceful retries are exhausted (**`force_stream`** on terminal failure).
  - **`FRONTEND_ERRORS_ENABLED`** (default on): set to `false` / `0` / `no` / `off` to suppress custom events (errors still logged).
  - **`get_agent`** build failures return **`FrontendErrorOnlyAgent`**: Langfuse prompt fetch (**`prompt_fetch_failed`** 503), flow config validation (**`flow_config_validation_failed`** 422), Mongo resume check (**`session_resume_check_failed`** 503), or generic SHL code failure (**`shl_code_failure`** 500).
  - Runtime paths emit **`silence_timeout`** (408, warning), **`stt_pipeline_failure`** (500), **`retry_exhaustion`** (410 on max retries), and classified LLM failures (**`llm_request_timed_out`**, **`llm_api_error`**, **`llm_rate_limit`**, **`llm_empty_response`**).
  - **`POST /api/config/load`** may return HTTP **`detail`** with the same metadata shape on validation failure.
  - Docs: **`docs/FRONTEND_AGENT_SEND_CUSTOM.md`** (`frontend_error` section); generated **`docs/generated/frontend_errors.json`**; portable **`frontend_sdk/cartesia/`** (`cartesiaEventRouter.js`, `parseFrontendError.js`, `parseHttpFrontendError.js`, `errorRegistry.js`).
  - Tests: **`tests/test_frontend_errors.py`**.
- **Content-policy fallback via Langfuse `Tools/Retry_Tool`** (`tools/ask_retry.py`, `tools/ask_followup.py`, `tools/accept_candidate_question.py`, `wrappers/guarded_llm_agent.py`, `agents/connector_agent.py`, `src/litellm_content_fallback.py`):
  - On LiteLLM **`ContentPolicyViolationError`**, the app calls **`Tools/Retry_Tool`** with **`classification=injection`** (same variables as **`ask_retry`**: `user_response`, `last_agent_text`, `flow_structure`, `information_available_to_agent`, etc.) instead of only a fixed spoken line.
  - **`CONTENT_POLICY_FALLBACK_MESSAGE`**: if set, overrides the Retry_Tool LLM and speaks that text.
  - **`CONTENT_POLICY_FALLBACK_USE_RETRY_LLM`**: set to `0` / `false` / `no` / `off` to skip the tool LLM and use the built-in default (**`"Please stick to the current question!"`**).
  - Module-aware tool routing: **`content_policy_fallback_tool_name`** picks **`ask_retry`**, **`ask_retry_role_play`**, or **`accept_candidate_question`** by module type / registered tools; Langfuse spans include **`content_policy_fallback: true`**.
  - Shared helpers: **`generate_injection_retry_spoken_line`**, **`generate_injection_retry_spoken_line_with_ask_retry_span`**, **`content_policy_ask_retry_tool_args`**; **`ask_followup`** / **`accept_candidate_question`** share the same injection path on policy errors.
  - Tests: **`tests/test_content_policy_fallback_tools.py`**.
- **Chat simulator parity** (`src/api/cartesia_chat_completions.py`, `main.py`, `src/langfuse_factory.py`):
  - **`metadata.simulator_auto_ack_ui`**: HTTP chat sessions auto-inject **`TakeButtonAcknowledgementAck`** and **`agreed`** custom acks for **`TakeButtonAcknowledgemt`** / **`show_instructions`** (up to **`_MAX_AUTO_ACK_ROUNDS`** drain loops) so **`flag_wait`** flows complete without a manual UI.
  - **`metadata.simulator_connector_retry_max`**: overrides **`CONNECTOR_RETRY_COUNT_MAX`** at agent build for connector retry caps in simulator runs (voice calls omit this key).
  - **`connector_retry_count_max`** threaded through **`build_flow_agent_from_langfuse`** and **`make_module_memory`** for merged-connector first questions.
- **Demo voice UI** (`static/index_voice_frontend.html`): surfaces **`frontend_error`** custom events (candidate message, code, severity) for local harness debugging.

### [1.1.4] — 2026-06-02

- **General architecture documentation** (`docs/General_Architecture.md`):
  - New platform-neutral system design reference: build vs runtime, flow graph model, wrappers/tools/memory, and cross-links to **`Architecture_doc.md`** (Cartesia/Line specifics) and **`Wrappers_and_Event_Flow.md`**.
- **Role-play opening Langfuse tracing** (`src/langfuse_factory.py`, `src/logging/langfuse_tracing.py`, `wrappers/guarded_llm_agent.py`):
  - Build-time LiteLLM call **`_generate_role_play_opening_line`** now returns **`_RolePlayOpeningResult`** with opener text, **`system_prompt`**, and **`llm_usage`** (model, tokens, cost, measured **`duration_ms`**).
  - First role-play question agents pass **`role_play_opening_llm_usage`** / **`role_play_opening_system_prompt`** into **`GuardedLlmAgent`**; **`_maybe_log_role_play_opening_trace`** logs a **`call_turn`** via **`log_question_delivery_trace`** when the static **`introduction`** is spoken (no runtime LLM).
  - Child span **`role_play_opening_generation`** (`as_type="generation"`, **`build_time: true`**) nests under that **`call_turn`** with token/cost details and measured LLM wall time; user-perceived **`call_turn`** latency stays **0 ms**. **`question_delivery`** output now includes live **`global_memory`**, **`module_memory`**, and **`conversation_history`** (not empty placeholders).
- **HTTP / text-chat simulator and tracing** (`src/api/cartesia_chat_completions.py`, `src/user_turn_text.py`, `run_with_chat_api.py`):
  - **`_finalize_http_chat_turn_trace`** calls **`end_pending_trace_safely`** after each HTTP turn (text chat has no TTS **`AgentTurnEnded`** for reconciliation).
  - **`_coalesce_consecutive_message_events`** prefers agent **`custom`** transcript events over duplicate **`message`** bubbles; merges partial/final transcript chunks with **`join_speech_chunks`**.
  - **`get_cumulative_user_text_from_turn_event`**: when history lacks **`AgentTurnEnded`** / **`AgentTextSent`**, scopes to the last **`UserTurnStarted`** (text chat) or uses **`UserTurnEnded.content`** only instead of scanning the full call transcript.
- **Default local config** (`main.py`): file fallback is **`company_configs/role_play_magnolias.json`** (was **`TP_DynamicFlow2.json`** in 1.1.3).

### [1.1.3] — 2026-05-28

- **LiteLLM prompts use a single `system` role** (`tools/_common.py`, `tools/ask_followup.py`, `tools/ask_retry.py`, `agents/input_guard.py`, `agents/relevance_guard.py`, `src/question_intro_paraphrase.py`, `src/langfuse_factory.py`, `wrappers/guarded_llm_agent.py`):
  - Langfuse-compiled tool, guard, intro-paraphrase, connector-intro, and role-play opening prompts are merged into one **`system`** message instead of splitting compiled chat templates across `user` / `system` roles.
  - New helpers: **`compiled_to_messages`**, **`compile_prompt_obj_to_system_messages`**, **`compiled_to_system_prompt_text`**, and **`system_messages`**; legacy `*_prompt_to_markdown` names remain as aliases.
  - Generative connector intro and role-play opener instructions are folded into the system prompt (no trailing synthetic `user` turn).
  - Guard fallbacks that previously paired a system classifier with a `user` utterance now send classifier text as **`system`** only.
- **Langfuse span fields: `prompt` → `system_prompt`** (`src/logging/langfuse_tracing.py`, `wrappers/guarded_llm_agent.py`):
  - Tool LLM generations, tool span output, and question-delivery intro generations log **`system_prompt`** (still accepts legacy **`prompt_text`** on read).
- **Shared LLM defaults** (`src/llm_defaults.py`, `main.py`, `src/langfuse_factory.py`, `docs/Architecture_doc.md`):
  - **`DEFAULT_LLM_MODEL`** is **`gpt-5.4-mini`** when **`OPENAI_MODEL`** is unset (`resolve_main_llm_model` / `litellm_openai_model`).
  - **`OPENAI_CONNECTOR_MODEL`** and connector-interrupt retry LLMs fall back to the main model (removed hardcoded **`gpt-5.1`** connector default).
  - **`tools_llm_model()`** falls back to **`DEFAULT_LLM_MODEL`** when **`OPENAI_TOOLS_MODEL`** and the caller fallback are empty.
  - Question-delivery intro paraphrase uses the same default when **`OPENAI_DYNAMIC_INTRO_MODEL`** / **`OPENAI_MODEL`** are unset.
  - Flow build logs resolved **main / connector / role_play** models at startup.
- **Role-play Langfuse folders** (`prompts/langfuse_prompts.py`):
  - Added **`ROLE_PLAY_SCENARIO_ID_TO_FOLDER`** entries for **`RP_0009`**–**`RP_0014`** (reskilling, achievement, responsibility, Home Depot scenarios).
  - **`LABEL_ACKNOWLEDGEMENT_INSTRUCTIONS`** and **`LABEL_TOOL_USAGE`** set to **`test_ss`** for current prompt testing.
- **Magnolia's sample flow** (`company_configs/role_play_magnolias.json`):
  - Ice-breaking module (**`n_ice_breaker`**) before the waiter voucher role play; scenario id **`RP_0007`** → **`RP_0010`** with voucher asset under **`assets/roleplay/RP_0007/`**.
  - Role-play question **`flag_wait`** disabled (immediate start after intro); generative-bounded follow-ups and retry/time limits adjusted.
- **Default local config** (`main.py`): file fallback is **`company_configs/TP_DynamicFlow2.json`** (was **`role_play_magnolias.json`**).

### [1.1.2] — 2026-05-28

- **Architecture documentation** (`docs/Architecture_doc.md`):
  - Condensed and reformatted for readability: glossary/tools/wrappers are now clearer tables with cross-links and less duplicated intro text.
  - Corrected walkthrough and wrapper-order details, fixed typos, and cleaned connector build-pattern formatting.
- **Langfuse tracing normalization and tags** (`src/logging/langfuse_tracing.py`, `wrappers/pre_speak_gate_agent.py`):
  - `wait_flag` now logs as a **`wait_flag` span** under the **`call_turn` trace name**, and includes synced `global_memory` / `module_memory` like other `call_turn` outputs.
  - Trace `agent_name` is normalized for observability consistency (`node_id_question_id` for module turns, `node_id` for connector turns; `*_flag_wait_*` collapses to `node_id_question_id`).
  - Runtime-added trace tags were removed; only env `TRACE_TAG` values **`DEV`** or **`PROD`** are allowed.
- **Prompt prefetch at call initialization** (`src/langfuse_factory.py`):
  - Added startup warmup for non-`LlmAgent` prompt paths/caches used by guard/tool/question-delivery flows.
  - Removed startup prefetch for `Connector_Prompt_Generative` (now fetched only where explicitly needed).
- **Streaming speech chunk joining** (`src/speech_text.py`, `src/logging/langfuse_tracing.py`, `wrappers/guarded_llm_agent.py`, `agents/connector_agent.py`, `wrappers/pre_speak_gate_agent.py`, `src/memory.py`, `src/api/cartesia_chat_completions.py`):
  - `join_speech_chunks` is the canonical join path for streamed `AgentSendText` / `AgentTextSent` fragments and chat message coalescing, preventing glued-word artifacts in interrupted responses.
  - `call_turn.output.response` generation and TTS reconciliation both use the same joined reference text so spacing alignment stays consistent during barge-in handling.
- **Role-play TTS voice switching** (`src/langfuse_factory.py`, `wrappers/guarded_llm_agent.py`, `src/acknowledgement_agent_handoff.py`):
  - Role-play questions can set `content.tts_voice_id` / `content.voice_id`; otherwise the default role-play voice is used for that question.
  - The runtime emits `AgentUpdateCall` to apply the role-play voice before delivery and restores the baseline interviewer voice on handoff.

### [1.1.1] — 2026-05-21

- **Streaming speech chunk joining** (`src/speech_text.py`, `src/logging/langfuse_tracing.py`, `wrappers/guarded_llm_agent.py`, `agents/connector_agent.py`, `wrappers/pre_speak_gate_agent.py`, `src/memory.py`, `src/api/cartesia_chat_completions.py`):
  - New **`join_speech_chunks`** helper replaces naive `"".join(...)` when accumulating LLM **`AgentSendText`** deltas, TTS **`AgentTextSent`** history parts, and HTTP chat message coalescing.
  - Fixes garbled interrupted responses such as `Thereare` / `Thisintervie wisforentr` when stream fragments omit whitespace at word boundaries (e.g. `"There"` + `"are"`).
  - Inserts a space at alphanumeric word boundaries; preserves in-word TTS splits (e.g. `"intervie"` + `"w"` → `"interview"`) and hyphenated suffixes (e.g. `"entr"` + `"y-level"` → `"entry-level"`); leaves caption-style chunks that already include trailing whitespace unchanged.
  - **`call_turn` `response`** on barge-in (`CancelledError` path) and TTS reconciliation now use the same join logic, so **`align_delivered_spacing`** has a properly spaced streamed reference when aligning compact harness confirmations.

### [1.1.0] — 2026-05-20

- **`cartesia-line` 0.2.10** (`pyproject.toml`, `uv.lock`):
  - Pinned Cartesia Line SDK upgrade (was `>=0.2.2` / resolved `0.2.3`). Run **`uv sync`** after pulling.
  - Lockfile also refreshes transitive deps (notably **`litellm` 1.84.0**, **`websockets` 13.1**, and MCP-related packages pulled in by the SDK).
- **Langfuse prompt labels on spans** (`src/logging/langfuse_tracing.py`, `prompts/langfuse_prompts.py`, agents and tools):
  - Every Langfuse span that logs a compiled prompt now includes **`prompt_label`** (the Langfuse label used to fetch that prompt, e.g. `production`, `test_ss`).
  - **Main agent** (`agent_turn` / `system_prompt` generations): also logs **`tool_usage_label`** (`Tools/Followup_Retry_Tool_Usage`), **`acknowledgement_instructions_label`** (`Acknowledgement_Instructions`), and **`connector_instructions_label`** (`Connector_Instructions`, only when merged first-question **`connector_instructions`** is non-empty) alongside **`prompt_label`** for the module system prompt.
  - Labels are set at agent build time from `prompts/langfuse_prompts.py` and passed through `GuardedLlmAgent`, `AutoHandoffConnectorAgent`, input guard, tool LLM paths (`ask_followup`, `ask_retry`), and intro paraphrase (`question_delivery_generation`).
- **Langfuse tracing aligned with TTS delivery** (`src/logging/langfuse_tracing.py`, `main.py`):
  - **`call_turn` `response`** reflects what the user actually heard, not the full LLM stream, by reconciling on **`AgentTurnEnded`** using Cartesia’s `AgentTextSent` confirmations (interrupted audio is omitted from harness history).
  - **Deferred trace finalization**: `call_turn` spans stay open until reconciliation so Langfuse v4 can still `update()` output (updates after `.end()` are ignored by the SDK).
  - **Persistent Langfuse env**: trace state lives on the call-scoped **`AgentEnv`** passed as `langfuse_env` on `_SessionTracingWrapper`, because Line creates a fresh **`TurnEnv()` per websocket event.
  - **Spacing**: delivered text prefers whitespace-restored **`event.history`**; falls back to aligning compact TTS text against the streamed `AgentSendText` reference.
  - **Interrupted turns** keep **`global_memory`**, **`module_memory`**, **`conversation_history`**, and **`classification`** on the trace output (field snapshot at `end_turn_trace`, merged again at reconciliation).
  - **Tags/metadata**: `interrupted`, `tts_truncated`, `llm_streamed_response` (full LLM text when truncated), `tts_delivered_chars` / `llm_streamed_chars`.
- **Silence-nudge vs real user speech (`call_turn` preemption)** (`src/logging/langfuse_tracing.py`, `wrappers/guarded_llm_agent.py`, `agents/connector_agent.py`):
  - Server silence handling uses shared input **`SILENCE_TIMEOUT_TRACE_INPUT`** (`(silence timeout)`) on `call_turn` traces opened by **`GuardedLlmAgent`** when the silence delegate runs.
  - **`ensure_turn_trace_for_user_input`** starts a trace for real user text, merges into the open `call_turn` when another **`UserTurnEnded`** arrives before agent delivery (concatenated input, one trace), reuses an in-flight trace after the agent has started speaking, or—if a silence trace is still in flight when the candidate speaks—calls **`abandon_current_turn_trace`** (tags `abandoned`, `silence_preempted`) and opens a fresh `call_turn` with the actual utterance.
  - Connector forwarding and main module user-turn paths use this helper so Langfuse never attributes real speech to a synthetic silence turn.
- **`LANGFUSE_BASE_URL`** in `.env` is mapped to **`LANGFUSE_HOST`** automatically when the latter is unset.
- **Silence nudge: post-TTS duplex-quiet watch** (`wrappers/silence_nudge_agent.py`):
  - On **`AgentTurnEnded`**, after the inner stack finishes handling the turn (including **`agentstoppedspeaking`** from `DurationAwareAgent`), a **post-TTS watch** runs before any nudge: wait until **neither the agent nor the user is speaking**, then apply the unchanged **`SILENCE_NUDGE_SECONDS`** quiet window (no scaling by utterance length).
  - Speaking state is tracked from **`AgentSendText`**, **`LogMetric`** (`agentstartedspeaking` / `agentstoppedspeaking` / `userstartedspeaking` / `userstoppedspeaking`), and **`AgentSendCustom`** `agent_state` (`speaking` / `listening` / `thinking`).
  - Prevents false **`silence_timeout`** / **`ask_retry`** while the agent is still delivering TTS when the user is only listening. A generation counter (**`_watch_gen`**) invalidates stale watches when speech resumes.
  - Default path still delegates to **`GuardedLlmAgent`** (synthetic `UserTurnEnded` with `__CARTETIA_NO_USER_RESPONSE__`); fixed-TTS fallback and caps unchanged. Optional **`SILENCE_NUDGE_DUPLEX_QUIET_MAX_WAIT_SEC`** caps how long to wait for both sides to go quiet before giving up (default `120`).
- **Silence nudge: barge-in on `UserTurnStarted` cancel path** (`wrappers/silence_nudge_agent.py`, `main.py`):
  - **`UserTurnStarted`** stays **out of** `run_filter` (no full `process()` turn) and **in** `cancel_filter` only (Line still cancels in-flight work: silence sleep, LLM stream, etc.).
  - **`make_silence_nudge_cancel_filter`** wraps the app cancel filter so **`SilenceNudgeAgent.on_user_turn_started()`** runs on barge-in: sets **`_user_speaking`**, clears **`_arm_on_turn_end`**, and bumps **`_watch_gen`**.
  - Without this hook, cancel did not update silence state (cancel events never call **`process()`**), so a following **`AgentTurnEnded`** could arm the post-TTS timer with **`user_speaking=False`** while the candidate was already talking—false **`silence_timeout`** / **`ask_retry`** (“I didn’t catch a response”).
  - After deploy, confirm with **`silence_user_turn_started`** in **`cartesia.silence`** logs immediately after the harness **`User started speaking`** line.
- **Connector and role-play handoff update** (`agents/connector_agent.py`, `src/langfuse_factory.py`, `src/flow/topology.py`, `tools/ask_retry.py`):
  - Connectors that precede **`role_play`** are kept as standalone `AutoHandoffConnectorAgent`s instead of being merged into the role-play agent. After the connector intro is fully delivered, the wrapper injects the auto-handoff path into the next section; if the candidate interrupts during connector delivery, auto-handoff is skipped and retry handling takes over.
  - Standalone connector interruptions use the standard **`ask_retry`** tool with `retry_context="during_connector"` and a configurable retry cap from **`CONNECTOR_RETRY_COUNT_MAX`** (default `3`). Connector retry output is formatted as an explicit spoken **`Ask: "..."`** so the agent resumes delivery audibly.
  - Langfuse prompt separation is explicit: standalone connectors use **`Connector_Prompt`** as their system prompt; non-terminal connectors above a module are **not** prepended to the first question agent. Merged connector **speech** is in that question’s **`introduction`**; behavioural guidance is compiled from Langfuse **`Connector_Instructions`** into **`{{connector_instructions}}`** on the module system prompt when delivery is merged.
  - First question agents in a module chain receive **only** the compiled module system prompt (no concatenated **`Connector_Prompt`** preamble). Langfuse **`agent_turn`** / intro **`system_prompt`** spans log that module prompt; **`connector_instructions_label`** is omitted unless **`connector_instructions`** was injected.
  - Frontend/debug observability now includes a **`connector_auto_handoff_injected`** custom event for synthetic connector handoff injection; the frontend no longer auto-downloads NDJSON on call end.
- **`flag_wait` gate modes** (`wrappers/pre_speak_gate_agent.py`, `tools/tools_wrapper_config.py`, `src/langfuse_factory.py`):
  - Behavioural and other non-role-play `flag_wait` questions now use **post-delivery gating**: the agent speaks the first prompt/question, the gate waits for a clean **`AgentTurnStarted` → `AgentTurnEnded`** with no `UserTurnStarted`, then emits **`TakeButtonAcknowledgemt`** and waits for **`TakeButtonAcknowledgementAck`**.
  - Role-play `flag_wait` remains **pre-speak gating**: the Take button is shown before the role-play scenario starts, preserving the prepare-then-begin UX for role-play segments.
  - For flagged behavioural delivery, interruptions before the Take button use `ask_retry` with **`during_connector`** semantics up to the connector retry cap. First questions with merged connectors retry the merged connector + question; later flagged questions retry the question intro itself.
  - After a post-delivery Take-button acknowledgement, the agent says **“Please go ahead with your answer.”** so the candidate gets an audible cue and silence nudge can arm again after the gate is lifted.
- **`conversation_history` on Langfuse trace output** (`src/logging/langfuse_tracing.py`, `src/memory.py`, `wrappers/guarded_llm_agent.py`, `agents/connector_agent.py`, `wrappers/silence_nudge_agent.py`, `wrappers/pre_speak_gate_agent.py`):
  - Every **`call_turn`** output (and standalone **`wait_flag`** / silence-nudge traces where applicable) now includes **`conversation_history`**: a running **`user:`** / **`agent:`** transcript built from merged Line **`event.history`** plus the inner **`LlmAgent`** local history (same merge as MongoDB **`conv_history`** and **`KEY_INTERVIEW_TRANSCRIPT`**).
  - Helpers: **`conversation_history_from_agent`**, **`refresh_conversation_history_on_env`** (stashes the latest transcript on call-scoped env for trace commit and TTS reconciliation).
  - **`end_turn_trace`**, connector **`log_intro_trace`**, **`log_silence_nudge_trace`**, and **`log_wait_flag_trace`** attach the field; TTS reconciliation preserves it via the **`_ENV_KEY_LAST_TRACE_FIELDS`** snapshot (same as **`global_memory`** / **`module_memory`**).
  - **Intro fallback:** when history is not yet merged at intro log time, **`log_intro_trace`** falls back to a single **`agent: "<intro text>"`** line from the spoken intro.
- **Intro trace memory (first `call_turn`)** (`src/logging/langfuse_tracing.py`, `agents/connector_agent.py`, `wrappers/guarded_llm_agent.py`):
  - **`log_intro_trace`** now logs live **`global_memory`** and **`module_memory`** from the connector or merged-intro question agent (previously omitted, so TTS reconciliation rewrote them as empty **`{}`**).
  - Intro traces also store **`_ENV_KEY_LAST_TRACE_FIELDS`** so reconciliation keeps memory and **`conversation_history`** on the first trace.
  - Merged first-question intro traces (`connector_intro_generation` / **`system_prompt`** children) record the same prompt label fields as **`agent_turn`** where applicable: **`prompt_label`**, **`tool_usage_label`**, **`acknowledgement_instructions_label`**, and **`connector_instructions_label`** (last only when non-empty). Standalone connector intros still log **`prompt_label`** only (`Connector_Prompt` or **`Connector_Prompt_Generative`**).
- **Clean transcript from streaming TTS chunks** (`src/memory.py`, `src/speech_text.py`):
  - **`interview_transcript_from_merged_history`** coalesces consecutive **`AgentTextSent`** / **`UserTextSent`** chunks into one line per speaker turn via **`join_speech_chunks`**, so **`conversation_history`** and **`KEY_INTERVIEW_TRANSCRIPT`** read as full utterances instead of one line per chunk.

### [1.0.2] — 2026-04-23

- **MongoDB session documents** (`svar_screener.user_sessions_updated`, `src/db/sessions.py`): new **`created_at`** and **`updated_at`** UTC fields. They are set when a row is first upserted on session start (`session_mode="new"`, or on insert in the resume upsert path via `$setOnInsert`). **`updated_at`** is refreshed on every handoff state dump (`update_session_state`).
- **Backfill script** `scripts/backfill_session_timestamps.py`: optional one-off migration that sets `created_at` and `updated_at` from each document’s `ObjectId` generation time (`ObjectId(_id).generation_time`). By default only documents missing either field are updated; use `--force` for all rows. Requires `MONGO_ENDPOINT` or `MONGODB_URI` (see script docstring).

### [1.0.1] — 2026-04-22

- New voice config
- Updated pre call handler
- More relevant acknowledgements

### [1.0.0] — 2026-04-21

Baseline for the **1.0.0** application release. Highlights of the current codebase:

- **Flow config** is resolved in order: Cartesia call metadata `flow_config` (temp file per call) → last successful `POST /api/config/load` → file fallback `company_configs/company_config_3.json` (`DEFAULT_CONFIG_PATH` in `main.py`).
- **FlowForge** configs are normalised automatically when any edge includes `from_node` / `to_node` (no query parameter required).
- **Module tools and wrappers** are driven by `tools/module_tools_wrappers.json`, including optional **`paraphrasing`**: listed module ids get Langfuse + LiteLLM **intro paraphrase** on connector / handoff paths (`src/question_intro_paraphrase.py`), not a `QuestionDeliveryAgent` wrapper in the default stack.
- **Handoff tools** use stable suffixed names (`next_question_<qid>`, `next_section_<nid>`) via `src/handoff_tool_names.py`, wrapped with **`acknowledgement_agent_handoff`** so the model passes a short spoken acknowledgement before the next agent speaks.
- **Observability**: Langfuse tracing (prompts + spans) and **Braintrust** tracing (sessions + traces via `src/logging/observability_tracing.py`), optional `flow.log` / `flow_branch.log`, default-on LiteLLM call logging to stderr (`LITELLM_CALL_LOG` to disable), and harness-facing **`AgentSendCustom`** events that echo input event type strings from `main.py`.
- **Sessions**: optional Mongo resume; **`GET /health`**, **`/api/config/*`**, and Aria-style **`/sessions/*`** debug HTTP + WebSocket log stream.

---

## Table of Contents

1. [Changelog](#changelog)
2. [Plain English glossary](#plain-english-glossary)
3. [Quick start](#quick-start)
4. [Installation & prerequisites](#installation--prerequisites)
5. [Running the server](#running-the-server)
6. [How a call flows through the system](#how-a-call-flows-through-the-system)
7. [Company flow config (JSON)](#company-flow-config-json)
8. [Which config file loads](#which-config-file-loads)
9. [Architecture overview](#architecture-overview)
10. [Agents and wrappers](#agents-and-wrappers)
    - [Silence nudge](#silence-nudge)
11. [Tools and handoffs](#tools-and-handoffs)
12. [Intro paraphrase (question delivery)](#intro-paraphrase-question-delivery)
13. [Langfuse prompts and tracing](#langfuse-prompts-and-tracing)
14. [Content policy fallback](#content-policy-fallback)
15. [Session resume (MongoDB)](#session-resume-mongodb)
16. [Environment variables](#environment-variables)
17. [HTTP API](#http-api)
18. [Repository layout](#repository-layout)
19. [Flow semantics reference](#flow-semantics-reference)
20. [Extending the system](#extending-the-system)
    - [Add a tool](#add-a-tool)
    - [Remove a tool](#remove-a-tool)
    - [Add a wrapper](#add-a-wrapper)
    - [Remove a wrapper](#remove-a-wrapper)
    - [Add a Langfuse variable](#add-a-langfuse-variable)
    - [Remove a Langfuse variable](#remove-a-langfuse-variable)
21. [Stress testing](#stress-testing)
22. [Further reading](#further-reading)

---

## Plain English Glossary

| Term | Meaning |
|------|---------|
| **Company config** | A JSON file listing **nodes** (connectors + modules), **edges** (who follows whom), and **start/end** nodes. Lives in `company_configs/`. |
| **Connector** | Speaks a short scripted intro, then hands off to the next step (or ends the call when it is the last node). |
| **Module** | An interview section containing one or more **questions**. Each question becomes its own `LlmAgent` with its own tool set. |
| **Handoff** | Moving to the next question or section via suffixed tools (`next_question_<qid>`, `next_section_<node_id>`) plus a spoken **`acknowledgement`**. The Line SDK preserves history across handoffs. |
| **Branching** | When a node has several outgoing edges, a `BranchDispatchAgent` picks the child based on `flow_routing` in global memory (set by `store_flow_routing`). |
| **Module type** | The category of a module (e.g. `ice_breaking`, `knock_out`, `role_play`). It determines which Langfuse prompt, tools, and wrappers are used. |
| **Effective module id** | `node.config["module_id"]` when set; otherwise `node.module_type`. This is the lookup key into `module_tools_wrappers.json` (and into the optional **`paraphrasing`** list for intro paraphrase). |
| **Intro paraphrase** | Optional LiteLLM line before the next question speaks (and on some connector paths), using the Langfuse “question delivery” prompt when the target module id is listed under **`paraphrasing`** in `module_tools_wrappers.json`. |
| **TTS-delivered response** | On each agent turn, Langfuse `call_turn.output.response` is reconciled to match audio the harness confirmed via **`AgentTurnEnded`**, not the full text the LLM streamed if the user barged in mid-TTS. |
| **`conversation_history`** | On each Langfuse trace output, a running transcript (`user:` / `agent:` lines) merged from SDK history and the inner agent’s local history; streaming TTS chunks are coalesced with **`join_speech_chunks`** into one line per speaker turn. |
| **Langfuse session** | All traces for one Cartesia call share **`session_id`** (typically `agent_call_id`), grouped in the Langfuse Sessions UI. |

---

## Quick Start

```bash
# 1. Install dependencies
uv sync

# 2. Environment variables
# Create a `.env` file in the project root (see "Environment variables" below).

# 3. Run locally
uv run python main.py

# 4. Production-style (HTTP server)
uv run uvicorn main:app.fastapi_app --host 0.0.0.0 --port 8001
```

**Minimum required variables:** `OPENAI_API_KEY`, `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`. (`OPENAI_MODEL` defaults to `gpt-5.4-mini`.)

---

## Installation & Prerequisites

- **Python** ≥ 3.10 (`.python-version` pins the exact version).
- **`uv`** (recommended) or `pip`. Run `uv sync` to install all transitive dependencies declared in `pyproject.toml`.
- **Langfuse project** with prompts whose names and labels match `prompts/langfuse_prompts.py`.
- **Cartesia Line SDK** — pinned as **`cartesia-line==0.2.10`** in `pyproject.toml` (install with `uv sync`).
- **Optional:** MongoDB for session resume; `CARTESIA_API_KEY` to fetch playground call metadata.

---

## Running the Server

| Command | Purpose |
|---------|---------|
| `uv run python main.py` | Local dev using the Line SDK's built-in runner |
| `uv run uvicorn main:app.fastapi_app --host 0.0.0.0 --port 8001` | Production HTTP + Line app |
| `PORT=8001 uv run python run_with_chat_api.py` | Production server + `/v1` chat-completions API, manual chat UI at `/ui/`, and Line `/chats` + `/ws`. For **`cartesia_chat_simulator`**, set `CARTESIA_APP_BASE=http://127.0.0.1:8001` and `CARTESIA_TRANSPORT=http`. |

CORS (`GET`, `POST`, `DELETE`) is enabled for all origins in `main.py`. The config and sessions API routers are mounted automatically.

---

## How a Call Flows Through the System

1. **Cartesia** starts a call; `main.py`'s `get_agent` resolves the [company config to load](#which-config-file-loads).
2. **`build_flow_agent_from_langfuse`** (`src/langfuse_factory.py`) walks the graph from `start_node` via `ensure()`:
   - **Single outgoing edge** → linear handoff to the child agent.
   - **Multiple outgoing edges** → `BranchDispatchAgent` + routing keys derived from `decision_points`.
   - **Terminal connector** (no outgoing edges, e.g. interview conclusion) → still built so the previous module's last question has a `next_section` target and the call can close cleanly.
3. The root agent is wrapped with `DurationAwareAgent`, `SilenceNudgeAgent`, and `_SessionTracingWrapper` (Langfuse session ID on persistent **`AgentEnv`**, optional Cartesia call metadata, resume metadata, **TTS reconciliation** on `AgentTurnEnded`). `SilenceNudgeAgent` runs a **post-TTS** duplex-quiet watch before counting silence (see [Silence nudge](#silence-nudge)). For harness-driven runs, matching input events also yield **`AgentSendCustom`** with `metadata.type` set to the event type string (see `main.py`).
4. **Each user turn** travels through optional guards, relevance checks, the inner `LlmAgent`, and any tool calls or handoffs.

**`get_agent` extras:** If `agent_call_id` is missing or `"unknown"`, call metadata is stubbed for local chat; otherwise the app may **`GET /agents/calls/{agent_call_id}`** (Cartesia Calls API) to attach deployment fields to traces. When `user_id` or `project_id` is absent in metadata, defaults are generated so Mongo upserts still get a stable `user_id_project_id` key for playground-style testing.

---

## Company Flow Config (JSON)

Files live in `company_configs/`. The repository default is `company_configs/role_play_magnolias.json` (`DEFAULT_CONFIG_PATH` in `main.py`); other sample flows (e.g. `TP_DynamicFlow2.json`, `company_config_3.json`) may live beside it.

### Top-level fields

| Field | Purpose |
|-------|---------|
| `flow_id`, `version` | Identity |
| `company_context` | Injected into prompts (`company_name`, `industry`, `role`, `location`, `job_description`) |
| `agent_capabilities` | Agent persona and languages; also injected into prompts |
| `nodes` | Map of `node_id → node object` |
| `edges` | List of edge objects (`from`, `to`, `decision_points`) |
| `start_node`, `end_node` | Graph entry and nominal exit |

### Node types

**Connector node** (`type: "connector"`):
```json
{
  "node_id": "intro_connector",
  "type": "connector",
  "module_type": "connector",
  "module_name": "Introduction",
  "delivery": {
    "content": "Hello, welcome to the interview...",
    "delivery_mode": "verbatim"
  }
}
```

**Module node** (`type: "module"`):
```json
{
  "node_id": "knock_out_module",
  "type": "module",
  "module_type": "knock_out",
  "module_name": "Knock-Out Questions",
  "config": {
    "questions": {
      "KO_001": {
        "content": {
          "question_text": "Are you eligible to work in this country?",
          "memory_key": "KO_001",
          "delivery_mode": "stylistic"
        },
        "control": {
          "criticality": "critical",
          "followup": { "rubrics": { "1": "Eligible", "0": "Not eligible" } }
        }
      }
    }
  }
}
```

For **`module_type` `role_play`**, each question’s **`content`** may set **`tts_voice_id`** or **`voice_id`** to a Cartesia voice UUID. If omitted, the built-in default **`DEFAULT_ROLE_PLAY_TTS_VOICE_ID`** in **`src/langfuse_factory.py`** is used. The app emits **`AgentUpdateCall`** so TTS switches for that question and restores **`voice_config.TTS_VOICE_ID`** after handoff.

### Edge format

```json
{
  "from": "screening_module",
  "to": "qualified_connector",
  "decision_points": [
    { "label": "QUALIFIED_PATH", "content": ["KO_001"], "evaluation": { "KO_001": 1 } }
  ]
}
```

`decision_points[].content` lists question IDs to activate in the next module. `evaluation` maps question `memory_key` values to the branch condition value.

### Module tools & wrappers

Tools and wrapper stacks are **not** in the flow JSON. They come from `tools/module_tools_wrappers.json`, keyed by the node's **effective module id** (`node.config["module_id"]` or `node.module_type`).

### FlowForge compatibility

Configs produced by FlowForge use `from_node`/`to_node` instead of `from`/`to`. **`POST /api/config/load`** inspects the payload: if any edge contains `from_node`, the body is transformed with `flowforge_to_cartetia()` in `src/api/transform.py` before validation and storage (no query flag required). The Aria session helpers apply the same rule when loading config from JSON bodies.

---

## Which Config File Loads

`get_agent` in `main.py` picks the flow in this priority order:

1. **Call metadata** — `flow_config` field on the Cartesia `CallRequest.metadata` (written to a temp file and used for that call only).
2. **API** — The last successfully loaded `POST /api/config/load` (stored in `src/api/config_store.py`).
3. **File fallback** — `DEFAULT_CONFIG_PATH` in `main.py` (defaults to `company_configs/role_play_magnolias.json`).

---

## Architecture Overview

**Canonical references:**

- [`docs/General_Architecture.md`](docs/General_Architecture.md) — vendor-neutral orchestrator design (flow graph, build/runtime, wrappers, tools, memory).
- [`docs/Architecture_doc.md`](docs/Architecture_doc.md) — Cartesia Line specifics: every tool and wrapper (arguments, memory keys, outputs), events/`run_filter`, Langfuse tracing, MongoDB resume, frontend custom events, and an end-to-end walkthrough.

The summary below matches **`Architecture_doc.md`**; use both docs for day-to-day navigation in the repo.

```
main.py
├── get_agent()               ← resolves config, builds agent, wraps for session
│   └── build_flow_agent_from_langfuse()     [src/langfuse_factory.py]
│       ├── load_company_config()            [src/config/loader.py]
│       ├── prefetch_runtime_llm_prompts()   ← guard, tool, delivery prompts from Langfuse
│       ├── make_global_memory()             [src/memory.py]
│       └── ensure(node_id)                 ← memoized recursive builder
│           ├── ConnectorNode (non-terminal) → skipped at runtime; delivery merged into first question agent
│           ├── ConnectorNode (terminal) → AutoHandoffConnectorAgent
│           ├── ModuleNode (1 edge) → chain of LlmAgents via _build_module_chain_langfuse()
│           └── ModuleNode (N edges) → BranchDispatchAgent + N child chains
│
├── DurationAwareAgent        ← records user speak duration
├── SilenceNudgeAgent         ← post-TTS duplex-quiet watch, then silence nudge
└── _SessionTracingWrapper    ← session_id on AgentEnv; TTS reconcile on AgentTurnEnded; flush on CallEnded
```

**Key source locations:**

| Component | Path |
|-----------|------|
| Agent builder | `src/langfuse_factory.py` |
| Config types | `src/config/types.py` |
| Config loader | `src/config/loader.py` |
| Routing logic | `src/flow/decision.py`, `topology.py`, `branch_labels.py` |
| Memory | `src/memory.py` |
| Observability | `src/logging/observability_tracing.py`, `src/logging/langfuse_tracing.py`, `src/logging/braintrust_tracing.py`, `src/logging/flow_logger.py`, `src/logging/litellm_call_log.py` |
| Handoffs & intro paraphrase | `src/acknowledgement_agent_handoff.py`, `src/question_intro_paraphrase.py`, `src/handoff_tool_names.py` |
| DB | `src/db/sessions.py`, `src/db/serialize.py` |
| HTTP API | `src/api/router.py`, `src/api/sessions.py` |
| General architecture | `docs/General_Architecture.md` |
| Cartesia architecture | `docs/Architecture_doc.md` |

**Session-level wrapper order** (platform events, outermost first): `_SessionTracingWrapper` → `SilenceNudgeAgent` → `DurationAwareAgent` → flow agent chain (`main.get_agent`). Per-question stacks are configured in `tools/module_tools_wrappers.json` (see [Wrapper application order](#wrapper-application-order) and §1.7 / §2.2 in the architecture doc).

---

## Agents and Wrappers

### Agent types

| Agent | File | Role |
|-------|------|------|
| `AutoHandoffConnectorAgent` | `agents/connector_agent.py` | **Terminal connectors only**: speaks closing delivery; `next_section` / `end_call`. Non-terminal connector nodes have no agent; delivery is merged into the following module's first question. |
| `BranchDispatchAgent` | `wrappers/branch_dispatch_agent.py` | Reads `global_memory["flow_routing"]` and routes to the matching child agent. |
| `GuardedLlmAgent` | `wrappers/guarded_llm_agent.py` | Runs the input guard before each user turn; falls back on content-policy errors; writes session state to Mongo on structural handoffs. |
| `RelevanceGatedAgent` | `wrappers/relevance_gated_agent.py` | Batches partial transcript and classifies relevance before passing to the inner agent (used for `form_assist` nodes). |
| `QuestionDeliveryAgent` | `wrappers/question_delivery_agent.py` | Legacy wrapper (not used in the default `module_wrappers` stacks). Spoken intro variation is handled by **intro paraphrase** (`src/question_intro_paraphrase.py`) when a module id is listed under **`paraphrasing`** in `module_tools_wrappers.json`. |
| `DurationAwareAgent` | `wrappers/duration_aware_agent.py` | Records user speaking duration on `UserTurnEnded`; written to `module_memory`. |
| `PreSpeakGateAgent` | `wrappers/pre_speak_gate_agent.py` | Waits for a `UserCustomSent` acknowledgement from the frontend before first speak (`flag_wait` control). |
| `SilenceNudgeAgent` | `wrappers/silence_nudge_agent.py` | After agent TTS ends, waits until neither agent nor user is speaking, then **`SILENCE_NUDGE_SECONDS`** of quiet; nudges via **`GuardedLlmAgent`** (`silence_timeout` / `ask_retry`) or fixed TTS. See [Silence nudge](#silence-nudge). |

### Silence nudge

`SilenceNudgeAgent` wraps the flow **outside** `DurationAwareAgent` (see [Architecture overview](#architecture-overview)). When the agent has spoken (`AgentSendText`) and Cartesia emits **`AgentTurnEnded`**:

1. **Forward** the event through the inner stack (TTS reconciliation, `agentstoppedspeaking`, etc.).
2. **Post-TTS watch** (`_post_tts_silence_watch_and_maybe_nudge`): poll until `_agent_speaking` and `_user_speaking` are both false (duplex quiet).
3. **`asyncio.sleep(SILENCE_NUDGE_SECONDS)`** — same fixed timeout as before; not scaled by question length.
4. Re-check duplex quiet, then deliver a nudge (LLM delegate or **`SILENCE_NUDGE_TEXT`**).

The watch is **awaited inside** `process(AgentTurnEnded)` (not a detached background task). **`UserTurnStarted`** is handled only via **`cancel_filter`** (see `main.py`): it cancels the in-flight task and, through **`make_silence_nudge_cancel_filter`**, calls **`on_user_turn_started()`** so `_user_speaking` and `_arm_on_turn_end` stay correct without starting a full agent turn. Logs use the `cartesia.silence` logger; set **`SILENCE_LOG_LEVEL=DEBUG`** for detail (look for **`silence_user_turn_started`** on barge-in).

### Wrapper application order

`module_wrappers` in `module_tools_wrappers.json` lists wrappers **outermost first**. `wrap_module_question_agent()` in `tools/tools_wrapper_config.py` applies them inside-out, so the first entry in the list is the outermost wrapper in the final stack. Only **`GuardedLlmAgent`** and **`RelevanceGatedAgent`** are implemented for module questions today.

**Example** — `knock_out` (default file):
```
GuardedLlmAgent   ← outermost and innermost module wrapper
  └── LlmAgent
```

**Current wrapper stacks** (from `module_tools_wrappers.json`):

| Module type | Wrapper stack (outer → inner) |
|-------------|-------------------------------|
| `ice_breaking`, `knock_out`, `behavioural`, `language`, `role_play`, `q_and_a`, `company_introduction`, `section_introduction`, `interview_conclusion` | `GuardedLlmAgent` |
| `form_assist` | `RelevanceGatedAgent` → `GuardedLlmAgent` |

**`paraphrasing`** (optional top-level array in the same JSON) lists **module ids** (same strings as keys in `module_tools`) for which an **intro paraphrase** LLM run is enabled on connector `CallStarted` and on **`acknowledgement_agent_handoff`** transitions. Default: `["ice_breaking", "knock_out"]`.

`PreSpeakGateAgent` is applied separately in the factory when `control.flag_wait` is set on a question, and is not configured through `module_tools_wrappers.json`.

---

## Tools and Handoffs

### Loopback tools

Tools are assembled by `assemble_module_tools()` in `tools/tools_wrapper_config.py` from the `module_tools` table in `module_tools_wrappers.json`.

| Tool | File | Role |
|------|------|------|
| `ask_followup` | `tools/ask_followup.py` | Generates a follow-up question via LiteLLM; increments `followup_count` in `module_memory`. |
| `ask_retry` | `tools/ask_retry.py` | After-question retries: LiteLLM clarification; increments `retry_count`. With `retry_context='during_connector'` (merged connector on first question): fixed instructions to repeat connector + question scripts; increments `connector_retry_count` (no connector-phase tool LLM). |
| `ask_retry_role_play` | `tools/ask_retry_role_play.py` | Role-play only: increments `role_play_retry_count` (no tool-side LLM); returns fixed guidance or a handoff instruction when limits are exceeded. |
| `accept_candidate_question` | `tools/accept_candidate_question.py` | Accepts a candidate Q&A question (`q_and_a` modules). |
| `check_user_speaking_duration` | `tools/check_user_speaking_duration.py` | Reads speak duration from `module_memory` for language assessment modules. |
| `store_candidate_info` | `tools/store_candidate_info.py` | Writes candidate data fields into `global_memory`. |
| `store_flow_routing` | `tools/store_flow_routing.py` | Sets a `flow_routing` key in `global_memory` for `BranchDispatchAgent`. Added automatically when a question has `memory_key` and `flow_routing` is not disabled. |
| `report_role_play_goal` | `tools/report_role_play_goal.py` | Role-play only: records `goal_number` and `reason` for Langfuse analytics; returns an empty string (no effect on dialogue). |
| `end_call` | Line SDK | Terminates the call; available on connector nodes and modules that list it. |

**Current tool assignment** (from `module_tools_wrappers.json`):

| Module type | Tools |
|-------------|-------|
| `ice_breaking` | `ask_followup`, `ask_retry`, `store_candidate_info` |
| `knock_out` | `ask_followup`, `ask_retry` |
| `role_play` | `ask_retry_role_play`, `report_role_play_goal` |
| `behavioural` | `ask_followup`, `ask_retry` |
| `language` | `ask_followup`, `check_user_speaking_duration`, `ask_retry` |
| `q_and_a` | `accept_candidate_question` |
| `company_introduction`, `section_introduction`, `interview_conclusion`, `form_assist` | *(none)* |

### Handoff tools

`next_question_<qid>` and `next_section_<node_id>` (sanitized suffixes; see `src/handoff_tool_names.py`) are **not** listed in `module_tools_wrappers.json`. The factory appends **`acknowledgement_agent_handoff`** (`src/acknowledgement_agent_handoff.py`) for each transition: the model supplies a short **`acknowledgement`** string, optional **intro paraphrase** runs when the target module id is in **`paraphrasing`**, then the next agent speaks. Legacy bare names `next_question` / `next_section` are still recognised where applicable.

---

## Intro paraphrase (question delivery)

When a module’s **effective module id** appears in the **`paraphrasing`** array in `tools/module_tools_wrappers.json`, the app may run a LiteLLM completion using the Langfuse prompt referenced by **`QUESTION_DELIVERY_AGENT_PROMPT`** / **`LABEL_QUESTION_DELIVERY_AGENT`** in `prompts/langfuse_prompts.py` (default name `Pre_Knock_Out_Intro_Agent`, label `production`). Implementation: **`src/question_intro_paraphrase.py`** (`IntroParaphraseToolConfig`), invoked from **`acknowledgement_agent_handoff`** and from **`AutoHandoffConnectorAgent`** before the first question in the following module.

| Setting | Source |
|---------|--------|
| Langfuse prompt name | `QUESTION_DELIVERY_AGENT_PROMPT` |
| Langfuse label | `LABEL_QUESTION_DELIVERY_AGENT` |
| LLM model | `OPENAI_DYNAMIC_INTRO_MODEL`, falling back to `OPENAI_MODEL` |
| Temperature | `DYNAMIC_INTRO_TEMPERATURE` (default: `0.0`) |

**Typical template variables** include `module_type`, `planned_question` / `question`, `first_question_flag`, `acknowledgement`, and transcript-related fields; `context_type` is aligned with **`full_transcript`** for template compatibility (see comments in `prompts/langfuse_prompts.py`).

After a paraphrased line is spoken, a short **reframe note** may be appended to the guarded module system prompt so the model stays aligned with the underlying question goal.

---

## Langfuse Prompts and Tracing

### Prompt management

All prompt names and labels are declared in **`prompts/langfuse_prompts.py`** — the single source of truth. The factory fetches prompts via `get_prompt_from_langfuse(name, label)` (cached per `(name, label)` pair) and compiles them with config variables.

**Prompt registry:**

| Category | Prompt name constant | Langfuse name | Label constant |
|----------|---------------------|---------------|----------------|
| Input guard | `GUARD_PROMPT_CLASSIFY` | `Guardrails_classifier_prompt` | `LABEL_GUARD_CLASSIFY` |
| Role-play guard | `GUARD_PROMPT_CLASSIFY_ROLE_PLAY` | `Guardrails_classifier_role_play` | `LABEL_GUARD_CLASSIFY_ROLE_PLAY` |
| Relevance gate | `RELEVANCE_GUARD_PROMPT_CLASSIFY` | `Form_Helper_Relevance_Classifier` | `LABEL_RELEVANCE_GUARD_CLASSIFY` (`latest`) |
| Connector | `CONNECTOR_PROMPT` | `Connector_Prompt` | `LABEL_CONNECTOR` |
| Connector generative | `CONNECTOR_PROMPT_GENERATIVE` | `Connector_Prompt_Generative` | `LABEL_CONNECTOR_GENERATIVE` |
| Merged connector instructions (module) | `CONNECTOR_INSTRUCTIONS_PROMPT` | `Connector_Instructions` | `LABEL_CONNECTOR_INSTRUCTIONS` |
| Question delivery | `QUESTION_DELIVERY_AGENT_PROMPT` | `Pre_Knock_Out_Intro_Agent` | `LABEL_QUESTION_DELIVERY_AGENT` |
| `ice_breaking` module | `MODULE_PROMPT_ICE_BREAKING` | `Ice_breaking_prompt` | `LABEL_MODULE_ICE_BREAKING` |
| `knock_out` module | `MODULE_PROMPT_KNOCK_OUT` | `Screening_prompt` | `LABEL_MODULE_KNOCK_OUT` |
| `behavioural` module | `MODULE_PROMPT_BEHAVIOURAL` | `SIOD_prompt` | `LABEL_MODULE_BEHAVIOURAL` |
| `language` module | `MODULE_PROMPT_LANGUAGE` | `FS_prompt` | `LABEL_MODULE_LANGUAGE` |
| `q_and_a` module | `MODULE_PROMPT_Q_AND_A` | `QnA_Prompt` | `LABEL_MODULE_Q_AND_A` |
| `role_play` module | `MODULE_PROMPT_ROLE_PLAY` | `RolePlay Prompt` | `LABEL_MODULE_ROLE_PLAY` (`production`) |
| Tool usage block | `TOOL_PROMPT_FOLLOWUP_RETRY_USAGE` | `Tools/Followup_Retry_Tool_Usage` | `LABEL_TOOL_USAGE` |
| Generative followup | `TOOL_PROMPT_GENERATIVE_FOLLOWUP` | `Tools/Generative_Followup` | `LABEL_TOOL_GENERATIVE_FOLLOWUP` |
| Selective followup | `TOOL_PROMPT_SELECTIVE_FOLLOWUP` | `Tools/Selective_Followup` | `LABEL_TOOL_SELECTIVE_FOLLOWUP` |
| Retry tool | `TOOL_PROMPT_RETRY` | `Tools/Retry_Tool` | `LABEL_TOOL_RETRY` (`latest`) |
| Role-play goal tool (description) | `TOOL_PROMPT_ROLE_PLAY_GOAL_REPORT` | `Tools/Role_Play_Goal_Report` | `LABEL_TOOL_ROLE_PLAY_GOAL_REPORT` (`production`) |
| Role-play goal tool usage (module) | `TOOL_PROMPT_ROLE_PLAY_GOAL_USAGE` | `Tools/Role_Play_Goal_Tool_Usage` | `LABEL_TOOL_ROLE_PLAY_GOAL_USAGE` (`production`) |
| Role-play retry tool usage (module) | `TOOL_PROMPT_ROLE_PLAY_RETRY_USAGE` | `Tools/Role_Play_Retry_Tool_Usage` | `LABEL_TOOL_ROLE_PLAY_RETRY_USAGE` (`production`) |

**Role-play segments** are fetched from Langfuse at paths `RolePlay/<folder>/persona`, `.../data`, `.../goals`, using `LABEL_ROLE_PLAY_SEGMENTS` (same value as `LABEL_MODULE_ROLE_PLAY`, currently `production`). Folder names are mapped in `ROLE_PLAY_SCENARIO_ID_TO_FOLDER` in `prompts/langfuse_prompts.py` (scenario ids `RP_0001` … `RP_0008` at time of writing). The compiled `RolePlay Prompt` should include `{{goal_milestone_tool_usage}}` (from `Tools/Role_Play_Goal_Tool_Usage`) and `{{role_play_retry_tool_usage}}` (from `Tools/Role_Play_Retry_Tool_Usage`).

### Module prompt variables

Module prompts are compiled with variables listed per `module_type` in `prompts/module_prompt_variables.json`. The values are built by `collect_module_variable_values()` in `prompts/module_prompt_variable_values.py`. For the **first question** when a **merged connector** is spoken, the app may inject a non-empty **`connector_instructions`** string compiled from Langfuse **`Connector_Instructions`** (`CONNECTOR_INSTRUCTIONS_PROMPT` / `LABEL_CONNECTOR_INSTRUCTIONS` in `prompts/langfuse_prompts.py`); add **`{{connector_instructions}}`** to module templates where needed. The spoken connector script itself is **`introduction`** (merged delivery text), not part of the module system prompt body.

Common variables available across module types:

| Variable | Source |
|----------|--------|
| `persona` | `agent_capabilities.persona` + languages |
| `languages` | `agent_capabilities.languages` |
| `company_context` | `company_context` fields |
| `module_name` | Node `module_name` |
| `question_text` | `content.question_text` |
| `tool_usage` | Compiled `Tools/Followup_Retry_Tool_Usage` from Langfuse |
| `goal_milestone_tool_usage` | `role_play` only: compiled `Tools/Role_Play_Goal_Tool_Usage` from Langfuse |
| `role_play_retry_tool_usage` | `role_play` only: compiled `Tools/Role_Play_Retry_Tool_Usage` from Langfuse |
| `memory_key` | `content.memory_key` |
| `rubrics` | `control.followup.rubrics` |
| `delivery_mode` | `content.delivery_mode` |
| `max_duration_seconds` | `control.time_constraints.max_duration_seconds` |
| `criticality` | `control.criticality` |

### Tracing

Tracing is handled in `src/logging/observability_tracing.py`, which mirrors every span to **Langfuse** (`src/logging/langfuse_tracing.py`, v4 client) and **Braintrust** (`src/logging/braintrust_tracing.py`) when each backend is enabled. By default both are on; set `LANGFUSE_TRACING=false` or `BRAINTRUST_TRACING=false` to disable one. See also [Cartesia observability](https://docs.cartesia.ai/line/infrastructure/observability) and [Events](https://docs.cartesia.ai/line/sdk/events) (`AgentSendText` vs `AgentTextSent`).

#### Braintrust (sessions / traces / spans)

Uses the same semantics as Langfuse above:

| Concept | Langfuse | Braintrust |
|---------|----------|------------|
| **Session** | `session_id` on every trace | `call.session` root task span + `metadata.session_id` (export id parents all turns) |
| **Trace** | One `call_turn` trace per user turn | One `call_turn` **task** span per turn (sibling under session) |
| **Span** | `input_guard`, `agent_turn`, tools, MongoDB, etc. | Nested spans: `function`, `llm`, `tool` by step type |

Set `BRAINTRUST_API_KEY` and optionally `BRAINTRUST_PROJECT` (default `nextgen-cartetia`). `start_call_session` / `end_call_session` run on `call_started` / `call_ended` in `main.py`.

#### Sessions and env

- One **Langfuse session** per call: `session_id` = Cartesia `agent_call_id` when present, else a generated UUID (`call_<uuid>`).
- **`TRACE_TAG`** is attached to traces only when set to `DEV` or `PROD` in `.env`.
- **`LANGFUSE_BASE_URL`** is accepted and copied to **`LANGFUSE_HOST`** if needed (SDK reads `LANGFUSE_HOST`).
- Trace metadata merges **Cartesia `call_metadata`** (from the Calls API) and **`user_id_project_id`** when set on env.
- **`_SessionTracingWrapper`** (`main.py`) binds `session_id` / metadata on the call-scoped **`AgentEnv`** (`langfuse_env=env` from `get_agent`) and passes that same env into the agent chain. Line’s harness passes a **new `TurnEnv()` per event**; Langfuse refs and deferred `.end()` state must not live only on ephemeral turn envs or **Sessions** and **TTS reconciliation** break.

#### Trace types

| Trace / span name | When | Input / output highlights |
|-------------------|------|---------------------------|
| **`call_turn`** | Each user turn (`UserTurnEnded` → agent reply) | **Input:** user text + `agent_name`. **Output:** `response` (TTS-delivered), `global_memory`, `module_memory`, `conversation_history`, `classification`, optional `classification_reason`, `duration_ms` (user stop → first agent speech). |
| **`call_turn`** (input `(silence timeout)`) | Server silence delegate in **`GuardedLlmAgent`** | Synthetic user input via **`SILENCE_TIMEOUT_TRACE_INPUT`**; `classification` = `silence_timeout`. If the candidate speaks before this turn finishes, **`ensure_turn_trace_for_user_input`** abandons the synthetic turn and starts a fresh `call_turn` with real user text. |
| **`call_turn`** (silence nudge output) | After post–TTS duplex quiet + `SILENCE_NUDGE_SECONDS` | Standalone `call_turn` from **`log_silence_nudge_trace`** (fixed-TTS nudge path); empty user input; `response` = nudge text; `conversation_history` when available; `nudge_count` / `timeout_seconds` on output and metadata. |
| **`wait_flag` span on `call_turn` trace** | First speak after Take-button ack (`PreSpeakGateAgent`) | Span name `wait_flag`, trace name `call_turn`; empty user input; output includes `response`, `agent_name`, `global_memory`, `module_memory`, `conversation_history`, `duration_ms`. |
| Connector intro | `CallStarted` / `log_intro_trace` | `call_turn` with empty user input; **output** includes `global_memory`, `module_memory`, and `conversation_history` (intro-text fallback if history not merged yet); may defer `.end()` until `AgentTurnEnded`. Child spans **`agent_turn`** via the same `start_agent_turn_span` / `finish_agent_turn_trace` path as user turns (`llm_usage=None`, no tokens/cost), **`system_prompt`**, and optional **`connector_intro_generation`** when generative intro LLM ran at build time. Label fields match merged module intros where applicable. |
| Role-play opening | First speak on role-play question (`log_question_delivery_trace`) | `call_turn` with empty user input and **`question_delivery`** child; when the opener was generated at build time, nested **`role_play_opening_generation`** logs tokens/cost and measured LLM **`duration_ms`** (`build_time: true`); trace **`duration_ms`** stays 0. |
| **`question_delivery_generation`** | Intro paraphrase LiteLLM | Nested under `call_turn` when possible. |

Child spans under `call_turn` include **`input_guard`** (+ `input_guard_generation`), **`agent_turn`** (main LLM stream, tokens/cost), **tool** observations (`ask_followup` / `ask_retry` as generations with nested `*_generation`), and Mongo I/O spans.

**Prompt labels on spans:** wherever a span logs prompt text (`input.prompt`, `output.prompt`, or nested generation input), the same observation also records **`prompt_label`** — the Langfuse label from `prompts/langfuse_prompts.py` used to fetch that template. Main **`agent_turn`** spans additionally include **`tool_usage_label`** and **`acknowledgement_instructions_label`** for snippets compiled into module system prompts, plus **`connector_instructions_label`** only when **`connector_instructions`** was injected (merged first question). **`prompt_label`** on module **`agent_turn`** spans refers to the module-type prompt only (not **`Connector_Prompt`**). Use these fields in Langfuse evals to compare behaviour across prompt versions without parsing full prompt bodies.

#### TTS-aligned `response` (barge-in safe)

The LLM may finish streaming before TTS finishes playing. If the user interrupts, Langfuse must not log the full generated script as what was spoken.

1. **`end_turn_trace`** (or **`log_intro_trace`** on connector intro) commits the turn: writes output (initially the LLM stream for user turns, joined via **`join_speech_chunks`**), snapshots **`global_memory` / `module_memory` / `classification` / `conversation_history`** to env, and **defers** `root.end()` until TTS is known.
2. On **`AgentTurnEnded`**, **`extract_tts_delivered_text`** reads what audio was confirmed:
   - Prefer **`event.history`** `AgentTextSent` chunks since `AgentTurnStarted` (Line restores whitespace from buffered `AgentSendText`), joined with **`join_speech_chunks`**.
   - Else raw **`event.content`** (compact TTS confirmations), also joined with **`join_speech_chunks`**.
   - Leading Cartesia **`<speed ratio="…"/>`** SSML from **`SpeedWrapper`** is stripped via **`strip_tts_speed_ssml_prefix`** before logging.
3. **`reconcile_last_trace_with_tts_delivery`** rewrites `response` with proper spacing (via **`align_delivered_spacing`** against the streamed reference when needed), strips speed SSML from both delivered and streamed text, merges the field snapshot so **`global_memory`**, **`module_memory`**, and **`conversation_history`** stay intact, sets **`interrupted`** metadata when truncated, stores **`llm_streamed_response`** for the full LLM text, then calls **`root.end()`**.
4. Fallbacks: **`end_pending_trace_safely`** on the next `start_turn_trace` or on **`CallEnded`** if `AgentTurnEnded` never arrives.

**Eval / filter fields on interrupted `call_turn` traces:**

| Field | Meaning |
|-------|---------|
| `interrupted` | `true` when delivery was shorter than the LLM stream |
| `llm_streamed_response` | Full text the model produced (when truncated) |
| `tts_delivered_chars` / `llm_streamed_chars` | Metadata for dashboards |
| Trace tags | Only env `TRACE_TAG=DEV` or `TRACE_TAG=PROD` is propagated (no runtime-added tags) |

#### `conversation_history` transcript

Built by **`conversation_history_from_agent`** → **`merged_event_to_interview_transcript`** (`src/memory.py`):

- Merges **`event.history`** with the inner **`LlmAgent`** **`_local_history`** (same rules as Mongo **`conv_history`** persistence).
- **`interview_transcript_from_merged_history`** emits chronological **`user:`** / **`agent:`** lines; consecutive **`UserTextSent`** / **`AgentTextSent`** chunks from streaming TTS are coalesced with **`join_speech_chunks`** so one spoken turn is one line with readable spacing.
- **`refresh_conversation_history_on_env`** updates the call-scoped env before **`end_turn_trace`** so reconciliation and late commits see the latest transcript.
- **Connector intro:** **`log_intro_trace`** receives live memory from the connector or merged-intro question agent and uses merged history when **`CallStarted`** history is available; otherwise **`agent: "<intro>"`** from the spoken intro text. Standalone connectors log **`Connector_Prompt`** / **`Connector_Prompt_Generative`** via **`prompt_label`** only; merged module intros attach the same module label set as **`agent_turn`** on child spans (see table above).

#### Other tracing notes

- **Silence preemption:** when a `(silence timeout)` `call_turn` is still open and a real **`UserTurnEnded`** arrives, **`abandon_current_turn_trace`** ends the synthetic trace without TTS reconciliation (nested spans get `[abandoned]` output) so the next trace records actual user speech.
- `langfuse_flush()` runs on **`CallEnded`** (after any pending trace is finalized).
- **`UserCustomSent`** is stripped from event history before the inner agent runs (`main.py`) so older `LlmAgent` history builders do not warn on unknown event types.
- Set **`LANGFUSE_PROMPTS_DUMP_FILE`** to dump all compiled prompts to a file at agent build time.

---

## Content Policy Fallback

When LiteLLM raises a content-policy error, the app calls Langfuse **`Tools/Retry_Tool`** directly with `classification=injection` (same prompt variables as `ask_retry`: `user_response`, `last_agent_text`, `flow_structure`, `information_available_to_agent`, etc.). Set `CONTENT_POLICY_FALLBACK_MESSAGE` to force a fixed line; set `CONTENT_POLICY_FALLBACK_USE_RETRY_LLM=0` to skip the tool LLM and use the built-in default (`"Please stick to the current question!"`).

| Location | Behaviour |
|----------|-----------|
| `GuardedLlmAgent` (inner `LlmAgent`) | Speaks Retry_Tool injection line. If `retry_count < retry_count_max`, increments counter. If at or above max and a `next_agent` exists, appends a one-time urgent instruction to call `next_question` / `next_section`. |
| `AutoHandoffConnectorAgent` | Same Retry_Tool injection fallback on connector LLM paths. |
| `ask_followup` / `ask_retry` | On tool LLM content-policy error, returns injection retry line; increments `retry_count`. |
| `input_guard` | Classified as `injection` / `content_policy`. |
| `relevance_guard` | Batch treated as `ignore`. |

---

## Session Resume (MongoDB)

When `user_id` and `project_id` are present in call metadata, the app forms `user_id_project_id` as the session key.

**Collection:** `{MONGO_DB_NAME}.{MONGO_COLLECTION_NAME}` (see `src/db/sessions.py`; e.g. `svar_screener.user_sessions_updated`).

**New call:** an entry is upserted with `session_mode="new"`. The document includes **`created_at`** and **`updated_at`** (same UTC timestamp at insert). When a caller starts a **resume** and the upsert path inserts a new row, those fields are set with `$setOnInsert` so existing rows keep their original `created_at`.

**State dumps:** each handoff snapshot write (`update_session_state`) updates **`updated_at`** to the current UTC time; **`created_at`** is unchanged.

**Backfill (legacy rows):** use `python scripts/backfill_session_timestamps.py` to populate or repair `created_at` / `updated_at` from `ObjectId(_id).generation_time` (add `--force` to overwrite all documents). See the script’s `--help` and docstring.

**Resume:** if the last element of `state` (a list of handoff snapshots) contains a valid `node_id`, the app:
1. Rewrites `start_node` in the config to `state.node_id`.
2. Trims question IDs from the resume question onward (`src/flow/resume_config_trim.py`).
3. Rebuilds the agent from the modified config.
4. Restores `conv_history` to all agents in the chain.
5. Merges previous `flow_routing` and `interview_transcript` from `global_memory`.

**Enabling:** set `MONGO_ENDPOINT` or `MONGODB_URI`.

**Sync mode:** by default, Mongo writes on handoff are fire-and-forget. Set `HANDOFF_SESSION_SYNC_MONGO=1` to await the write.

Schema reference: `src/db/user_sessions.schema.json`.

---

## Environment Variables

| Variable | Required | Purpose |
|----------|----------|---------|
| `OPENAI_API_KEY` | Yes | LLM, tools, guards |
| `OPENAI_MODEL` | No | Main interview `LlmAgent` model (default `gpt-5.4-mini`; `openai/` prefix added if missing) |
| `OPENAI_ENDPOINT` | No | Custom API base URL |
| `OPENAI_DYNAMIC_INTRO_MODEL` | No | Question-delivery LLM; falls back to `OPENAI_MODEL` |
| `DYNAMIC_INTRO_TEMPERATURE` | No | Question delivery temperature (default `0.0`) |
| `OPENAI_GUARD_MODEL` | No | Input guard classifier (default set in `agents/input_guard.py`) |
| `OPENAI_RELEVANCE_MODEL` | No | Relevance classifier (default set in `agents/relevance_guard.py`) |
| `OPENAI_TOOLS_MODEL` | No | Inner LLM for `ask_followup` / `ask_retry` |
| `OPENAI_ROLE_PLAY_MODEL` | No | Model override for `role_play` modules; falls back to `OPENAI_MODEL` |
| `OPENAI_CONNECTOR_MODEL` | No | Connector `LlmAgent` and connector retry LLM; falls back to `OPENAI_MODEL` |
| `TEMPERATURE` | No | Main `LlmAgent` temperature |
| `TOOLS_TEMPERATURE` | No | Tool LLM temperature |
| `GUARD_TEMPERATURE` | No | Guard LLM temperature |
| `RELEVANCE_GUARD_TEMPERATURE` | No | Relevance LLM temperature |
| `LANGFUSE_PUBLIC_KEY` | Yes* | Langfuse auth (`*` required when using Langfuse prompts) |
| `LANGFUSE_SECRET_KEY` | Yes* | Langfuse auth |
| `LANGFUSE_HOST` | No | Langfuse host URL (defaults to cloud) |
| `LANGFUSE_BASE_URL` | No | Alias for host URL (e.g. `https://us.cloud.langfuse.com`); copied to `LANGFUSE_HOST` if unset |
| `LANGFUSE_PROMPTS_DUMP_FILE` | No | Path to dump compiled prompts at agent build |
| `BRAINTRUST_API_KEY` | No | Enables Braintrust logging (dual with Langfuse via `observability_tracing`) |
| `BRAINTRUST_PROJECT` | No | Braintrust project name (default `nextgen-cartetia`) |
| `BRAINTRUST_TRACING` | No | `true`/`false` — enable/disable Braintrust (default: enabled when unset) |
| `LANGFUSE_TRACING` | No | `true`/`false` — enable/disable Langfuse (default: enabled when unset) |
| `TRACE_TAG` | No | Langfuse trace tag (e.g. `DEV`, `PROD`) |
| `MONGO_ENDPOINT` or `MONGODB_URI` | No | Enables MongoDB session store |
| `MONGO_DB_NAME` | Yes* | MongoDB database for session documents (`*` when Mongo is enabled) |
| `MONGO_COLLECTION_NAME` | Yes* | Session collection name (`*` when Mongo is enabled; alias: `MONGO_SESSIONS_COLLECTION`) |
| `HANDOFF_SESSION_SYNC_MONGO` | No | `1` / `true` to await Mongo write on handoff |
| `CARTESIA_API_KEY` | No | Fetches call metadata from Cartesia Calls API |
| `MODULE_TOOLS_WRAPPERS_JSON` | No | Override path for `tools/module_tools_wrappers.json` |
| `ROLE_PLAY_OPENING_LINE` | No | Fixed role-play opening line (skips LiteLLM generation) |
| `ROLE_PLAY_OPENING_SEED` | No | LiteLLM `seed` for build-time role-play opener (default `42`) |
| `FLOW_LOGGER_ENABLED` | No | `true` / `1` / `yes` → emit structured `flow_step` JSON from `src/logging/flow_logger.py` (default `false`) |
| `FLOW_BRANCH_LOG` | No | `false` to disable branch routing logs (enabled by default) |
| `FLOW_BRANCH_LOG_PATH` | No | Path for `flow_branch.log` (default: repo root) |
| `FLOW_BRANCH_LOG_STDERR` | No | `1` / `true` to also write branch logs to stderr |
| `LITELLM_CALL_LOG` | No | `0` / `false` / `no` / `off` to disable stderr LiteLLM call summaries (enabled by default; see `src/logging/litellm_call_log.py`) |
| `SILENCE_LOG_LEVEL` | No | Set to `DEBUG` for extra silence / nudge debug lines (`cartesia.silence`) |
| `SILENCE_NUDGE_SECONDS` | No | Quiet time **after** duplex quiet (agent and user not speaking) before a nudge (default `5`) |
| `SILENCE_NUDGE_TEXT` | No | Fixed nudge message when LLM delegate is unavailable or `SILENCE_NUDGE_USE_LEGACY_FIXED_TEXT` is set |
| `SILENCE_NUDGE_MAX_PROMPTS` | No | Max fixed-TTS nudges per user-activity streak (default `1` in code; README historically noted `3`) |
| `SILENCE_NUDGE_DUPLEX_QUIET_MAX_WAIT_SEC` | No | Max seconds to wait for agent and user to both stop speaking before skipping the nudge (default `120`) |
| `SILENCE_NUDGE_USE_LEGACY_FIXED_TEXT` | No | `1` / `true` / `yes` → always use fixed TTS instead of `GuardedLlmAgent` silence delegate |
| `CONTENT_POLICY_FALLBACK_MESSAGE` | No | Fixed spoken text on content-policy errors (overrides Retry_Tool LLM) |
| `CONTENT_POLICY_FALLBACK_USE_RETRY_LLM` | No | `0` / `false` / `no` / `off` → skip Retry_Tool LLM; use built-in default only |
| `FRONTEND_ERRORS_ENABLED` | No | `0` / `false` / `no` / `off` → suppress `frontend_error` `AgentSendCustom` streaming (default on) |
| `TTS_SPEED_RATIO` | No | Cartesia TTS speech rate for **`<speed ratio="…"/>`** SSML on the first **`AgentSendText`** of each agent turn (default `0.75`; also mirrored in **`voice_config.TTS_SPEED_RATIO`**) |
| `TTS_SPEED_SSML_DISABLED` | No | Set to `1` / `true` / `yes` / `on` to skip speed SSML entirely (plain streamed text to TTS) |
| `LLM_AGENT_USAGE_JSON` | No | `1` / `true` / `yes` or a file path → append per-turn LiteLLM stream usage to **`logs/llm_agent_litellm_usage.json`** (or custom path) for manual Langfuse comparison |

Voice settings (TTS/STT model, voice id, etc.) live in **`voice_config.py`**. Speech rate is overridden at runtime via **`TTS_SPEED_RATIO`** (see above).

---

## HTTP API

Mounted on `app.fastapi_app` in `main.py`.

| Method | Path | Purpose |
|--------|------|---------|
| `POST` | `/api/config/load` | Load a flow JSON body. FlowForge shape (`from_node` on edges) is auto-detected and transformed. |
| `GET` | `/api/config/status` | Metadata of the currently loaded API config. |
| `GET` | `/api/config/config` | Full loaded JSON (404 if none loaded). |
| `DELETE` | `/api/config` | Clear API-loaded config → reverts to file fallback. |
| `GET` | `/health` | Health check. |
| `GET/POST` | `/sessions/*` | Aria-style session debug endpoints. |
| `GET` | `/sessions/{id}/ws-log` | WebSocket log stream for a session. |

---

### Cartesia chat-completions wrapper (debugging UI)

To debug the multi-agent reasoning via a chat-like interface, the repo also provides an HTTP wrapper around the Line SDK harness.

Run:

```bash
PORT=8001 uv run python run_with_chat_api.py
```

Frontend:

- `http://localhost:8001/ui/` (Start chat + chat window + End chat)

Chat API (OpenAI-style, in-memory sessions):

1. `POST /v1/sessions`  
   Creates a new simulation session and returns `session_id` + initial `events`.
2. `POST /v1/chat/completions`  
   Sends the last user `messages` item for that session and returns:
   - `choices[0].message.content`
   - `events` (wire-format items like `type: "message"`)
3. `DELETE /v1/sessions/{session_id}`  
   Ends the simulation.

Notes:

- The wrapper waits for the internal Line runner agent task to finish before returning, which avoids mid-stream truncation/hangs.

---

## Repository Layout

```
nextgen_cartetia/
├── main.py                        # VoiceAgentApp, get_agent, config resolution, resume, API mounts
├── voice_config.py                # TTS/STT PreCallResult config
├── pyproject.toml                 # Project metadata and dependencies
├── Dockerfile / deploy-from-docker.sh
│
├── company_configs/               # Flow JSON files
│   └── role_play_magnolias.json   # Default config (DEFAULT_CONFIG_PATH)
│
├── agents/
│   ├── connector_agent.py         # AutoHandoffConnectorAgent
│   ├── input_guard.py             # Input guard classifier
│   └── relevance_guard.py        # Relevance classifier for form_assist
│
├── wrappers/
│   ├── guarded_llm_agent.py       # Input guard + content-policy fallback
│   ├── question_delivery_agent.py # Optional legacy wrapper (default stacks use intro paraphrase)
│   ├── branch_dispatch_agent.py   # Routing by flow_routing key
│   ├── relevance_gated_agent.py   # Batch relevance gate
│   ├── duration_aware_agent.py    # Records user speak duration
│   ├── pre_speak_gate_agent.py    # flag_wait UI acknowledgement
│   ├── silence_nudge_agent.py     # Silence nudge
│   ├── speed_wrapper_agent.py     # Cartesia TTS speed SSML on AgentSendText
│   └── llm_usage_from_inner.py    # LLM usage capture helper
│
├── tools/
│   ├── module_tools_wrappers.json # Tools + wrappers per module id
│   ├── tools_wrapper_config.py    # ToolId, WrapperId, assemble_module_tools, wrap_module_question_agent
│   ├── _common.py                 # Shared helpers (timing, Langfuse tool context)
│   ├── ask_followup.py
│   ├── ask_retry.py
│   ├── accept_candidate_question.py
│   ├── check_user_speaking_duration.py
│   ├── store_candidate_info.py
│   ├── store_flow_routing.py
│   ├── ask_retry_role_play.py
│   └── report_role_play_goal.py
│
├── prompts/
│   ├── langfuse_prompts.py        # All Langfuse prompt names and labels
│   ├── module_prompt_variables.json  # Which variables each module_type uses
│   ├── module_prompt_variable_values.py  # collect_module_variable_values
│   ├── prompt_variable_labels.py  # Human-readable variable labels
│   └── question_delivery_context_constants.py
│
├── src/
│   ├── langfuse_factory.py        # build_flow_agent_from_langfuse (main builder)
│   ├── acknowledgement_agent_handoff.py  # Handoff tool + acknowledgement + intro paraphrase
│   ├── question_intro_paraphrase.py      # Intro paraphrase LLM (Langfuse + LiteLLM)
│   ├── cartesia_call_metadata.py         # Cartesia Calls API metadata helper
│   ├── handoff_tool_names.py             # next_question_* / next_section_* tool names
│   ├── memory.py                  # make_global_memory, make_module_memory, memory keys
│   ├── llm_usage_capture.py       # inject_usage_capture for LlmAgent
│   ├── tts_speed_ssml.py            # Cartesia <speed ratio="…"/> helpers
│   ├── litellm_content_fallback.py # Content-policy fallback env + detection
│   ├── frontend_errors.py         # Error registry + AgentSendCustom emitter
│   ├── frontend_error_agent.py    # Minimal agent for get_agent build failures
│   ├── config/
│   │   ├── loader.py              # load_company_config
│   │   └── types.py               # FlowConfig, ModuleNode, ConnectorNode, EdgeConfig, DecisionPoint
│   ├── flow/
│   │   ├── topology.py            # BFS, connector path helpers
│   │   ├── decision.py            # Branch condition resolution
│   │   ├── branch_labels.py       # Routing label/alias helpers
│   │   ├── executor.py            # Flow execution helpers
│   │   └── resume_config_trim.py  # Trim questions for resume
│   ├── logging/
│   │   ├── flow_logger.py         # flow.log writer
│   │   ├── langfuse_tracing.py    # Span/trace helpers
│   │   ├── llm_agent_usage_json.py # Optional LiteLLM usage JSON debug log
│   │   └── litellm_call_log.py    # Stderr LiteLLM call summaries (optional off)
│   ├── db/
│   │   ├── sessions.py            # MongoDB get/upsert session
│   │   └── serialize.py           # conv_history serialization
│   └── api/
│       ├── router.py              # /api/config/* routes
│       ├── sessions.py            # /sessions/* routes
│       ├── config_store.py        # In-memory API config store
│       └── transform.py           # FlowForge → Cartetia format transform
│
├── docs/
│   ├── General_Architecture.md    # Vendor-neutral orchestrator design
│   ├── Architecture_doc.md        # Cartesia Line build + runtime reference
│   ├── FRONTEND_AGENT_SEND_CUSTOM.md
│   ├── error_codes_frontend.csv   # Source of truth for frontend_error registry
│   ├── generated/frontend_errors.json
│   └── …                          # flag_wait_sdk.md, role_play_input_guard.md, etc.
├── frontend_sdk/cartesia/         # Portable JS helpers for frontend_error routing
├── scripts/                       # generate_stress_test_scenarios_xlsx.py, backfill_session_timestamps.py, unset_session_metadata.py
└── flow_testing.ipynb             # Config + build visualization notebook
```

---

## Flow Semantics Reference

| Feature | Details |
|---------|---------|
| `control.flag_wait` | `PreSpeakGateAgent` wraps the question agent; the app waits for a `UserCustomSent` event with type `TakeButtonAcknowledgementAck` from the frontend before speaking. No timeout auto-advance. |
| `form_assist` | `config.form_assist.enabled: true` switches to the fixed `RelevanceGatedAgent → GuardedLlmAgent` stack and uses `frontend_payload` for the UI. Optional `custom_handoff_type` overrides the frontend handoff type. |
| `decision_points.content` | List of question IDs to activate in the next module (can be a subset of the module's full question list). |
| `decision_points.evaluation` | Map of `question_id → condition_value` for multi-edge branching. |
| `routing_label` / `routing_aliases` | String token alternatives for `store_flow_routing` (used in str-mode routing). |
| `interview_conclusion` module type | Keeps `end_call` available even when the graph still has a following node for tooling purposes. |
| Terminal connector | A connector with no outgoing edges is still built so the previous module can `next_section` into it and the call closes cleanly. |

---

## Extending the System

> **After any change to JSON files, Python code, or `module_prompt_variables.json`, restart the process.**

The `effective_module_id` for a node is `node.config["module_id"]` when set, otherwise `node.module_type`. All entries in `module_tools_wrappers.json` must use this same id, and **`module_tools` and `module_wrappers` keys must always match exactly**. Optional **`paraphrasing`** uses the same id strings to enable intro paraphrase on transitions into those modules.

---

### Add a Tool

1. **Implement** the tool under `tools/`. Follow the pattern of `ask_followup.py` or `store_flow_routing.py` — export a `make_<tool_name>_tool(...)` factory function that returns a Cartesia Line SDK tool object.

2. **Register the tool id** in `tools/tools_wrapper_config.py`:
   - Add a constant to `ToolId`:
     ```python
     class ToolId:
         ...
         MY_NEW_TOOL = "my_new_tool"
     ```
   - Add an `elif` branch in `_instantiate_tool_ids()` that calls your factory:
     ```python
     elif tid == ToolId.MY_NEW_TOOL:
         tools_list.append(make_my_new_tool(module_memory, global_memory))
         tool_names.append("my_new_tool")
     ```
   - Import your factory function at the top of the file.

3. **Assign to modules** — add `"my_new_tool"` to `module_tools` in `tools/module_tools_wrappers.json` for each module that needs it:
   ```json
   "module_tools": {
     "knock_out": ["ask_followup", "ask_retry", "my_new_tool"],
     ...
   }
   ```

4. **Update the Langfuse module prompt** for affected module types so the LLM knows when and how to call the new tool.

> Handoff tools (`next_question`, `next_section`) are factory-only — do **not** add them to `module_tools_wrappers.json`.

---

### Remove a Tool

1. **Remove from `module_tools`** in `tools/module_tools_wrappers.json` for every module that listed it.

2. **Remove the `ToolId` constant** and its `elif` branch from `_instantiate_tool_ids()` in `tools/tools_wrapper_config.py`.

3. **Remove the import** of the tool factory from `tools/tools_wrapper_config.py`.

4. **Delete the implementation file** under `tools/` if it is no longer needed anywhere else.

5. **Update affected Langfuse prompts** to remove references to the tool.

---

### Add a Wrapper

1. **Implement** the wrapper under `wrappers/`. It must have an async `process(env, event)` method that delegates to `self._inner`. Follow the pattern of `GuardedLlmAgent` or `RelevanceGatedAgent`, then wire it in `wrap_module_question_agent()` in `tools/tools_wrapper_config.py` (today only those two wrapper kinds are registered).

2. **Register the wrapper id** in `tools/tools_wrapper_config.py`:
   - Add a constant to `WrapperId`:
     ```python
     class WrapperId:
         ...
         MY_WRAPPER = "MyWrapper"
     ```
   - Add an `elif` branch inside `wrap_module_question_agent()` that constructs your wrapper:
     ```python
     elif w == WrapperId.MY_WRAPPER:
         agent = MyWrapper(inner_agent=agent, some_param=guard_kwargs.get("some_param"))
     ```
   - Import your class at the top of the file.
   - If your wrapper needs kwargs that must not reach `GuardedLlmAgent`, add them to the exclusion sets (like `relevance_only_keys` and `question_delivery_only_keys`).

3. **Pass any new kwargs** from `langfuse_factory.py` → `wrap_module_question_agent()` call site.

4. **Assign to modules** — add your wrapper id string to `module_wrappers` in `tools/module_tools_wrappers.json`, outermost first (must match a branch in `wrap_module_question_agent()`):
   ```json
   "module_wrappers": {
     "knock_out": ["MyWrapper", "GuardedLlmAgent"],
     ...
   }
   ```
   `module_wrappers` must **never** be an empty list for a registered key.

---

### Remove a Wrapper

1. **Remove from `module_wrappers`** in `tools/module_tools_wrappers.json` for every module that listed it. Ensure each module still has at least `GuardedLlmAgent`.

2. **Remove the `WrapperId` constant** and its `elif` branch from `wrap_module_question_agent()` in `tools/tools_wrapper_config.py`.

3. **Remove the import** of the wrapper class from `tools/tools_wrapper_config.py`.

4. **Remove kwargs** passed specifically for that wrapper from the `wrap_module_question_agent()` call in `src/langfuse_factory.py`, and remove them from the exclusion sets if applicable.

5. **Delete the wrapper file** under `wrappers/` if it is no longer used.

---

### Add a Langfuse Variable

A Langfuse variable is a `{{placeholder}}` in a module's Langfuse prompt template that is filled at agent build time.

1. **Add the variable name** to the appropriate `module_type` list in `prompts/module_prompt_variables.json`:
   ```json
   "prompt_variables": {
     "knock_out": ["persona", "languages", ..., "my_new_variable"],
     ...
   }
   ```
   Both `prompt_variables` and `question_delivery_context` must contain the same set of `module_type` keys — do not add new module types to one without the other.

2. **Supply the value** in `collect_module_variable_values()` in `prompts/module_prompt_variable_values.py`. Add a key to the returned dict:
   ```python
   return {
       ...
       "my_new_variable": some_computed_value,
   }
   ```

3. **Add a display label** in `prompts/prompt_variable_labels.py` (used in `information_available_to_agent` passed to tool LLMs):
   ```python
   PROMPT_VARIABLE_LABELS: dict[str, str] = {
       ...
       "my_new_variable": "My New Variable",
   }
   ```
   If the variable should be excluded from the `information_available_to_agent` block, add it to `INFORMATION_AVAILABLE_TO_AGENT_EXCLUDE` in `prompts/module_prompt_variable_values.py`.

4. **Update the Langfuse template** — add `{{my_new_variable}}` to the relevant prompt in Langfuse and publish with the appropriate label.

---

### Remove a Langfuse Variable

1. **Remove the variable name** from the relevant `module_type` list in `prompts/module_prompt_variables.json`.

2. **Remove the key** from the `return` dict in `collect_module_variable_values()` in `prompts/module_prompt_variable_values.py`. Also remove any supporting computation code.

3. **Remove the label entry** from `PROMPT_VARIABLE_LABELS` in `prompts/prompt_variable_labels.py`, and remove it from `INFORMATION_AVAILABLE_TO_AGENT_EXCLUDE` if present.

4. **Update the Langfuse template** — remove `{{my_variable}}` from the prompt and publish with the appropriate label.

---

## Stress Testing

```bash
uv run python scripts/generate_stress_test_scenarios_xlsx.py
```

Writes `stress_test_scenarios.xlsx` with general, jailbreak, security, and flow test sheets. Edit scenario lists in the script before running.

---

## Further Reading

- **[General architecture](docs/General_Architecture.md)** — vendor-neutral orchestrator design (flow graph, wrappers, tools, memory)
- **[Nextgen Cartesia architecture](docs/Architecture_doc.md)** — in-repo Cartesia build/runtime reference (tools, wrappers, events, tracing, resume, walkthrough)
- [Cartesia Line SDK overview](https://docs.cartesia.ai/line/sdk/overview)
- [Agents](https://docs.cartesia.ai/line/sdk/agents)
- [Patterns (wrappers, guardrails)](https://docs.cartesia.ai/line/sdk/patterns)
- [Tools (handoff, end_call)](https://docs.cartesia.ai/line/sdk/tools)
- [Events](https://docs.cartesia.ai/line/sdk/events)
- [Cartesia observability](https://docs.cartesia.ai/line/infrastructure/observability)
- [LiteLLM providers](https://docs.litellm.ai/docs/providers)
- [Langfuse tracing](https://langfuse.com/docs/tracing)
