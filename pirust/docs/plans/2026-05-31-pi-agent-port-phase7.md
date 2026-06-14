# pi-agent Rust Port — Phase 7 (Agent Harness Core) Implementation Plan

> REQUIRED SUB-SKILL: subagent-driven-development. TDD, checkbox steps.

**Goal:** Port `AgentHarness` — the durable orchestrator that wires the loop + session + execution env + hooks. It runs turns through `run_agent_loop`, persists every message to the `Session`, applies durable runtime-state changes (model/thinking/active-tools) as session entries (immediately when idle, queued as `pending_session_writes` while a run is active and flushed at turn boundaries), drains steering/follow-up/next-turn queues, and exposes a typed hook surface. Constructing a harness over an EXISTING session resumes it (history comes from `session.build_context()`).

**Architecture:** New `pi-agent::harness::agent_harness`. The harness owns model/thinking/tools/queues/pending-writes and a `Session<S>` + `provider: Arc<dyn LlmProvider>` + `ExecutionEnv`. It builds an `AgentLoopConfig` per run whose callbacks bridge to harness hooks/queues, and handles `AgentEvent`s to persist to the session. Hooks are registered via `subscribe` (all events) and `on(type, handler)` (typed, result-returning). Provider request hooks are applied by a thin wrapping provider (the Rust equivalent of pi's `createStreamFn`).

**Port faithfully from** (READ): `packages/agent/src/harness/agent-harness.ts` (whole file) and `harness/types.ts` (`AgentHarnessOptions`, `AgentHarnessResources`, `AgentHarnessStreamOptions(+Patch)`, the event types ~500–660, `AgentHarnessError`, `PendingSessionWrite`, `AgentHarnessPhase`), plus `harness/messages.ts` (`convertToLlm`).

---

## Notes for the executor
- Work in `pirust/`; commit into the nested repo; explicit paths only. Prereq: `cargo test` green (Phases 0–6 done, incl. the `harness::session` module). Verify first.
- **Deferred to Phase 8 (do NOT implement here):** `compact()` and `navigate_tree()` (they depend on the compaction + branch-summarization modules). Leave them out; the harness core (prompt/turn/events/persistence/queues/durable-state/hooks/abort) is this phase.
- **Faux-provider limitation:** `before_provider_payload` / `after_provider_response` hooks have no real payload/response under the faux provider. Wire `before_provider_request` (patch stream options) faithfully; implement the payload/response hook plumbing but note they only fire meaningfully with real providers (Phase: `ai` port). Don't block on them.
- `convert_to_llm` = filter to user/assistant/toolResult (identity now, since `AgentMessage = Message`); custom-message conversion arrives with Phase 8.
- Reuse `run_agent_loop` (Phase 2–4) and its `AgentLoopConfig`; the harness builds that config. Use the Phase 6 `Session`/`SessionStorage` and Phase 5 `ExecutionEnv`.
- Gates: `cargo test`, `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`.

## Tasks

### Task 7.1: Harness types (options, resources, stream options, events, error, pending writes)
**Files:** new `harness/agent_harness/mod.rs` or `harness/agent_harness.rs` + a `harness/agent_harness/types.rs`; `lib.rs`.
- [ ] Port `AgentHarnessError` (codes: busy, invalid_state, invalid_argument, session, hook, auth, compaction, branch_summary, unknown) as a `thiserror` enum; a `normalize_harness_error` mapper (Session/Compaction/BranchSummary → wrapped).
- [ ] `AgentHarnessPhase { Idle, Turn, Compaction, BranchSummary, Retry }`.
- [ ] `PendingSessionWrite` enum mirroring the entry kinds the harness defers (message, model_change, thinking_level_change, active_tools_change, custom, custom_message, label, session_info, leaf).
- [ ] `AgentHarnessStreamOptions` (transport/timeout/maxRetries/maxRetryDelayMs/cacheRetention/headers/metadata — slim Rust forms; many are placeholders for the faux era) + `Patch` + `apply_patch` + `clone`/`merge_headers` helpers.
- [ ] `AgentHarnessResources { skills, prompt_templates }` (slim; skills/templates are Phase 9 — use minimal placeholder structs or `Vec<Skill>` where `Skill`/`PromptTemplate` are minimal structs for now, noted).
- [ ] The harness event enum(s): the "own" events (queue_update, save_point, abort, settled, model_update, thinking_level_update, tools_update, resources_update, before_provider_request, before_provider_payload, after_provider_response, context, tool_call, tool_result, before_agent_start) and a forwarded `Agent(AgentEvent)` for loop events. Plus the result types for the hookable ones (before_agent_start→{messages?, system_prompt?}, context→{messages}, tool_call→{block,reason}, tool_result→{content?,details?,is_error?,terminate?}, before_provider_request→{stream_options patch}, before_provider_payload→{payload}).
- [ ] Tests: error normalization; `apply_patch` header/metadata add+delete; phase default Idle.
- [ ] Gate + commit: `feat(pi-agent): add agent-harness types, errors, and stream options`.

### Task 7.2: Harness skeleton + state + durable-state setters
**Files:** `harness/agent_harness.rs`.
- [ ] `AgentHarness<S: SessionStorage>` struct + `AgentHarnessOptions` + constructor (validate unique tool names + active tool names ⊆ tools). Fields: env, session, phase, model, thinking_level, system_prompt (String or async callback), stream_options, tools map, active_tool_names, steer/follow_up/next_turn queues + modes, pending_session_writes, handlers, provider, get_api_key (optional).
- [ ] Getters + durable setters: `set_model`/`set_thinking_level`/`set_tools`/`set_active_tools` — when `phase == Idle` append the corresponding session entry; else push to `pending_session_writes`; then emit the matching update event. `append_message` (idle→session, busy→pending). `set_steering_mode`/`set_follow_up_mode`/`set_resources`/`set_stream_options`.
- [ ] `subscribe(listener)` and `on(type, handler)` registration; `emit_own`/`emit_any` (await subscribers in order) and `emit_hook` (typed, returns last non-None result). Use `async-trait`/boxed async handlers; subscribers and hooks stored in maps.
- [ ] `flush_pending_session_writes` (drains the queue into session appends in order).
- [ ] Tests: idle `set_model` appends a model_change entry to the session; while a (faux) run is active, `set_model` queues a pending write that is flushed at the next turn boundary; `append_message` idle vs busy.
- [ ] Gate + commit: `feat(pi-agent): add AgentHarness skeleton, state, and durable setters`.

### Task 7.3: Turn execution + event handling + session persistence
**Files:** `harness/agent_harness.rs`.
- [ ] `create_turn_state` (build context via `session.build_context()`, resolve system prompt, tools/active tools, session id) and `create_context`.
- [ ] `create_loop_config(get/set turn_state)`: wire `convert_to_llm`, `transform_context`→context hook, `before_tool_call`→tool_call hook, `after_tool_call`→tool_result hook, `prepare_next_turn`→(flush pending writes, rebuild turn state), `get_steering_messages`/`get_follow_up_messages`→queue drains.
- [ ] `handle_agent_event`: `MessageEnd`→`session.append_message` + emit; `TurnEnd`→emit + flush pending writes + emit `save_point`; `AgentEnd`→flush + phase=Idle + emit + emit `settled`; else emit.
- [ ] `execute_turn(text, images?)`: build the user message (+ drain next_turn queue prepended, + `before_agent_start` hook injected messages/system prompt), run `run_agent_loop` with the loop config and an emit sink routed through `handle_agent_event`, return the last assistant message; on loop failure synthesize a failure assistant message + events (port `emit_run_failure`/`createFailureMessage`).
- [ ] `prompt(text, images?)`: busy-guard (phase≠Idle→`busy`), set phase=Turn, run, set idle on error. (`skill`/`prompt_from_template` can be stubbed/deferred to Phase 9 — note it, OR add thin versions if `formatSkillInvocation` is trivial; prefer deferring to Phase 9.)
- [ ] `abort` (clear queues, abort the active run via a `CancellationToken` held by the harness, wait_for_idle, emit abort) and `wait_for_idle` (await the run promise — model as a shared `Notify`/`oneshot` set on run start, resolved on agent_end/idle).
- [ ] Tests (faux provider, in-memory session): `prompt("hi")` → assistant message returned, message(s) persisted to session, `build_context` afterwards shows them; a `tool_call` hook blocking a tool; a `context` hook transforming messages; durable model change mid-run flushed at turn_end (assert a model_change entry lands after the turn); `abort` ends a run; subscriber receives the event stream.
- [ ] Gate + commit: `feat(pi-agent): add harness turn execution, event handling, and persistence`.

### Task 7.4: Provider request hook wrapper + re-exports + integration
**Files:** `harness/agent_harness.rs`, `lib.rs`, new `crates/pi-agent/tests/harness_contract.rs`.
- [ ] A wrapping `LlmProvider` (the Rust analog of `createStreamFn`): on `stream`, apply `before_provider_request` (patch stream options) then delegate to the inner provider; wire `before_provider_payload`/`after_provider_response` plumbing (no-op under faux, noted). The harness passes this wrapper as the provider to `run_agent_loop`.
- [ ] Re-export the public harness API from `lib.rs`.
- [ ] Integration test (`harness_contract.rs`): construct an `AgentHarness` over a fresh in-memory (or temp jsonl) session + faux provider + a couple of tools; run a tool-using prompt; assert the assistant result, that the session transcript persisted (user, assistant, toolResult, assistant), and that a `before_provider_request` hook fired. Then construct a NEW harness over the SAME session and assert `build_context` resumes the prior transcript (the resume path).
- [ ] Final gate: `cargo test && cargo fmt --check && cargo clippy --all-targets -- -D warnings`.
- [ ] Commit: `feat(pi-agent): add provider request-hook wrapper and harness integration test`.

## Self-review (author)
- Coverage: harness types/errors/stream-options (7.1); state + durable setters + pending-write flush + hook registration (7.2); turn execution + event→session persistence + loop-config hook bridging + abort/wait_for_idle (7.3); provider request-hook wrapper + resume + integration (7.4). `compact`/`navigate_tree` deferred to Phase 8; `skill`/`prompt_from_template` deferred to Phase 9; payload/response hooks are no-op under faux (noted).
- Consistency: `AgentHarness`/`AgentHarnessOptions`/`AgentHarnessError`/`AgentHarnessPhase`/`PendingSessionWrite`/`AgentHarnessStreamOptions`/the event + hook-result types stable across tasks + re-exports; reuses Phase 6 `Session`/`SessionStorage`, Phase 5 `ExecutionEnv`, Phase 2–4 `run_agent_loop`/`AgentLoopConfig`.
- Risk spots: async hook/handler storage (`Box<dyn Fn(Event) -> BoxFuture<...>>` keyed by type; result-returning `on` hooks); the `wait_for_idle` synchronization (run promise via `Notify`/`oneshot`); pending-write flush ordering at turn boundaries (must match pi: turn_end + agent_end + prepare_next_turn); the provider-wrapper applying request hooks per turn; busy-guard transitions; resume = construct over existing session (no explicit op-marker recovery in Phase 7 — note as a later refinement).
```
