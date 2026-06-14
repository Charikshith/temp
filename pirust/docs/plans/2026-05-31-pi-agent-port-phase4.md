# pi-agent Rust Port — Phase 4 (Agent actor + steering/follow-up queues) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:subagent-driven-development / executing-plans. TDD, checkbox steps.

**Goal:** Add the stateful `Agent` on top of the loop — the actor model (spec §4.4) — plus steering/follow-up queues with `all`/`one-at-a-time` modes, and the public control surface (`prompt`/`continue`/`abort`/`wait_for_idle`/`reset`/`steer`/`follow_up`/`subscribe`). This requires first upgrading `run_loop` to pi's FULL outer/inner loop (steering + follow-up polling) that Phase 2 deliberately simplified.

**Architecture (actor — spec §4.4):** A tokio task owns `AgentState` and the steering/follow-up queues. External callers use an `Agent` handle that sends `Command`s over an `mpsc` channel; lifecycle `AgentEvent`s are published over a `tokio::sync::broadcast` channel. A `Prompt`/`Continue` command spawns `run_agent_loop` as a sub-task whose events flow back to the actor (internal `mpsc`) for state reduction + rebroadcast; the loop's `get_steering_messages`/`get_follow_up_messages` callbacks drain SHARED queues the actor pushes to. The actor `select!`s over incoming commands and loop events so `steer`/`abort` are honored WHILE a run is active.

**Port faithfully from** (READ): `packages/agent/src/agent.ts` (the `Agent` class, `PendingMessageQueue`, `runWithLifecycle`, `processEvents`, `createLoopConfig`, `continue` steering/follow-up drain, `handleRunFailure`, `finishRun`) and `packages/agent/src/agent-loop.ts` lines 155–269 (the full `runLoop` with `getSteeringMessages`/`getFollowUpMessages`) and the `QueueMode`/`AgentState` types in `types.ts`.

---

## Notes for the executor
- Work in `pirust/`; commit into the nested repo; explicit paths only. Prereq: `cargo test` green (Phase 3 complete). Verify first.
- Read the pi sources above before coding; this phase is intricate (concurrent command intake during a run) — faithfulness to `agent.ts` semantics matters more than line-for-line structure.
- **Deferred to later:** `prepare_next_turn` (model/thinking change mid-run) and `should_stop_after_turn` → harness phase (Phase 7) unless trivially addable; the proxy/transport/onPayload/onResponse plumbing → not in scope. Do NOT add real providers.
- Gates each task: `cargo test`, `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`.

## Part A — upgrade the loop to full steering/follow-up (Tasks 4.1–4.2)

### Task 4.1: Add queue-drain callbacks to AgentLoopConfig
**Files:** `crates/pi-agent/src/types.rs`, `lib.rs`.
- [ ] Add `QueueMode { All, OneAtATime }` (default `OneAtATime`).
- [ ] Add type alias `pub type MessageQueueFn = Box<dyn Fn() -> futures::future::BoxFuture<'static, Vec<AgentMessage>> + Send + Sync>;`
- [ ] Add to `AgentLoopConfig`: `pub get_steering_messages: Option<MessageQueueFn>`, `pub get_follow_up_messages: Option<MessageQueueFn>` (default `None`). Optionally `pub should_stop_after_turn: Option<Box<dyn Fn(/* ShouldStopAfterTurnContext */) -> BoxFuture<'static, bool> + Send + Sync>>` — include a minimal version (context = the new messages + last message) OR defer with a `// Phase 7` note; pick the simpler and record it.
- [ ] Re-export new public types. Tests: defaults are `None`; `QueueMode::default() == OneAtATime`.
- [ ] Gate + commit: `feat(pi-agent): add steering/follow-up queue callbacks to loop config`.

### Task 4.2: Port the full outer/inner runLoop
**Files:** `crates/pi-agent/src/agent_loop.rs`.
- [ ] Replace the simplified Phase-2 `run_loop` body with pi's full `runLoop` (agent-loop.ts 155–269):
  - poll `get_steering_messages` ONCE before the loop (pending messages typed while waiting);
  - OUTER `loop` (re-entered when follow-ups arrive);
  - INNER `while has_more_tool_calls || !pending.is_empty()`: emit `turn_start` (skip the first, preserving the `firstTurn` flag already established); inject pending messages (emit message_start/end, push to context+new_messages); stream a turn; on error/aborted stop_reason → turn_end + agent_end + return; execute tool calls (Phase 3 dispatcher); `has_more = !batch.terminate`; emit `turn_end`; (optional `should_stop_after_turn` → agent_end + return); re-poll `get_steering_messages` into `pending`;
  - after inner loop, poll `get_follow_up_messages`; if non-empty set as pending and `continue` the outer loop; else break;
  - final `agent_end`.
- [ ] Tests (use faux + the queue callbacks directly, no actor yet):
  - steering: a `get_steering_messages` closure that returns one message on its FIRST post-turn poll then empty → that message is injected before the next turn (assert a `message_start` for it between turns; assert it lands in the transcript before the follow-up assistant turn).
  - follow-up: empty steering, a `get_follow_up_messages` that returns one message once after the agent would stop → the loop runs an extra turn for it.
  - `terminate`/error/abort paths still behave as Phase 3.
- [ ] Gate + commit: `feat(pi-agent): port full outer/inner loop with steering and follow-up`.

## Part B — the Agent actor (Tasks 4.3–4.6)

### Task 4.3: State + queue + command/handle scaffolding
**Files:** new `crates/pi-agent/src/agent.rs`; `lib.rs`.
- [ ] `AgentState` (public snapshot): `system_prompt: String`, `model: Model`, `thinking_level: ThinkingLevel` (pi-ai), `messages: Vec<AgentMessage>`, `is_streaming: bool`, `streaming_message: Option<AgentMessage>`, `pending_tool_calls: HashSet<String>`, `error_message: Option<String>`. (Derive Clone for snapshotting.)
- [ ] `PendingMessageQueue { items: VecDeque<AgentMessage>, mode: QueueMode }` with `enqueue/has_items/drain/clear` — `drain` returns all (mode All) or the oldest one (OneAtATime). Port from agent.ts 118–152.
- [ ] `Command` enum: `Prompt(Vec<AgentMessage>)`, `Continue`, `Steer(AgentMessage)`, `FollowUp(AgentMessage)`, `Abort`, `Reset`, `ClearAllQueues`, `GetState(oneshot::Sender<AgentState>)`, `WaitForIdle(oneshot::Sender<()>)`, `SetModel(Model)`, `SetThinkingLevel(ThinkingLevel)`, `SetSystemPrompt(String)`, `SetTools(Vec<Arc<dyn AgentTool>>)`.
- [ ] `Agent` handle: `{ cmd_tx: mpsc::Sender<Command>, events: broadcast::Sender<AgentEvent> }`. `subscribe()` → `events.subscribe()` (a `broadcast::Receiver<AgentEvent>`). Builder/`AgentOptions` analog: `model`, `system_prompt`, `convert_to_llm`, hooks, `tool_execution`, `steering_mode`, `follow_up_mode`, `provider: Arc<dyn LlmProvider>`.
- [ ] `Agent::spawn(options) -> Agent` starts the actor task (Task 4.4 fills its body). Tests: `PendingMessageQueue` drain semantics for both modes.
- [ ] Gate + commit: `feat(pi-agent): add Agent state, pending queue, and command/handle scaffolding`.

### Task 4.4: The actor task (run lifecycle + event reduction)
**Files:** `crates/pi-agent/src/agent.rs`.
- [ ] Actor owns: `state: AgentState`, `steering: PendingMessageQueue`, `follow_up: PendingMessageQueue`, `provider: Arc<dyn LlmProvider>`, config builders (convert_to_llm, hooks, tool_execution), `event_tx: broadcast::Sender<AgentEvent>`, optional `active: Option<ActiveRun>` where `ActiveRun { cancel: CancellationToken, loop_events: mpsc::Receiver<AgentEvent>, join: JoinHandle<()>, idle_waiters: Vec<oneshot::Sender<()>> }`.
- [ ] Shared queues for the loop callbacks: wrap steering/follow-up in `Arc<Mutex<PendingMessageQueue>>` so both the actor (push on Steer/FollowUp) and the loop callbacks (drain) reach them. (This is the one piece of shared state the actor model permits — a message queue, not agent state.)
- [ ] Main `select!` loop:
  - `cmd = cmd_rx.recv()`: handle each `Command` (below).
  - if `active`: `Some(ev) = active.loop_events.recv()`: `reduce_state(ev)` (port `processEvents`: message_start/update → `streaming_message`; message_end → clear streaming + push to `state.messages`; tool_execution_start/end → add/remove `pending_tool_calls`; turn_end → set `error_message` if the assistant message indicates error; agent_end → clear streaming), then `event_tx.send(ev)` (rebroadcast; ignore `NoReceivers`). When `loop_events` closes AND the join completes → run finished: set `is_streaming=false`, clear streaming + pending, resolve `idle_waiters`, `active=None`.
  - Command handling:
    - `Prompt(msgs)`: if `active.is_some()` → broadcast/log a busy error (or drop with a logged warning; pi throws — emulate by ignoring + a tracing note); else start a run (Task 4.5).
    - `Continue`: port agent.ts `continue` logic — if last message is assistant, drain steering (skip-initial-poll) else follow-up, else error; otherwise run a continuation (`run_agent_loop` with no new prompts and the existing transcript). (For Phase 4, `run_agent_loop` already prepends prompts; a continuation = call with empty prompts and rely on context.messages — confirm the loop handles empty-prompt continuation, mirroring `runAgentLoopContinue`'s guard that the last message is user/toolResult.)
    - `Steer(m)`/`FollowUp(m)`: push to the shared steering/follow_up queue.
    - `Abort`: `active.cancel.cancel()`.
    - `Reset`: clear messages/streaming/pending/error + clear both queues (only when not active, or mirror pi which allows it; pick not-active-only and note).
    - `ClearAllQueues`: clear both shared queues.
    - `GetState(tx)`: `tx.send(state.clone())`.
    - `WaitForIdle(tx)`: if no active run → send `()`; else push `tx` to `active.idle_waiters`.
    - `SetModel`/`SetThinkingLevel`/`SetSystemPrompt`/`SetTools`: mutate `state` (used for the next run).
- [ ] Gate + commit: `feat(pi-agent): add Agent actor task with event-driven state reduction`.

### Task 4.5: Starting a run (wire loop config to shared queues)
**Files:** `crates/pi-agent/src/agent.rs`.
- [ ] On `Prompt`/`Continue`: snapshot an `AgentContext` from `state` (system_prompt, messages.clone(), tools.clone()); build `AgentLoopConfig` with `convert_to_llm`/hooks/`tool_execution` from options and `get_steering_messages`/`get_follow_up_messages` closures capturing `Arc<Mutex<PendingMessageQueue>>` clones (each returns `Box::pin(async move { queue.lock().await.drain() })`); set `is_streaming=true`, fresh `CancellationToken`; create an internal `mpsc::channel::<AgentEvent>` (`loop_tx`/`loop_events`); spawn `run_agent_loop(prompts, ctx, config, provider.clone(), cancel.clone(), loop_tx)`; store `ActiveRun`. For `Continue` with drained steering, pass `skip_initial_steering_poll` semantics (mirror agent.ts: a one-shot flag in the steering closure that returns `[]` on the first call). 
- [ ] Note: the loop's `new_messages` return value is ignored by the actor — state is rebuilt purely from the event stream (message_end pushes), matching pi's `processEvents`. Confirm no double-append (the loop already emits message_end for prompts, assistant, and tool results; the actor pushes ONLY on message_end). So the actor should START a run from the EXISTING `state.messages`, and the loop's context snapshot includes them; the loop emits message_end for NEW messages (prompts/assistant/tool results) which the actor appends. The prompt messages must NOT already be in `state.messages` when the run starts (the loop adds them). Verify against pi: `runPromptMessages` passes prompts separately; `processEvents` appends them on message_end. Match this.
- [ ] Gate + commit: `feat(pi-agent): start runs wired to shared steering/follow-up queues`.

### Task 4.6: Agent handle API + end-to-end tests + integration
**Files:** `crates/pi-agent/src/agent.rs`, `lib.rs`, new `crates/pi-agent/tests/agent_contract.rs`.
- [ ] Handle methods (each sends a Command; state reads via `GetState` oneshot): `prompt(impl Into<AgentMessage> or text)`, `continue_()`, `steer(m)`, `follow_up(m)`, `abort()`, `reset()`, `clear_all_queues()`, `wait_for_idle().await`, `state().await -> AgentState`, `set_model`/`set_thinking_level`/`set_system_prompt`/`set_tools`, `subscribe() -> broadcast::Receiver<AgentEvent>`.
- [ ] Re-export `Agent`, `AgentState`, `QueueMode`, `AgentOptions` from `lib.rs`.
- [ ] Tests (faux provider):
  - basic: `prompt("hi")`, `wait_for_idle().await`, `state().await.messages` has user + assistant; `is_streaming == false` after.
  - subscribe: collect broadcast events for a run; assert `AgentStart … AgentEnd` bookends and a `MessageEnd`.
  - steer: queue a faux tool-call turn then a text turn; `prompt`, immediately `steer(user_msg)`; assert the steered message is injected before the post-tool turn (transcript order).
  - follow_up: after a single text turn, a `follow_up` queued before idle triggers a second turn.
  - abort: with a faux that would emit many turns, `abort()` ends the run; `is_streaming` false; `wait_for_idle` resolves.
  - `wait_for_idle` resolves immediately when no run active.
  - busy: a second `prompt` while active is rejected/ignored per chosen semantics (assert no corruption).
- [ ] Final gate: `cargo test && cargo fmt --check && cargo clippy --all-targets -- -D warnings`.
- [ ] Commit: `feat(pi-agent): add Agent handle API and end-to-end actor tests`.

## Self-review checklist (author)
- Coverage: full steering/follow-up loop (4.2); actor with concurrent command intake during a run (4.4); shared-queue wiring (4.5); the public control surface + drain modes + lifecycle/idle/abort (4.6). `processEvents` state reductions ported. `prepare_next_turn`/full `should_stop_after_turn` deferred to Phase 7 (noted).
- Consistency: `QueueMode`, `MessageQueueFn`, `Command`, `Agent`, `AgentState`, `PendingMessageQueue`, `ActiveRun` names stable across tasks; the loop's `get_steering_messages`/`get_follow_up_messages` config fields (4.1) are exactly what 4.5 populates.
- Risk spots for implementer: the `select!` between command intake and loop-event drain (don't starve either; handle `active=None` arm cleanly); `broadcast` lagging/`NoReceivers` (ignore send errors); the skip-initial-steering-poll one-shot for `Continue`; ensuring prompts are appended via message_end ONLY (no double-append); making the spawned run `Send` (Arc provider/tools, owned config closures). If the actor genuinely fights the borrow checker, the spec §8 fallback is `Arc<Mutex<AgentState>>` for state reads with commands only for control — but try the actor first.
```
