# pi-agent Rust Port — Phase 3 (Tool Execution Depth) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:subagent-driven-development / executing-plans. TDD, checkbox steps.

**Goal:** Extend the Phase-2 loop's tool handling to match pi faithfully: a `prepare → execute → finalize` pipeline, `before_tool_call`/`after_tool_call` hooks, streaming `tool_execution_update`, parallel execution (completion-order `tool_execution_end`, source-order tool-result messages), and per-tool/per-config execution mode.

**Architecture:** Refactor the single `execute_tool_calls_sequential` into shared `prepare_tool_call` / `execute_prepared` / `finalize_executed` stages used by both a sequential and a parallel driver, dispatched by `execute_tool_calls`. Hooks are optional boxed async closures on `AgentLoopConfig`.

**Port faithfully from** (READ THIS FILE): `packages/agent/src/agent-loop.ts` lines ~370–742 (`executeToolCalls`, `executeToolCallsSequential`, `executeToolCallsParallel`, `prepareToolCall`, `executePreparedToolCall`, `finalizeExecutedToolCall`, `createToolResultMessage`, `shouldTerminateToolBatch`) and `packages/agent/src/types.ts` (`BeforeToolCallContext/Result`, `AfterToolCallContext/Result`, `ToolExecutionMode`, `AgentToolUpdateCallback`, `AgentTool.executionMode`). Reproduce the documented parallel semantics from the `ToolExecutionMode` doc comment.

---

## Notes for the executor
- Work in `pirust/`; commit into the nested repo there; stage explicit paths only.
- Prereq: `cargo test` green (30 tests across pi-ai + pi-agent). Verify first.
- This phase MODIFIES `pi-agent` (`types.rs`, `tool.rs`, `agent_loop.rs`) and updates existing test tools to the new `execute` signature.
- Read the two pi source files above before coding; port behavior faithfully.
- **Deferred to Phase 4:** steering/follow-up queues, the `Agent` actor, `prepareNextTurn`/`shouldStopAfterTurn`. Do NOT add them here.
- Gates each task: `cargo test -p pi-agent` (or full `cargo test` on the last), `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`.

## Target type signatures (the contract — keep these names)

In `types.rs`:
```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ToolExecutionMode { #[default] Parallel, Sequential }

pub struct BeforeToolCallContext {
    pub assistant_message: pi_ai::AssistantMessage,
    pub tool_call: AgentToolCall,
    pub args: serde_json::Value,
}
#[derive(Debug, Clone, Default)]
pub struct BeforeToolCallResult { pub block: bool, pub reason: Option<String> }

pub struct AfterToolCallContext {
    pub assistant_message: pi_ai::AssistantMessage,
    pub tool_call: AgentToolCall,
    pub args: serde_json::Value,
    pub result: AgentToolResult,
    pub is_error: bool,
}
#[derive(Debug, Clone, Default)]
pub struct AfterToolCallResult {
    pub content: Option<Vec<pi_ai::Content>>,
    pub details: Option<serde_json::Value>,
    pub is_error: Option<bool>,
    pub terminate: Option<bool>,
}

use futures::future::BoxFuture;
pub type BeforeToolCall =
    Box<dyn Fn(BeforeToolCallContext) -> BoxFuture<'static, Option<BeforeToolCallResult>> + Send + Sync>;
pub type AfterToolCall =
    Box<dyn Fn(AfterToolCallContext) -> BoxFuture<'static, Option<AfterToolCallResult>> + Send + Sync>;

/// Sink a tool calls to stream partial results.
pub type AgentToolUpdateCallback = Box<dyn Fn(AgentToolResult) + Send + Sync>;
```
Add to `AgentLoopConfig`: `pub tool_execution: ToolExecutionMode` (default `Parallel` in `::new`), `pub before_tool_call: Option<BeforeToolCall>`, `pub after_tool_call: Option<AfterToolCall>` (default `None`).

Add to `AgentEvent`: `ToolExecutionUpdate { tool_call_id: String, tool_name: String, args: serde_json::Value, partial_result: AgentToolResult }`.

In `tool.rs`, extend `AgentTool`:
```rust
/// Per-tool override; None = use config default.
fn execution_mode(&self) -> Option<ToolExecutionMode> { None }

async fn execute(
    &self,
    tool_call_id: &str,
    args: serde_json::Value,
    cancel: CancellationToken,
    on_update: &AgentToolUpdateCallback,   // NEW
) -> Result<AgentToolResult, ToolError>;
```

## Tasks

### Task 3.1: New types + config fields + event variant
**Files:** modify `crates/pi-agent/src/types.rs`, `crates/pi-agent/src/lib.rs`.
- [ ] Add the `ToolExecutionMode`, hook context/result structs, hook type aliases, `AgentToolUpdateCallback`, and the `AgentEvent::ToolExecutionUpdate` variant (signatures above). Add the three new `AgentLoopConfig` fields; default `tool_execution: Parallel`, hooks `None` in `::new`.
- [ ] Re-export the new public types from `lib.rs`.
- [ ] Tests: construct each hook result with `Default`; assert `ToolExecutionMode::default() == Parallel`; assert `AgentLoopConfig::new(model).tool_execution == Parallel`.
- [ ] Gate + commit: `feat(pi-agent): add tool-execution modes, hooks, and update event types`.

### Task 3.2: Extend AgentTool with execution_mode + on_update
**Files:** modify `crates/pi-agent/src/tool.rs`; update the in-module test tool.
- [ ] Add the default `execution_mode` method and the `on_update: &AgentToolUpdateCallback` parameter to `execute`.
- [ ] Update the test `EchoTool` to the new signature (ignore `on_update`).
- [ ] Add a test: a tool that calls `on_update(...)` once then returns; invoke it with a capturing callback (e.g. an `Arc<Mutex<Vec<AgentToolResult>>>` push) and assert the partial was delivered.
- [ ] Gate + commit: `feat(pi-agent): add execution_mode and on_update to AgentTool`.

### Task 3.3: prepare/execute/finalize pipeline (sequential, with hooks)
**Files:** modify `crates/pi-agent/src/agent_loop.rs`.
- [ ] Port `prepareToolCall`: find tool (missing → immediate error result); run `before_tool_call` hook if set — on `block` return an immediate error result whose text is `reason` (or a default); honor cancel (aborted → immediate error). Return a `Prepared { tool_call, tool: Arc<dyn AgentTool>, args }` or `Immediate { result, is_error }` enum. (Arg schema validation stays deferred — pass raw args.)
- [ ] Port `executePreparedToolCall`: call `tool.execute(..., &on_update)` where `on_update` emits `AgentEvent::ToolExecutionUpdate`; map `Err` → error result. (For sequential, await the update emissions inline.)
- [ ] Port `finalizeExecutedToolCall`: run `after_tool_call` hook if set; patch fields per `AfterToolCallResult` field-by-field merge semantics (only provided fields replace; hook error → error result).
- [ ] Rewrite `execute_tool_calls_sequential` to use these stages, emitting `tool_execution_start` → (updates) → `tool_execution_end` → tool-result `message_start`/`message_end`, in pi's order; keep the per-call cancel break and `terminate` batching.
- [ ] Tests: `before_tool_call` returning `{block:true, reason}` → tool NOT executed, error result carries reason; `after_tool_call` patching `content`/`is_error`/`terminate` (assert each); hook-not-set path unchanged (existing tests still pass).
- [ ] Gate + commit: `feat(pi-agent): add prepare/execute/finalize tool pipeline with hooks`.

### Task 3.4: Parallel execution driver + dispatch
**Files:** modify `crates/pi-agent/src/agent_loop.rs`.
- [ ] Add `execute_tool_calls` dispatcher: choose sequential if `config.tool_execution == Sequential` OR any called tool's `execution_mode() == Some(Sequential)`; else parallel. (Port `executeToolCalls` lines ~373–388.)
- [ ] Port `executeToolCallsParallel`: prepare each call sequentially (so `before_tool_call`/immediate results keep source order and cancel semantics); for `Prepared` calls, build async tasks (own `Arc<dyn AgentTool>` clones + owned args) and run them concurrently; emit `tool_execution_end` in COMPLETION order; then build tool-result messages and emit their `message_start`/`message_end` in SOURCE order. Use `futures::stream::FuturesUnordered` (completion order) collected back into source order by index, matching pi's `executeToolCallsParallel` (lines ~451–516).
- [ ] Wire `run_loop` to call `execute_tool_calls` (the dispatcher) instead of the sequential fn directly.
- [ ] Tests:
  - parallel (default) with two echo tools in one assistant message → both tool-result messages present in SOURCE order; loop continues.
  - a tool with `execution_mode() == Some(Sequential)` present → forces the sequential path (assert via an observable side effect, e.g. a shared counter capturing start order, or simply that results are correct and ordered).
  - `config.tool_execution = Sequential` honored.
  - `terminate=true` across a parallel batch still stops the loop.
- [ ] Gate (full `cargo test` + `clippy --all-targets`) + commit: `feat(pi-agent): add parallel tool execution and mode dispatch`.

### Task 3.5: Update integration test + final gate
**Files:** modify `crates/pi-agent/tests/loop_contract.rs`.
- [ ] Update the integration `EchoTool` to the new `execute` signature.
- [ ] Add an integration assertion that a hook (e.g. `before_tool_call` blocking a named tool) is honored end-to-end through `agent_loop`.
- [ ] Final gate: `cargo test && cargo fmt --check && cargo clippy --all-targets -- -D warnings`.
- [ ] Commit: `test(pi-agent): cover hooks and parallel execution through public API`.

## Self-review checklist (author)
- Coverage: hooks (before/after), pipeline (prepare/execute/finalize), parallel + completion/source ordering, mode dispatch (config + per-tool), `tool_execution_update`, `terminate` batching preserved. Steering/follow-up/actor explicitly deferred to Phase 4.
- Consistency: `ToolExecutionMode`, `Before/AfterToolCallContext/Result`, `BeforeToolCall`/`AfterToolCall`, `AgentToolUpdateCallback`, the new `execute` signature, `AgentEvent::ToolExecutionUpdate` — used identically across tasks.
- Risk spots for implementer: `BoxFuture<'static>` hook closures (clone owned data in); `FuturesUnordered` + reindex for completion-vs-source ordering; updating ALL existing `AgentTool` impls (unit tests + integration) to the new `execute` signature; `Send` of parallel task futures (Arc tools + owned args).
```
