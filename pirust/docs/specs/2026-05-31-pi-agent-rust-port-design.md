# Design: Faithful Rust port of `pi-agent-core`

Status: approved (brainstorming complete)
Scope: the `agent` package only (the LLM `ai` layer is stubbed via a trait + faux provider)
Location: all work lives under `pirust/`

## 1. Goal

Reproduce the behavior of `@earendil-works/pi-agent-core` (the TypeScript agent runtime) as a
faithful port in Rust. "Faithful" means the same feature set and observable behavior:

- the agent loop (streaming a turn, reconstructing the assistant message, executing tool calls,
  steering/follow-up queues, abort/cancellation);
- the durable harness (append-only JSONL session tree, forking, compaction, branch summaries,
  skills, hooks, durable state, resume);
- the execution-environment abstraction (`FileSystem` + `Shell`).

The port is also a vehicle for learning idiomatic Rust, so each build phase is scoped to compile,
pass tests, and exercise a specific Rust concept.

## 2. Scope

In scope (this spec):

- A new Cargo workspace at `pirust/`.
- `pi-agent` crate: the faithful port of `pi-agent-core`.
- `pi-ai` crate: MINIMAL — only the shared LLM types, the `LlmProvider` trait (the streaming
  contract), and a `faux` mock provider for tests. No real providers.

Out of scope (later / other specs):

- Real LLM providers (Anthropic, OpenAI, Google, Bedrock, …) — that is the `ai` package port.
- The `tui` and `coding-agent` packages.
- The transport `proxy` (HTTP) is included but deferred to the last phase and may be dropped if
  it is not needed for agent-only fidelity.

## 3. Non-goals

- Performance parity or optimization. Correctness and faithful behavior first.
- Matching the TS file layout byte-for-byte. We mirror package/module boundaries, not line order.
- Backward compatibility with pi's on-disk JSONL session format at the byte level (we reproduce
  the *structure* and *semantics*; exact field naming can differ where Rust idiom dictates).
- Full type fidelity in the minimal `pi-ai` crate (Phase 1). Its types are a deliberate SUBSET of
  pi's real `packages/ai/src/types.ts`, scoped to what the agent loop needs against the faux
  provider. Known divergences to reconcile when the real `ai` package is ported:
  - `StopReason` uses `endTurn/maxTokens/toolUse/stopSequence/aborted/error`; pi's actual wire
    values are `stop/length/toolUse/error/aborted`.
  - `Usage` omits `totalTokens` and the nested `cost {…}` object.
  - `AssistantMessage` omits pi's `api`, `responseId`, `responseModel`, `diagnostics`,
    `errorMessage`; error text currently lives only on the `Error` event as a bare `String`.
  - `ToolResultMessage` omits `details`; `Context` uses `system`/non-optional `tools` vs pi's
    `systemPrompt`/optional `tools`.
  This is intentional for the faux-only slice and tracked here so it is a decision, not drift.

## 4. Architecture

### 4.1 Workspace

```
pirust/
├── Cargo.toml                # [workspace] members = ["crates/*"]
├── crates/
│   ├── pi-ai/                # minimal contract crate (types + trait + faux)
│   │   ├── Cargo.toml
│   │   └── src/
│   │       ├── lib.rs
│   │       ├── types.rs      # Message, content, ToolCall, Usage, StopReason, Model, ThinkingLevel
│   │       ├── provider.rs   # LlmProvider trait + AssistantMessageStream
│   │       ├── events.rs     # AssistantMessageEvent
│   │       └── faux.rs       # scripted mock provider for tests
│   └── pi-agent/             # the faithful port
│       ├── Cargo.toml
│       └── src/
│           ├── lib.rs
│           ├── types.rs            # AgentLoopConfig, AgentEvent, AgentTool, ThinkingLevel re-export
│           ├── agent_loop.rs       # the core loop
│           ├── agent.rs            # the stateful Agent (actor)
│           ├── proxy.rs            # transport proxy (deferred)
│           └── harness/
│               ├── mod.rs
│               ├── agent_harness.rs
│               ├── env/            # FileSystem + Shell traits + tokio impl
│               ├── session/        # storage trait, memory + jsonl impls, entry enum, tree
│               ├── compaction/     # cut-point + LLM summary + branch summaries
│               └── skills.rs       # discovery + frontmatter + system-prompt formatting
└── docs/specs/                # this document
```

Dependency direction matches the real repo: `pi-agent` → `pi-ai`.

### 4.2 Core stack choices

| Concern | TS (pi) | Rust (pirust) |
|---|---|---|
| Async runtime | Node event loop | tokio |
| Event stream | async-iterable + `.result()` | `Stream<Item = AssistantMessageEvent>` over `mpsc` + `oneshot` for the final `AssistantMessage` |
| Cancellation | `AbortSignal`/`AbortController` | `tokio_util::sync::CancellationToken` |
| Errors | typed classes, stable codes | `thiserror` enums (one per family); codes are variants |
| Serialization | `JSON.stringify` | `serde` + `serde_json` (line-delimited JSONL) |
| Tool schemas | typebox `TSchema` | `schemars` (derive JSON Schema) |
| Skill discovery / ignore | `ignore` npm pkg | `ignore` crate (ripgrep lineage) |
| Frontmatter | manual + `yaml` | `serde_yaml` + manual `---` split (or `gray_matter`) |
| IDs | `uuid` | `uuid` crate |
| Dyn async traits | plain methods | `async-trait` for `dyn` dispatch |

### 4.3 Streaming model

The provider returns an `AssistantMessageStream`:

- it is a `Stream<Item = AssistantMessageEvent>` (events fed through a `tokio::sync::mpsc`
  channel, surfaced via `tokio_stream::wrappers::ReceiverStream`);
- the terminal `Done` event carries the final `AssistantMessage`; a `oneshot` also resolves with
  the final `Result<AssistantMessage, ProviderError>` so consumers can `await` the result
  directly, mirroring pi's `EventStream.result()`.

Event variants mirror pi: `Start`, `TextStart/Delta/End`, `ThinkingStart/Delta/End`,
`ToolCallStart/Delta/End`, `Done`, `Error`. The agent loop reconstructs a partial
`AssistantMessage` from the deltas as they arrive (for streaming UIs) and finalizes on `Done`.

### 4.4 Agent concurrency model — DECISION: actor

The TS `Agent` is a mutable object mutated by the loop while external callers (`abort`, `steer`,
`prompt`, `followUp`) act on it concurrently. We implement this as an **actor**:

- a tokio task owns the `Agent` state;
- external API methods send commands over an `mpsc` command channel;
- `AgentEvent`s are published over a `tokio::sync::broadcast` channel that subscribers consume;
- cancellation propagates via a `CancellationToken`.

Rationale: idiomatic Rust for a concurrently-controlled stateful object, no locking across
`.await`, and it teaches the dominant Rust concurrency pattern. (`Arc<Mutex<AgentState>>` was the
considered alternative — a more literal port, but lock-across-await is a common beginner hazard
and less idiomatic.)

### 4.5 Error model

One `thiserror` enum per family, mirroring pi's stable codes as variants:

- `FileError` (not_found, permission_denied, is_directory, invalid, …)
- `ExecutionError` (aborted, timeout, shell_unavailable, spawn_error, callback_error)
- `SessionError` (not_found, invalid_session, invalid_entry, invalid_fork_target, storage)
- `CompactionError`, `BranchSummaryError` (aborted, summarization_failed, invalid_session)
- `AgentHarnessError` (busy, invalid_state, invalid_argument, session, hook, auth, compaction,
  branch_summary)
- `ProviderError` (in `pi-ai`)

Public fns return `Result<T, E>`; context-transform callbacks never panic (return a safe fallback,
matching pi's `convertToLlm`/`transformContext` contract).

## 5. Module mapping

| pi-agent-core | pirust module |
|---|---|
| `types.ts` | `pi-ai::types` (LLM types) + `pi-agent::types` (agent config/events/tool trait) |
| `agent-loop.ts` | `pi-agent::agent_loop` |
| `agent.ts` | `pi-agent::agent` |
| `proxy.ts` | `pi-agent::proxy` (deferred) |
| `harness/env/nodejs.ts` | `pi-agent::harness::env` |
| `harness/session/*` | `pi-agent::harness::session` |
| `harness/compaction/*` | `pi-agent::harness::compaction` |
| `harness/skills.ts` | `pi-agent::harness::skills` |
| `harness/system-prompt.ts`, `prompt-templates.ts`, `messages.ts` | folded into `harness` + `types` |
| `harness/agent-harness.ts` | `pi-agent::harness::agent_harness` |

## 6. Testing & method

- Faithful port includes porting pi's tests. For each module, port the matching vitest file
  (e.g. `agent-loop.test.ts` → `agent_loop` tests) as Rust `#[tokio::test]`s.
- All tests drive off the **faux provider** — no API keys, no network.
- Test-first (TDD) per module: write the failing test, implement, green, refactor.
- Each phase is "done" only when the workspace compiles AND its tests pass (`cargo test`).
- Lint/format gate: `cargo fmt --check` + `cargo clippy -- -D warnings` per phase.

## 7. Build order (phased; each phase compiles + tests + teaches a Rust concept)

| Phase | Deliverable | Rust concepts |
|---|---|---|
| 0 | Workspace scaffold: `pirust/` + `pi-ai` + `pi-agent` crates, CI/test config | cargo workspaces, modules, `Cargo.toml` |
| 1 | `pi-ai` contract: core types + `LlmProvider` trait + event stream + faux provider | enums/structs, serde, async streams, channels, traits |
| 2 | Agent loop (sequential): stream→reconstruct→tool calls→events→abort | async control flow, ownership, `Result`, `CancellationToken` |
| 3 | Tool execution depth: parallel exec, before/after hooks, result patching, terminate | futures concurrency (`join`/`select`), `async-trait` |
| 4 | `Agent` actor: command channel, broadcast events, queues (steer/follow-up, all/one-at-a-time), prompt/continue/abort/wait_for_idle/reset, subscribers | actor pattern, `mpsc`/`broadcast`, task ownership |
| 5 | Execution env: `FileSystem` + `Shell` traits + tokio impl + error types | `tokio::fs`, `tokio::process`, trait objects, `thiserror` |
| 6 | Session storage: entry enum (serde-tagged), `MemorySessionStorage`, `JsonlSessionStorage` (append-only, leaf tracking, tree/fork), context reducer | serde enums, file I/O, tree structures |
| 7 | Harness: wire loop + session + hooks + durable state (model/thinking/active-tools changes, queue state, op markers) + resume | composition, larger state machines |
| 8 | Compaction + branch summarization: token cut-point algo, LLM summary via the trait, fileOps tracking | algorithms, more async |
| 9 | Skills + system prompt + templates: discovery (`ignore`), frontmatter, `<available_skills>` formatting, system-prompt callbacks | filesystem walking, string formatting |
| 10 | Transport proxy (optional, last): server-proxied streaming | HTTP (reqwest/axum), event (de)serialization |

## 8. Risks & open questions

- **JSONL tree fidelity**: pi's session is an append-only tree with leaf tracking and forking.
  Reproducing tree navigation + `buildSessionContext` reduction is the most intricate part
  (phase 6); budget extra time.
- **Actor vs. ergonomics**: the actor model adds channel plumbing the TS doesn't have. If it
  fights the loop in phase 4, fall back to `Arc<Mutex>` for the `Agent` only (loop stays as-is).
- **`schemars` vs typebox**: JSON Schema output may differ in shape from typebox; tool-schema
  tests assert on semantics, not exact JSON.
- **Compaction token counting**: pi uses provider usage data + heuristics. With only the faux
  provider, phase 8 tests assert cut-point logic against scripted usage numbers, not a real
  tokenizer.

## 9. First implementation target

After spec approval, the implementation plan will detail **Phase 0 + Phase 1** (workspace scaffold
+ the `pi-ai` contract crate with the faux provider), since Phase 1 unblocks the agent loop.
