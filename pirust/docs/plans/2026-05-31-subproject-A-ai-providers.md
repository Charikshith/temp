# Sub-project A — Real AI Providers (Anthropic + OpenAI) Implementation Plan

> REQUIRED SUB-SKILL: subagent-driven-development. TDD, checkbox steps.

**Goal:** Make the agent runnable against a real model by implementing concrete `LlmProvider`s — **Anthropic Messages API** and **OpenAI Chat Completions** — over `reqwest`/SSE, mapping to the EXISTING `pi-ai` types. The agent/harness already take `Arc<dyn LlmProvider>`; this provides real ones alongside the faux mock.

**Architecture:** New crate `pirust/crates/pi-ai-providers` depending on `pi-ai` (keeps `pi-ai` the pure contract; isolates HTTP deps). Each provider: build the provider-specific request JSON from `StreamRequest` (model + `Context` + tools + options), POST with streaming, parse the provider's SSE events into our `pi_ai::AssistantMessageEvent` (reconstructing the final `AssistantMessage` for the terminal `Done`, mirroring the Phase-10 proxy mapper), mapping the provider's stop reason + usage to our slim types.

**Scope decisions (made for you; faithful-but-pragmatic):**
- Map into the EXISTING slim `pi-ai` types (no full type-fidelity refactor): Anthropic `end_turn`→`StopReason::EndTurn`, `max_tokens`→`MaxTokens`, `tool_use`→`ToolUse`; OpenAI `stop`→`EndTurn`, `length`→`MaxTokens`, `tool_calls`→`ToolUse`. Usage maps input/output (+cache where available).
- API keys from env (`ANTHROPIC_API_KEY`/`OPENAI_API_KEY`) or explicit ctor arg.
- `Model` is the existing slim struct; accept a model id string.
- **Deferred:** the other ~23 providers, the generated model catalog (hand-curate none — caller passes model id), OAuth, prompt-cache tuning, image/thinking-block fidelity beyond text+toolcall (port thinking if cheap).

**Port faithfully from** (READ): `packages/ai/src/providers/anthropic.ts`, `packages/ai/src/providers/openai-completions.ts`, `packages/ai/src/providers/transform-messages.ts`, `packages/ai/src/types.ts` (the request/response shapes). Check `node_modules/@anthropic-ai/sdk` / `node_modules/openai` for exact REST/SSE field names — don't guess.

---

## Notes for the executor
- Work in `pirust/`; new crate `crates/pi-ai-providers` (add to workspace members). Commit into the nested repo; explicit paths only. Prereq: `cargo test` green (272 tests). Verify first.
- Deps: `reqwest = { version="0.12", default-features=false, features=["json","stream","rustls-tls"] }`, `serde`/`serde_json`, `pi-ai = { path="../pi-ai" }`, `async-trait`, `futures`, `tokio`, `tokio-stream`, `thiserror`. Dev: a mock SSE server (reuse the `tokio::net::TcpListener` pattern from `pi-agent`'s proxy tests) + `tokio` `net`.
- **Testing without API keys:** request-building and SSE-response-parsing are PURE functions — test them exhaustively with canned inputs/fixtures (capture real wire shapes from the SDK docs/node_modules). The live HTTP path: a hermetic mock SSE server returning canned provider events. Add ONE `#[ignore]` live smoke test per provider that runs only when the env key is present (document `cargo test -- --ignored`).
- Gates each task: `cargo test`, `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`.

## Tasks

### Task A.1: Crate scaffold + shared HTTP/SSE plumbing
- [ ] Create `crates/pi-ai-providers` (Cargo.toml + lib.rs), add to workspace `members`.
- [ ] Shared `sse` helper: a byte-buffered line reader over a `reqwest` response `bytes_stream()` that yields complete `data: ` lines (BYTE-level newline split + decode complete lines — reuse the UTF-8-safe approach from `pi-agent/src/proxy.rs`). A `ProviderHttpError` (thiserror). An `EventStream`-returning helper that spawns the request task and feeds an mpsc channel (mirror faux/proxy).
- [ ] Tests: the SSE line reader handles multi-chunk + multibyte-split input (port the proxy's regression).
- [ ] Gate + commit: `feat(pi-ai-providers): scaffold crate and SSE plumbing`.

### Task A.2: Anthropic provider
- [ ] `AnthropicProvider { api_key, base_url }` (`new()` reads `ANTHROPIC_API_KEY`). Build the Messages API request from `StreamRequest`: `model`, `max_tokens`, `system` (from `Context.system`), `messages` (map our `Message`→Anthropic content blocks via a `transform` mirroring `transform-messages.ts`: user/assistant/toolResult, text/image/thinking/toolCall, tool_result blocks), `tools` (from `Context.tools` JSON schema), `stream: true`, optional thinking. Headers: `x-api-key`, `anthropic-version`.
- [ ] Parse the Anthropic SSE event stream (`message_start`/`content_block_start`/`content_block_delta`(text_delta/input_json_delta/thinking_delta)/`content_block_stop`/`message_delta`(stop_reason,usage)/`message_stop`) into our `AssistantMessageEvent`s + reconstruct the final `AssistantMessage` (content blocks, stop_reason, usage) for `Done`. Map errors → `Error` event.
- [ ] `impl LlmProvider for AnthropicProvider`.
- [ ] Tests: pure request-build for a tool-using conversation (assert the JSON shape vs the SDK); pure SSE-parse of a canned Anthropic stream (text + tool_use) → asserts events + final message + stop_reason `ToolUse` + usage; a mock-server round-trip via `collect_result`; one `#[ignore]` live smoke test gated on `ANTHROPIC_API_KEY`.
- [ ] Gate + commit: `feat(pi-ai-providers): add Anthropic Messages provider`.

### Task A.3: OpenAI provider
- [ ] `OpenAiProvider { api_key, base_url }` (`OPENAI_API_KEY`). Build a Chat Completions request: `model`, `messages` (system + mapped user/assistant/tool messages; tool calls as `tool_calls`, tool results as `role:"tool"`), `tools` (function schema), `stream: true`, `stream_options: {include_usage:true}`. Header `Authorization: Bearer`.
- [ ] Parse the Chat Completions SSE deltas (`choices[].delta.content`, `.tool_calls[].function.{name,arguments}`, `finish_reason`, trailing `usage`) into our events + final message (assemble streamed tool-call argument fragments; map `finish_reason` stop/length/tool_calls). `[DONE]` sentinel ends the stream.
- [ ] `impl LlmProvider for OpenAiProvider`.
- [ ] Tests: pure request-build; pure SSE-parse of a canned OpenAI stream (text + streamed tool call) → events + final message + `ToolUse` + usage; mock-server round-trip; `#[ignore]` live smoke gated on `OPENAI_API_KEY`.
- [ ] Gate + commit: `feat(pi-ai-providers): add OpenAI Chat Completions provider`.

### Task A.4: Re-exports + end-to-end agent wiring
- [ ] Re-export both providers from the crate root.
- [ ] Integration test `tests/agent_with_provider.rs`: build an `AgentHarness` (or `run_agent_loop`) with a mock-server-backed Anthropic provider + a simple tool, run a turn, assert the transcript — proving a real provider drives the agent end-to-end (no API key needed; uses the mock).
- [ ] Final gate: `cargo test && cargo fmt --check && cargo clippy --all-targets -- -D warnings`.
- [ ] Commit: `feat(pi-ai-providers): wire a real provider through the agent (mock e2e)`.

## Self-review (author)
- Coverage: SSE plumbing (A.1); Anthropic req-build + SSE-parse + LlmProvider (A.2); OpenAI same (A.3); e2e agent wiring (A.4). Deferred providers/catalog/OAuth/type-fidelity documented.
- Consistency: `AnthropicProvider`/`OpenAiProvider` implement the existing `pi_ai::LlmProvider`, emit `pi_ai::AssistantMessageEvent` (final message on `Done`), reuse the slim `pi-ai` types.
- Risk spots: exact provider wire field names (READ node_modules SDK types, don't guess); the message `transform` (tool_result blocks, image/thinking); streamed tool-call argument fragment assembly (mirror MessageAccumulator); SSE UTF-8 byte-buffering; stop-reason/usage mapping; keeping live tests `#[ignore]` so CI/no-key runs stay green.
```
