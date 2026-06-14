# pi-agent Rust Port — Phase 10 (Transport Proxy) Implementation Plan

> REQUIRED SUB-SKILL: subagent-driven-development. TDD, checkbox steps. FINAL phase.

**Goal:** Port pi's `streamProxy` — an `LlmProvider` that routes LLM calls through a proxy server (the server owns auth/provider access and streams back bandwidth-stripped events; the client reconstructs the message). This is the capstone; the agent already works end-to-end with the faux provider, so the proxy is an alternative provider transport.

**Architecture:** New `pi-agent::proxy` module (pi puts `proxy.ts` in the agent package, not ai). Two clean halves: (1) a PURE, fully-tested event mapper — `ProxyEvent` (serde) + a reconstruction accumulator + `process_proxy_event` that maps bandwidth-stripped proxy events to our `pi_ai::AssistantMessageEvent`s and builds the final `AssistantMessage` for the terminal `Done` (our events are pure deltas with the final message on `Done`, so the proxy provider reconstructs it here); and (2) a thin `ProxyProvider` implementing `LlmProvider` that does the HTTP POST + SSE read and drives the mapper.

**Port faithfully from** (READ): `packages/agent/src/proxy.ts` (whole file — `ProxyAssistantMessageEvent`, `streamProxy`, `processProxyEvent`, the SSE `data: ` line framing, the partial reconstruction).

---

## Notes for the executor
- Work in `pirust/`; commit into the nested repo; explicit paths only. Prereq: `cargo test` green (≈252 tests after Phase 9). Verify first.
- Add an HTTP client to `crates/pi-agent/Cargo.toml`: `reqwest = { version = "0.12", default-features = false, features = ["json", "stream", "rustls-tls"] }` (rustls, not openssl). For the mock-server test, `axum`/`hyper` or a tiny `tokio::net::TcpListener` SSE responder as a dev-dependency — OR skip the live HTTP test and cover only the pure mapper (acceptable; note it).
- Our `pi_ai::AssistantMessageEvent` uses `index` (not pi's `contentIndex`) and carries the final message on `Done`/an error string on `Error`. The proxy events are partial-stripped, so the mapper reconstructs the message itself (reuse the MessageAccumulator pattern from `agent_loop.rs`/Phase 1).
- Gates: `cargo test`, `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`.

## Tasks

### Task 10.1: ProxyEvent types + pure event mapper (the tested core)
**Files:** new `crates/pi-agent/src/proxy.rs` (or `proxy/mod.rs` + `proxy/event.rs`); `lib.rs`.
- [ ] `ProxyEvent` enum, serde `#[serde(tag="type", rename_all="snake_case", rename_all_fields="camelCase")]` (or per-field rename if needed — round-trip tests gate it): `Start`, `TextStart{content_index}`, `TextDelta{content_index, delta}`, `TextEnd{content_index, content_signature?}`, `ThinkingStart/Delta/End` (same shape), `ToolCallStart{content_index, id, tool_name}`, `ToolCallDelta{content_index, delta}`, `ToolCallEnd{content_index}`, `Done{reason, usage}`, `Error{reason, error_message?, usage}`. Match the `data:` JSON wire shape from proxy.ts:36–57 (`contentIndex`, `toolName`, `errorMessage`).
- [ ] A `ProxyReconstructor` (accumulator) + `process_proxy_event(&ProxyEvent, &mut ProxyReconstructor) -> Option<AssistantMessageEvent>` porting `processProxyEvent` (proxy.ts:238–367): build partial content by `content_index` (text/thinking/toolCall with streaming-JSON arg parse — reuse the streaming-json approach or `serde_json` best-effort), map to our `AssistantMessageEvent` (`content_index`→`index`); on `Done` emit `Done{ message }` with the reconstructed content + `stop_reason` (map proxy `stop|length|toolUse` → our `StopReason`) + `usage`; on `Error` emit `Error{ message: error_message }`.
- [ ] Tests (pure, no network): feed a canned sequence (start → text_start/delta/end → toolcall_start/delta(args)/end → done) and assert the emitted `AssistantMessageEvent`s in order AND the final `Done` message content (text block + tool call with parsed args + stop_reason/usage). An error sequence → `Error`. `ProxyEvent` serde round-trip for representative variants (camelCase `contentIndex`/`toolName`).
- [ ] Gate + commit: `feat(pi-agent): add proxy event types and pure event mapper`.

### Task 10.2: ProxyProvider (HTTP + SSE) + re-exports
**Files:** `crates/pi-agent/src/proxy.rs`; `Cargo.toml`; `lib.rs`.
- [ ] `ProxyProvider { proxy_url: String, auth_token: String }` implementing `pi_ai::LlmProvider`: on `stream(request)`, spawn a task that POSTs `{ model, context, options }` (serialize the `StreamRequest`; map our `StreamOptions` to the proxy's serializable options subset) to `{proxy_url}/api/stream` with `Authorization: Bearer {auth_token}`; read the response body as a byte stream, buffer + split on `\n`, for each `data: ` line parse a `ProxyEvent` and run `process_proxy_event`, sending the mapped `AssistantMessageEvent`s through the `mpsc` channel (the `EventStream` shape from Phase 1); on HTTP/parse/abort error emit an `Error` event. Return the boxed event stream.
- [ ] Re-export `ProxyProvider` (+ `ProxyEvent` if useful) from `lib.rs`.
- [ ] Test: a live round-trip against a MOCK SSE server (spawn a `tokio::net::TcpListener`/`axum` dev-dep server that replies with a canned `data: {...}\n` stream) — `ProxyProvider` drives it and `collect_result` yields the expected message. If a mock server is impractical, at minimum a test that constructs the provider and asserts a connection error maps to an `Error` event (and note the live path is covered only by the mock or left thin).
- [ ] Final gate: `cargo test && cargo fmt --check && cargo clippy --all-targets -- -D warnings`.
- [ ] Commit: `feat(pi-agent): add ProxyProvider HTTP/SSE transport`.

## Self-review (author)
- Coverage: proxy event types + pure mapper/reconstruction (10.1, fully tested); the HTTP/SSE `ProxyProvider` (10.2, mock-server or thin). Capstone — the agent already runs end-to-end on faux; the proxy is an alternative `LlmProvider`.
- Consistency: `ProxyEvent`/`ProxyReconstructor`/`process_proxy_event`/`ProxyProvider` names; implements the Phase-1 `LlmProvider` contract + emits `pi_ai::AssistantMessageEvent` (with `index`, final message on `Done`).
- Risk spots: the `contentIndex`→`index` mapping + reconstruction (mirror Phase-1 MessageAccumulator); streaming-JSON tool-arg parse (best-effort `serde_json`); SSE `data:` line framing across chunk boundaries (buffer + split, keep the trailing partial line); `reqwest` rustls features (avoid openssl); mapping proxy `StopReason` subset to ours; the mock-server test (keep it hermetic/local). If the live HTTP path can't be cleanly tested, document that the pure mapper (the real logic) is fully covered and the transport shell is thin.
```
