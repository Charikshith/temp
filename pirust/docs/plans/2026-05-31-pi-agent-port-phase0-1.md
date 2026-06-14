# pi-agent Rust Port — Phase 0 + Phase 1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Stand up the `pirust/` Cargo workspace and build the minimal `pi-ai` contract crate — the shared LLM types, the `LlmProvider` streaming trait, and a `faux` mock provider — so the agent loop (Phase 2) has something to build on.

**Architecture:** A Cargo workspace with two crates: `pi-ai` (this plan) and `pi-agent` (later phases). `pi-ai` defines the streaming contract pi's agent loop depends on: a provider returns a `Stream` of `AssistantMessageEvent`s whose terminal `Done` event carries the final `AssistantMessage`. The `faux` provider replays scripted event sequences so the whole agent can be tested with no network or API keys.

**Tech Stack:** Rust (edition 2021), tokio (async runtime), `futures`/`tokio-stream` (streaming), `serde`/`serde_json` (JSONL-ready serialization), `async-trait` (dyn async traits), `thiserror` (typed errors).

---

## Notes for the executor

- **Run all commands from the `pirust/` directory** unless stated otherwise.
- **Git isolation:** Phase 0 runs `git init` *inside* `pirust/` so this port is its own repository, nested in the pi working tree. That keeps it out of pi's history and honors "all Rust work lives in `pirust/`." Git will not recurse into the nested repo. All `git add` commands stage explicit paths — never `git add .` at the pi root.
- **Scope:** This plan covers Phase 0 (scaffold) and Phase 1 (the `pi-ai` contract crate) ONLY. Phases 2–10 from the spec each get their own plan.
- **Spec:** `pirust/docs/specs/2026-05-31-pi-agent-rust-port-design.md`.
- **Cancellation** (`CancellationToken`) is intentionally NOT in Phase 1; it is introduced in Phase 2 where the loop actually uses it.

## File structure produced by this plan

```
pirust/
├── .gitignore
├── rust-toolchain.toml
├── Cargo.toml                       # workspace
└── crates/
    ├── pi-ai/
    │   ├── Cargo.toml
    │   └── src/
    │       ├── lib.rs               # module wiring + re-exports
    │       ├── types.rs             # Message, Content, ToolCall, Usage, Model, Context, StreamOptions, …
    │       ├── events.rs            # AssistantMessageEvent
    │       ├── provider.rs          # LlmProvider trait, EventStream, StreamRequest, ProviderError, collect_result
    │       └── faux.rs              # FauxProvider (scripted mock)
    └── pi-agent/
        ├── Cargo.toml               # empty crate for now (filled in Phase 2)
        └── src/
            └── lib.rs
```

---

## Task 0.1: Workspace + crate scaffold

**Files:**
- Create: `pirust/.gitignore`
- Create: `pirust/rust-toolchain.toml`
- Create: `pirust/Cargo.toml`
- Create: `pirust/crates/pi-ai/Cargo.toml`
- Create: `pirust/crates/pi-ai/src/lib.rs`
- Create: `pirust/crates/pi-agent/Cargo.toml`
- Create: `pirust/crates/pi-agent/src/lib.rs`

- [ ] **Step 1: Create `pirust/.gitignore`**

```gitignore
/target
```

- [ ] **Step 2: Create `pirust/rust-toolchain.toml`**

```toml
[toolchain]
channel = "stable"
components = ["rustfmt", "clippy"]
```

- [ ] **Step 3: Create the workspace `pirust/Cargo.toml`**

```toml
[workspace]
resolver = "2"
members = ["crates/pi-ai", "crates/pi-agent"]
```

- [ ] **Step 4: Create `pirust/crates/pi-ai/Cargo.toml`**

```toml
[package]
name = "pi-ai"
version = "0.1.0"
edition = "2021"

[dependencies]
serde = { version = "1", features = ["derive"] }
serde_json = "1"
async-trait = "0.1"
futures = "0.3"
tokio = { version = "1", features = ["rt", "rt-multi-thread", "sync", "macros", "time"] }
tokio-stream = "0.1"
thiserror = "2"
```

- [ ] **Step 5: Create a placeholder `pirust/crates/pi-ai/src/lib.rs`**

```rust
//! pi-ai: minimal LLM contract crate (types + provider trait + faux mock).

#[cfg(test)]
mod tests {
    #[test]
    fn workspace_builds() {
        assert_eq!(2 + 2, 4);
    }
}
```

- [ ] **Step 6: Create `pirust/crates/pi-agent/Cargo.toml`**

```toml
[package]
name = "pi-agent"
version = "0.1.0"
edition = "2021"

[dependencies]
```

- [ ] **Step 7: Create a placeholder `pirust/crates/pi-agent/src/lib.rs`**

```rust
//! pi-agent: faithful Rust port of pi-agent-core (loop + durable harness). Filled in from Phase 2 on.

#[cfg(test)]
mod tests {
    #[test]
    fn crate_builds() {
        assert_eq!(1 + 1, 2);
    }
}
```

- [ ] **Step 8: Verify the workspace builds and tests pass**

Run (from `pirust/`):
```bash
cargo test
```
Expected: compiles; output shows both crates' tests passing, e.g. `test tests::workspace_builds ... ok` and `test tests::crate_builds ... ok`.

- [ ] **Step 9: Verify format + lint are clean**

Run (from `pirust/`):
```bash
cargo fmt --check && cargo clippy -- -D warnings
```
Expected: no output / exit 0.

- [ ] **Step 10: Initialize the nested git repo and commit**

Run (from `pirust/`):
```bash
git init
git add .gitignore rust-toolchain.toml Cargo.toml Cargo.lock crates/pi-ai/Cargo.toml crates/pi-ai/src/lib.rs crates/pi-agent/Cargo.toml crates/pi-agent/src/lib.rs
git commit -m "chore: scaffold pirust workspace with pi-ai and pi-agent crates"
```

---

## Task 1.1: Core LLM types (`types.rs`)

**Files:**
- Create: `pirust/crates/pi-ai/src/types.rs`
- Modify: `pirust/crates/pi-ai/src/lib.rs`

- [ ] **Step 1: Write `pirust/crates/pi-ai/src/types.rs` with the type definitions**

```rust
//! Core LLM data types, ported from pi-ai's `types.ts`.
//! Field names serialize as camelCase to stay close to pi's on-the-wire shapes.

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Normalized reasoning effort level (pi's thinking ladder).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum ThinkingLevel {
    #[default]
    Off,
    Minimal,
    Low,
    Medium,
    High,
    XHigh,
}

/// Why the model stopped generating.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum StopReason {
    EndTurn,
    MaxTokens,
    ToolUse,
    StopSequence,
    Aborted,
    Error,
}

/// Token accounting for one assistant turn.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Usage {
    #[serde(default)]
    pub input: u64,
    #[serde(default)]
    pub output: u64,
    #[serde(default)]
    pub cache_read: u64,
    #[serde(default)]
    pub cache_write: u64,
}

/// A model's request to call a tool.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments: Value,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub thought_signature: Option<String>,
}

/// A single content block within a message.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "camelCase")]
pub enum Content {
    Text {
        text: String,
        #[serde(skip_serializing_if = "Option::is_none", default)]
        text_signature: Option<String>,
    },
    Image {
        data: String,
        mime_type: String,
    },
    Thinking {
        thinking: String,
        #[serde(skip_serializing_if = "Option::is_none", default)]
        thinking_signature: Option<String>,
        #[serde(default)]
        redacted: bool,
    },
    ToolCall(ToolCall),
}

impl Content {
    pub fn text(s: impl Into<String>) -> Self {
        Content::Text {
            text: s.into(),
            text_signature: None,
        }
    }
}

/// A message in the conversation. Internally tagged by `role`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "role", rename_all = "camelCase")]
pub enum Message {
    User(UserMessage),
    Assistant(AssistantMessage),
    ToolResult(ToolResultMessage),
}

impl Message {
    /// Convenience constructor for a plain user-text message.
    pub fn user_text(s: impl Into<String>) -> Self {
        Message::User(UserMessage {
            content: vec![Content::text(s)],
            timestamp: None,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UserMessage {
    pub content: Vec<Content>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub timestamp: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AssistantMessage {
    pub content: Vec<Content>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub model: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub provider: Option<String>,
    #[serde(default)]
    pub usage: Usage,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub stop_reason: Option<StopReason>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub timestamp: Option<String>,
}

impl AssistantMessage {
    /// Convenience constructor for a plain assistant-text message.
    pub fn text(s: impl Into<String>) -> Self {
        AssistantMessage {
            content: vec![Content::text(s)],
            model: None,
            provider: None,
            usage: Usage::default(),
            stop_reason: Some(StopReason::EndTurn),
            timestamp: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ToolResultMessage {
    pub tool_call_id: String,
    pub tool_name: String,
    pub content: Vec<Content>,
    #[serde(default)]
    pub is_error: bool,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub timestamp: Option<String>,
}

/// A slim model descriptor. Expanded when the real `ai` package is ported.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Model {
    pub id: String,
    pub provider: String,
    #[serde(default)]
    pub context_window: u32,
    #[serde(default)]
    pub max_tokens: u32,
    #[serde(default)]
    pub supports_thinking: bool,
    #[serde(default)]
    pub supports_images: bool,
}

/// The JSON-schema description of a tool that the provider sends to the model.
/// (Distinct from the agent's executable tool, which is defined in `pi-agent`.)
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolSchema {
    pub name: String,
    pub description: String,
    pub parameters: Value,
}

/// Everything the provider needs about the conversation for one request.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Context {
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub system: Option<String>,
    pub messages: Vec<Message>,
    #[serde(default)]
    pub tools: Vec<ToolSchema>,
}

/// Runtime knobs for a stream request. Not serialized (runtime-only).
#[derive(Debug, Clone)]
pub struct StreamOptions {
    pub max_tokens: u32,
    pub thinking_level: ThinkingLevel,
    pub temperature: Option<f32>,
}

impl Default for StreamOptions {
    fn default() -> Self {
        StreamOptions {
            max_tokens: 4096,
            thinking_level: ThinkingLevel::Off,
            temperature: None,
        }
    }
}
```

- [ ] **Step 2: Wire the module into `lib.rs`**

Replace the entire contents of `pirust/crates/pi-ai/src/lib.rs` with:

```rust
//! pi-ai: minimal LLM contract crate (types + provider trait + faux mock).

pub mod types;

pub use types::{
    AssistantMessage, Content, Context, Message, Model, StopReason, StreamOptions, ThinkingLevel,
    ToolCall, ToolResultMessage, ToolSchema, Usage, UserMessage,
};
```

- [ ] **Step 3: Append serialization round-trip tests to `types.rs`**

Append to the bottom of `pirust/crates/pi-ai/src/types.rs`:

```rust
#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn user_message_serializes_with_role_and_type_tags() {
        let msg = Message::user_text("hello");
        let value = serde_json::to_value(&msg).unwrap();
        assert_eq!(
            value,
            json!({
                "role": "user",
                "content": [{ "type": "text", "text": "hello" }]
            })
        );
    }

    #[test]
    fn message_round_trips_through_json() {
        let msg = Message::user_text("round trip");
        let encoded = serde_json::to_string(&msg).unwrap();
        let decoded: Message = serde_json::from_str(&encoded).unwrap();
        assert_eq!(msg, decoded);
    }

    #[test]
    fn tool_call_content_carries_type_tag() {
        let content = Content::ToolCall(ToolCall {
            id: "call_1".into(),
            name: "read".into(),
            arguments: json!({ "path": "a.txt" }),
            thought_signature: None,
        });
        let value = serde_json::to_value(&content).unwrap();
        assert_eq!(value["type"], "toolCall");
        assert_eq!(value["name"], "read");
        assert_eq!(value["arguments"]["path"], "a.txt");
    }

    #[test]
    fn thinking_level_serializes_camel_case() {
        assert_eq!(
            serde_json::to_string(&ThinkingLevel::XHigh).unwrap(),
            "\"xHigh\""
        );
    }

    #[test]
    fn assistant_message_omits_none_fields() {
        let value = serde_json::to_value(AssistantMessage::text("hi")).unwrap();
        assert_eq!(value["role"], "assistant");
        assert!(value.get("model").is_none(), "None model must be omitted");
        assert_eq!(value["stopReason"], "endTurn");
    }
}
```

- [ ] **Step 4: Run the tests to verify they pass**

Run (from `pirust/`):
```bash
cargo test -p pi-ai
```
Expected: all five tests pass (`user_message_serializes_with_role_and_type_tags`, `message_round_trips_through_json`, `tool_call_content_carries_type_tag`, `thinking_level_serializes_camel_case`, `assistant_message_omits_none_fields`).

- [ ] **Step 5: Verify format + lint**

Run (from `pirust/`):
```bash
cargo fmt --check && cargo clippy -- -D warnings
```
Expected: clean.

- [ ] **Step 6: Commit**

```bash
git add crates/pi-ai/src/types.rs crates/pi-ai/src/lib.rs Cargo.lock
git commit -m "feat(pi-ai): add core LLM types with serde round-trip tests"
```

---

## Task 1.2: Event type + provider trait (`events.rs`, `provider.rs`)

**Files:**
- Create: `pirust/crates/pi-ai/src/events.rs`
- Create: `pirust/crates/pi-ai/src/provider.rs`
- Modify: `pirust/crates/pi-ai/src/lib.rs`

- [ ] **Step 1: Create `pirust/crates/pi-ai/src/events.rs`**

```rust
//! Streaming events emitted by a provider during one assistant turn.
//! Ported from pi-ai's `AssistantMessageEvent`. The terminal `Done` event
//! carries the fully reconstructed message.

use crate::types::AssistantMessage;

#[derive(Debug, Clone, PartialEq)]
pub enum AssistantMessageEvent {
    Start,
    TextStart { index: usize },
    TextDelta { index: usize, delta: String },
    TextEnd { index: usize },
    ThinkingStart { index: usize },
    ThinkingDelta { index: usize, delta: String },
    ThinkingEnd { index: usize },
    ToolCallStart { index: usize, id: String, name: String },
    ToolCallDelta { index: usize, args_delta: String },
    ToolCallEnd { index: usize },
    Done { message: AssistantMessage },
    Error { message: String },
}
```

- [ ] **Step 2: Create `pirust/crates/pi-ai/src/provider.rs`**

```rust
//! The provider contract the agent loop depends on.

use async_trait::async_trait;
use futures::{Stream, StreamExt};
use std::pin::Pin;
use thiserror::Error;

use crate::events::AssistantMessageEvent;
use crate::types::{AssistantMessage, Context, Model, StreamOptions};

/// A boxed, pinned stream of streaming events. The single item the agent loop
/// consumes; the terminal `Done`/`Error` event ends it.
pub type EventStream = Pin<Box<dyn Stream<Item = AssistantMessageEvent> + Send>>;

/// Everything needed to start one streamed turn. Owned (not borrowed) so it can
/// cross `async`/task boundaries without lifetime gymnastics.
#[derive(Debug, Clone)]
pub struct StreamRequest {
    pub model: Model,
    pub context: Context,
    pub options: StreamOptions,
}

/// Errors surfaced when collecting a final result from a stream.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum ProviderError {
    #[error("provider request failed: {0}")]
    Request(String),
    #[error("stream ended without a terminal Done or Error event")]
    NoTerminalEvent,
}

/// The streaming LLM contract. Real providers and the faux mock implement this.
#[async_trait]
pub trait LlmProvider: Send + Sync {
    async fn stream(&self, request: StreamRequest) -> EventStream;
}

/// Drive a stream to completion and return the final assistant message.
/// Used by the agent loop and by tests that don't care about intermediate deltas.
pub async fn collect_result(mut stream: EventStream) -> Result<AssistantMessage, ProviderError> {
    while let Some(event) = stream.next().await {
        match event {
            AssistantMessageEvent::Done { message } => return Ok(message),
            AssistantMessageEvent::Error { message } => {
                return Err(ProviderError::Request(message))
            }
            _ => {}
        }
    }
    Err(ProviderError::NoTerminalEvent)
}
```

- [ ] **Step 3: Wire both modules into `lib.rs`**

Replace the entire contents of `pirust/crates/pi-ai/src/lib.rs` with:

```rust
//! pi-ai: minimal LLM contract crate (types + provider trait + faux mock).

pub mod events;
pub mod provider;
pub mod types;

pub use events::AssistantMessageEvent;
pub use provider::{collect_result, EventStream, LlmProvider, ProviderError, StreamRequest};
pub use types::{
    AssistantMessage, Content, Context, Message, Model, StopReason, StreamOptions, ThinkingLevel,
    ToolCall, ToolResultMessage, ToolSchema, Usage, UserMessage,
};
```

- [ ] **Step 4: Add a test for `collect_result` against an in-memory stream**

Append to the bottom of `pirust/crates/pi-ai/src/provider.rs`:

```rust
#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::AssistantMessage;
    use futures::stream;

    #[tokio::test]
    async fn collect_result_returns_done_message() {
        let events = vec![
            AssistantMessageEvent::Start,
            AssistantMessageEvent::Done {
                message: AssistantMessage::text("final"),
            },
        ];
        let s: EventStream = Box::pin(stream::iter(events));
        let msg = collect_result(s).await.unwrap();
        assert_eq!(msg, AssistantMessage::text("final"));
    }

    #[tokio::test]
    async fn collect_result_surfaces_error_event() {
        let events = vec![AssistantMessageEvent::Error {
            message: "boom".into(),
        }];
        let s: EventStream = Box::pin(stream::iter(events));
        let err = collect_result(s).await.unwrap_err();
        assert_eq!(err, ProviderError::Request("boom".into()));
    }

    #[tokio::test]
    async fn collect_result_errors_without_terminal_event() {
        let events = vec![AssistantMessageEvent::Start];
        let s: EventStream = Box::pin(stream::iter(events));
        let err = collect_result(s).await.unwrap_err();
        assert_eq!(err, ProviderError::NoTerminalEvent);
    }
}
```

- [ ] **Step 5: Run the tests to verify they pass**

Run (from `pirust/`):
```bash
cargo test -p pi-ai
```
Expected: the three new `provider::tests::*` tests pass alongside the Task 1.1 tests.

- [ ] **Step 6: Verify format + lint**

Run (from `pirust/`):
```bash
cargo fmt --check && cargo clippy -- -D warnings
```
Expected: clean.

- [ ] **Step 7: Commit**

```bash
git add crates/pi-ai/src/events.rs crates/pi-ai/src/provider.rs crates/pi-ai/src/lib.rs Cargo.lock
git commit -m "feat(pi-ai): add streaming event type and LlmProvider trait"
```

---

## Task 1.3: Faux provider (`faux.rs`)

**Files:**
- Create: `pirust/crates/pi-ai/src/faux.rs`
- Modify: `pirust/crates/pi-ai/src/lib.rs`

- [ ] **Step 1: Create `pirust/crates/pi-ai/src/faux.rs`**

```rust
//! A scripted mock provider. Push "turns" (event sequences) ahead of time;
//! each `stream()` call replays the next queued turn. Mirrors pi's `faux.ts`
//! and lets the whole agent be tested with no network or API keys.

use std::collections::VecDeque;
use std::sync::Mutex;

use async_trait::async_trait;
use serde_json::Value;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;

use crate::events::AssistantMessageEvent;
use crate::provider::{EventStream, LlmProvider, StreamRequest};
use crate::types::{AssistantMessage, Content, StopReason, ToolCall, Usage};

/// A provider that replays pre-scripted event sequences in order.
pub struct FauxProvider {
    turns: Mutex<VecDeque<Vec<AssistantMessageEvent>>>,
}

impl FauxProvider {
    pub fn new() -> Self {
        FauxProvider {
            turns: Mutex::new(VecDeque::new()),
        }
    }

    /// Queue a raw, fully-specified turn (its last event should be `Done` or `Error`).
    pub fn push_turn(&self, events: Vec<AssistantMessageEvent>) {
        self.turns.lock().unwrap().push_back(events);
    }

    /// Queue a turn that streams `text` as one delta and ends with `Done`.
    pub fn push_text(&self, text: &str) {
        let message = AssistantMessage {
            content: vec![Content::text(text)],
            model: None,
            provider: Some("faux".into()),
            usage: Usage::default(),
            stop_reason: Some(StopReason::EndTurn),
            timestamp: None,
        };
        self.push_turn(vec![
            AssistantMessageEvent::Start,
            AssistantMessageEvent::TextStart { index: 0 },
            AssistantMessageEvent::TextDelta {
                index: 0,
                delta: text.to_string(),
            },
            AssistantMessageEvent::TextEnd { index: 0 },
            AssistantMessageEvent::Done { message },
        ]);
    }

    /// Queue a turn that emits a single tool call and ends with `Done`.
    pub fn push_tool_call(&self, id: &str, name: &str, arguments: Value) {
        let tool_call = ToolCall {
            id: id.to_string(),
            name: name.to_string(),
            arguments: arguments.clone(),
            thought_signature: None,
        };
        let message = AssistantMessage {
            content: vec![Content::ToolCall(tool_call)],
            model: None,
            provider: Some("faux".into()),
            usage: Usage::default(),
            stop_reason: Some(StopReason::ToolUse),
            timestamp: None,
        };
        self.push_turn(vec![
            AssistantMessageEvent::Start,
            AssistantMessageEvent::ToolCallStart {
                index: 0,
                id: id.to_string(),
                name: name.to_string(),
            },
            AssistantMessageEvent::ToolCallDelta {
                index: 0,
                args_delta: arguments.to_string(),
            },
            AssistantMessageEvent::ToolCallEnd { index: 0 },
            AssistantMessageEvent::Done { message },
        ]);
    }
}

impl Default for FauxProvider {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl LlmProvider for FauxProvider {
    async fn stream(&self, _request: StreamRequest) -> EventStream {
        let next = self.turns.lock().unwrap().pop_front();
        let (tx, rx) = mpsc::channel(32);
        tokio::spawn(async move {
            match next {
                Some(events) => {
                    for event in events {
                        if tx.send(event).await.is_err() {
                            break;
                        }
                    }
                }
                None => {
                    let _ = tx
                        .send(AssistantMessageEvent::Error {
                            message: "faux: no scripted turn available".into(),
                        })
                        .await;
                }
            }
        });
        Box::pin(ReceiverStream::new(rx))
    }
}
```

- [ ] **Step 2: Export the faux module from `lib.rs`**

Replace the entire contents of `pirust/crates/pi-ai/src/lib.rs` with:

```rust
//! pi-ai: minimal LLM contract crate (types + provider trait + faux mock).

pub mod events;
pub mod faux;
pub mod provider;
pub mod types;

pub use events::AssistantMessageEvent;
pub use faux::FauxProvider;
pub use provider::{collect_result, EventStream, LlmProvider, ProviderError, StreamRequest};
pub use types::{
    AssistantMessage, Content, Context, Message, Model, StopReason, StreamOptions, ThinkingLevel,
    ToolCall, ToolResultMessage, ToolSchema, Usage, UserMessage,
};
```

- [ ] **Step 3: Add faux unit tests**

Append to the bottom of `pirust/crates/pi-ai/src/faux.rs`:

```rust
#[cfg(test)]
mod tests {
    use super::*;
    use crate::provider::{collect_result, StreamRequest};
    use crate::types::{Context, Model, StreamOptions};
    use futures::StreamExt;
    use serde_json::json;

    fn test_model() -> Model {
        Model {
            id: "faux-1".into(),
            provider: "faux".into(),
            context_window: 8192,
            max_tokens: 4096,
            supports_thinking: false,
            supports_images: false,
        }
    }

    fn test_request() -> StreamRequest {
        StreamRequest {
            model: test_model(),
            context: Context::default(),
            options: StreamOptions::default(),
        }
    }

    #[tokio::test]
    async fn streams_scripted_text_turn_in_order() {
        let faux = FauxProvider::new();
        faux.push_text("hello");

        let stream = faux.stream(test_request()).await;
        let events: Vec<_> = stream.collect().await;

        assert_eq!(events.first(), Some(&AssistantMessageEvent::Start));
        assert!(matches!(
            events.last(),
            Some(AssistantMessageEvent::Done { .. })
        ));
        assert!(events
            .iter()
            .any(|e| matches!(e, AssistantMessageEvent::TextDelta { delta, .. } if delta == "hello")));
    }

    #[tokio::test]
    async fn done_event_carries_final_message() {
        let faux = FauxProvider::new();
        faux.push_text("final answer");

        let stream = faux.stream(test_request()).await;
        let message = collect_result(stream).await.unwrap();

        assert_eq!(message.content, vec![Content::text("final answer")]);
        assert_eq!(message.stop_reason, Some(StopReason::EndTurn));
    }

    #[tokio::test]
    async fn replays_turns_in_fifo_order() {
        let faux = FauxProvider::new();
        faux.push_text("first");
        faux.push_text("second");

        let m1 = collect_result(faux.stream(test_request()).await).await.unwrap();
        let m2 = collect_result(faux.stream(test_request()).await).await.unwrap();

        assert_eq!(m1.content, vec![Content::text("first")]);
        assert_eq!(m2.content, vec![Content::text("second")]);
    }

    #[tokio::test]
    async fn tool_call_turn_yields_tool_call_content() {
        let faux = FauxProvider::new();
        faux.push_tool_call("call_1", "read", json!({ "path": "a.txt" }));

        let message = collect_result(faux.stream(test_request()).await).await.unwrap();

        match &message.content[0] {
            Content::ToolCall(tc) => {
                assert_eq!(tc.name, "read");
                assert_eq!(tc.arguments["path"], "a.txt");
            }
            other => panic!("expected tool call, got {other:?}"),
        }
        assert_eq!(message.stop_reason, Some(StopReason::ToolUse));
    }

    #[tokio::test]
    async fn empty_queue_emits_error_event() {
        let faux = FauxProvider::new();
        let err = collect_result(faux.stream(test_request()).await)
            .await
            .unwrap_err();
        assert!(matches!(err, crate::provider::ProviderError::Request(_)));
    }
}
```

- [ ] **Step 4: Run the tests to verify they pass**

Run (from `pirust/`):
```bash
cargo test -p pi-ai
```
Expected: the five new `faux::tests::*` tests pass alongside all earlier tests.

- [ ] **Step 5: Verify format + lint**

Run (from `pirust/`):
```bash
cargo fmt --check && cargo clippy -- -D warnings
```
Expected: clean.

- [ ] **Step 6: Commit**

```bash
git add crates/pi-ai/src/faux.rs crates/pi-ai/src/lib.rs Cargo.lock
git commit -m "feat(pi-ai): add faux provider with scripted text and tool-call turns"
```

---

## Task 1.4: Integration test — consume faux through the public API

This proves the crate's public surface (`pi_ai::FauxProvider`, `LlmProvider`, `collect_result`) composes from *outside* the crate, the way `pi-agent` will use it in Phase 2.

**Files:**
- Create: `pirust/crates/pi-ai/tests/faux_contract.rs`

- [ ] **Step 1: Create the integration test**

```rust
//! Integration test: exercise pi-ai's public API as an external consumer.

use pi_ai::{
    collect_result, Content, Context, FauxProvider, LlmProvider, Model, StopReason, StreamOptions,
    StreamRequest,
};

fn request() -> StreamRequest {
    StreamRequest {
        model: Model {
            id: "faux-1".into(),
            provider: "faux".into(),
            context_window: 8192,
            max_tokens: 4096,
            supports_thinking: false,
            supports_images: false,
        },
        context: Context::default(),
        options: StreamOptions::default(),
    }
}

#[tokio::test]
async fn external_consumer_can_drive_faux_to_a_final_message() {
    let provider = FauxProvider::new();
    provider.push_text("integration ok");

    let stream = provider.stream(request()).await;
    let message = collect_result(stream).await.unwrap();

    assert_eq!(message.content, vec![Content::text("integration ok")]);
    assert_eq!(message.stop_reason, Some(StopReason::EndTurn));
}
```

- [ ] **Step 2: Run the integration test**

Run (from `pirust/`):
```bash
cargo test -p pi-ai --test faux_contract
```
Expected: `external_consumer_can_drive_faux_to_a_final_message ... ok`.

- [ ] **Step 3: Run the full workspace test + lint as a final gate**

Run (from `pirust/`):
```bash
cargo test && cargo fmt --check && cargo clippy -- -D warnings
```
Expected: every test passes; format and clippy clean.

- [ ] **Step 4: Commit**

```bash
git add crates/pi-ai/tests/faux_contract.rs Cargo.lock
git commit -m "test(pi-ai): add public-API integration test for the faux provider"
```

---

## Self-review (author checklist — already applied)

- **Spec coverage (Phases 0–1 only):** §4.1 workspace → Task 0.1. §4.2 stack choices → crate deps in Task 0.1 Step 4. §4.3 streaming model (`Done` carries final message, `Stream` over `mpsc`) → Tasks 1.2/1.3. §5 module mapping for `pi-ai` (types/events/provider/faux) → Tasks 1.1–1.3. §6 faux-driven, TDD, fmt+clippy gates → every task. Phases 2–10 are explicitly out of scope for this plan.
- **Placeholder scan:** No TBD/TODO; every code step contains complete code; every command states expected output.
- **Type consistency:** `Content::Text` field `text_signature`, `Content::ToolCall(ToolCall)`, `AssistantMessage::text`, `Message::user_text`, `StreamRequest { model, context, options }`, `collect_result(EventStream) -> Result<AssistantMessage, ProviderError>`, `ProviderError::{Request, NoTerminalEvent}` are used identically across Tasks 1.1–1.4. `FauxProvider::{new, push_turn, push_text, push_tool_call}` match their call sites in the tests.
```
