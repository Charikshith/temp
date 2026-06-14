# pi-agent Rust Port — Phase 2 (Core Agent Loop, Sequential) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the core sequential agent loop in the `pi-agent` crate: stream one assistant turn from a provider, reconstruct the message from delta events, execute its tool calls one-by-one, feed results back, loop until no tool calls remain, emitting `AgentEvent`s throughout — all driven by the Phase-1 faux provider with no network.

**Architecture:** The loop is built on the Phase-1 `pi-ai` contract (`LlmProvider`, `AssistantMessageEvent`, `Message`). The provider is injected (no global registry). Events are emitted through a `tokio::sync::mpsc::UnboundedSender<AgentEvent>` sink (fire-and-forget, order-preserving); a thin `agent_loop()` wrapper turns the receiver into a `Stream` plus a final `Vec<AgentMessage>`. Cancellation uses `tokio_util::sync::CancellationToken`.

**Tech Stack:** Rust 2021, tokio, tokio-util (CancellationToken), tokio-stream, futures, serde/serde_json, async-trait, thiserror, and the local `pi-ai` crate.

---

## Notes for the executor

- **Run all commands from `pirust/`.** Commit into the existing nested git repo there (created in the Phase 0/1 plan). Stage only the explicit paths listed; never `git add .` at the pi repo root.
- **Prerequisite:** the Phase 0/1 plan is complete — `pi-ai` exists with `FauxProvider`, `LlmProvider`, `Content`, `Message`, `AssistantMessage`, `AssistantMessageEvent`, `ToolCall`, `ToolSchema`, `StopReason`, `Model`, `Context`, `StreamRequest`, `StreamOptions`, `Usage`. Confirm with `cargo test` (15 passing) before starting.
- **Toolchain:** cargo 1.95. On Windows; Bash tool is Git Bash (POSIX sh).
- **Deliberate Phase-2 simplifications (record, don't fix here):**
  - `AgentMessage` is a type alias for `pi_ai::Message`. Custom message variants arrive with the harness phases; `convert_to_llm` is kept as a seam but defaults to identity.
  - The provider is injected as `Arc<dyn LlmProvider>` (pi uses a global registry + `streamFn`).
  - No JSON-schema validation of tool arguments yet (pi's `validateToolArguments`/`prepareArguments`) — raw args are passed to the tool. Add when a schema validator is introduced.
  - Tool `onUpdate` streaming (`tool_execution_update`) is deferred to Phase 3.
  - On a provider `Error` event we synthesize an `AssistantMessage` with `stop_reason = Error` and the error text as a single text block (pi carries a dedicated `errorMessage` field; that lands when `pi-ai` types are reconciled).
- **If the plan's code doesn't compile:** fix minimally, preserve the public API/type names and test assertions, and record the deviation. Likely friction: `&mut`→`&` coercions at call sites (use `&*context` if needed), `async_trait` on `dyn` traits, and the `tokio-util` feature gating `CancellationToken` (if `rt` is wrong, try the feature that exposes `tokio_util::sync`).

## File structure produced by this plan

```
pirust/crates/pi-agent/
├── Cargo.toml                  # add deps (was empty)
└── src/
    ├── lib.rs                  # module wiring + re-exports (replace placeholder)
    ├── types.rs                # AgentMessage, AgentContext, AgentEvent, AgentLoopConfig, AgentToolResult, ToolError, helpers
    ├── tool.rs                 # AgentTool trait
    ├── accumulator.rs          # MessageAccumulator (delta → partial AssistantMessage)
    └── agent_loop.rs           # stream_assistant_response, sequential tool exec, run_agent_loop, agent_loop wrapper
```

---

## Task 2.1: Crate deps + core types

**Files:**
- Modify: `pirust/crates/pi-agent/Cargo.toml`
- Create: `pirust/crates/pi-agent/src/types.rs`
- Modify: `pirust/crates/pi-agent/src/lib.rs`

- [ ] **Step 1: Replace `pirust/crates/pi-agent/Cargo.toml` with**

```toml
[package]
name = "pi-agent"
version = "0.1.0"
edition = "2021"

[dependencies]
pi-ai = { path = "../pi-ai" }
serde = { version = "1", features = ["derive"] }
serde_json = "1"
async-trait = "0.1"
futures = "0.3"
tokio = { version = "1", features = ["rt", "rt-multi-thread", "sync", "macros", "time"] }
tokio-stream = "0.1"
tokio-util = { version = "0.7", features = ["rt"] }
thiserror = "2"
```

- [ ] **Step 2: Create `pirust/crates/pi-agent/src/types.rs`**

```rust
//! Core agent-loop types, ported from pi-agent-core's `types.ts` (Phase-2 subset).

use pi_ai::{AssistantMessageEvent, Content, Message, Model, StreamOptions, ToolCall, ToolResultMessage};
use serde_json::Value;
use thiserror::Error;

/// A message in the agent transcript. Phase-2: an alias for an LLM message.
/// Custom (UI-only) message variants are added in the harness phases.
pub type AgentMessage = Message;

/// A tool-call content block requested by the model.
pub type AgentToolCall = ToolCall;

/// Final or partial result produced by a tool.
#[derive(Debug, Clone, PartialEq)]
pub struct AgentToolResult {
    /// Text/image content returned to the model.
    pub content: Vec<Content>,
    /// Arbitrary structured details for logs/UI.
    pub details: Value,
    /// Hint to stop after the current tool batch. The batch terminates only if
    /// EVERY finalized result in it sets this true.
    pub terminate: bool,
}

impl AgentToolResult {
    /// Build a plain error result whose content is the message text.
    pub fn error(message: impl Into<String>) -> Self {
        AgentToolResult {
            content: vec![Content::text(message)],
            details: Value::Null,
            terminate: false,
        }
    }
}

/// Errors a tool may raise. The loop converts these into error tool results.
#[derive(Debug, Error)]
pub enum ToolError {
    #[error("{0}")]
    Execution(String),
    #[error("operation aborted")]
    Aborted,
}

/// Snapshot of conversation state passed into the loop.
pub struct AgentContext {
    pub system_prompt: String,
    pub messages: Vec<AgentMessage>,
    pub tools: Vec<std::sync::Arc<dyn crate::tool::AgentTool>>,
}

impl AgentContext {
    pub fn new(system_prompt: impl Into<String>) -> Self {
        AgentContext {
            system_prompt: system_prompt.into(),
            messages: Vec::new(),
            tools: Vec::new(),
        }
    }
}

/// Converts agent messages into LLM-ready messages before each request.
/// Phase-2 default is identity (clone), since `AgentMessage` == `Message`.
pub type ConvertToLlm = Box<dyn Fn(&[AgentMessage]) -> Vec<Message> + Send + Sync>;

/// Per-run loop configuration (Phase-2 subset).
pub struct AgentLoopConfig {
    pub model: Model,
    pub options: StreamOptions,
    pub convert_to_llm: ConvertToLlm,
}

impl AgentLoopConfig {
    pub fn new(model: Model) -> Self {
        AgentLoopConfig {
            model,
            options: StreamOptions::default(),
            convert_to_llm: Box::new(|messages: &[AgentMessage]| messages.to_vec()),
        }
    }
}

/// Events emitted by the loop for UI/observers.
#[derive(Debug, Clone, PartialEq)]
pub enum AgentEvent {
    AgentStart,
    AgentEnd {
        messages: Vec<AgentMessage>,
    },
    TurnStart,
    TurnEnd {
        message: AgentMessage,
        tool_results: Vec<ToolResultMessage>,
    },
    MessageStart {
        message: AgentMessage,
    },
    MessageUpdate {
        message: AgentMessage,
        event: AssistantMessageEvent,
    },
    MessageEnd {
        message: AgentMessage,
    },
    ToolExecutionStart {
        tool_call_id: String,
        tool_name: String,
        args: Value,
    },
    ToolExecutionEnd {
        tool_call_id: String,
        tool_name: String,
        result: AgentToolResult,
        is_error: bool,
    },
}
```

- [ ] **Step 3: Replace `pirust/crates/pi-agent/src/lib.rs` with**

```rust
//! pi-agent: faithful Rust port of pi-agent-core (loop + durable harness).
//! Phase 2: the core sequential agent loop.

pub mod accumulator;
pub mod agent_loop;
pub mod tool;
pub mod types;

pub use agent_loop::{agent_loop, run_agent_loop, AgentRun};
pub use tool::AgentTool;
pub use types::{
    AgentContext, AgentEvent, AgentLoopConfig, AgentMessage, AgentToolCall, AgentToolResult,
    ConvertToLlm, ToolError,
};
```

> Note: `lib.rs` references `accumulator`, `agent_loop`, and `tool` modules created in later tasks. It will not compile until Task 2.4. That is expected in TDD; the first compiling checkpoint is Task 2.4 Step. To keep each task green, temporarily comment out the not-yet-created module lines and re-enable them as you create each file. Alternatively create empty stub files now:

- [ ] **Step 4: Create stub files so the crate compiles after this task**

Create `pirust/crates/pi-agent/src/tool.rs`:
```rust
//! Tool trait (filled in Task 2.2).
```
Create `pirust/crates/pi-agent/src/accumulator.rs`:
```rust
//! Message accumulator (filled in Task 2.3).
```
Create `pirust/crates/pi-agent/src/agent_loop.rs`:
```rust
//! Agent loop (filled in Tasks 2.4–2.7).
```
And temporarily trim `lib.rs` re-exports to only what exists. Replace the `pub use` block in `lib.rs` with:
```rust
pub mod accumulator;
pub mod agent_loop;
pub mod tool;
pub mod types;

pub use types::{
    AgentContext, AgentEvent, AgentLoopConfig, AgentMessage, AgentToolCall, AgentToolResult,
    ConvertToLlm, ToolError,
};
```
(Re-add `agent_loop`/`tool` re-exports in Task 2.4 and 2.2 respectively.)

- [ ] **Step 5: Add tests at the bottom of `types.rs`**

```rust
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn error_result_carries_message_text() {
        let r = AgentToolResult::error("nope");
        assert_eq!(r.content, vec![Content::text("nope")]);
        assert!(!r.terminate);
    }

    #[test]
    fn default_convert_to_llm_is_identity() {
        let model = Model {
            id: "faux-1".into(),
            provider: "faux".into(),
            context_window: 8192,
            max_tokens: 4096,
            supports_thinking: false,
            supports_images: false,
        };
        let config = AgentLoopConfig::new(model);
        let input = vec![Message::user_text("hi")];
        let out = (config.convert_to_llm)(&input);
        assert_eq!(out, input);
    }
}
```

- [ ] **Step 6: Build + test + lint**

Run (from `pirust/`):
```bash
cargo test -p pi-agent && cargo fmt --check && cargo clippy -- -D warnings
```
Expected: compiles; both `types::tests` pass; fmt + clippy clean.

- [ ] **Step 7: Commit**

```bash
git add crates/pi-agent/Cargo.toml crates/pi-agent/src/lib.rs crates/pi-agent/src/types.rs crates/pi-agent/src/tool.rs crates/pi-agent/src/accumulator.rs crates/pi-agent/src/agent_loop.rs Cargo.lock
git commit -m "feat(pi-agent): add core loop types (AgentEvent, AgentLoopConfig, AgentToolResult)"
```

---

## Task 2.2: AgentTool trait

**Files:**
- Modify: `pirust/crates/pi-agent/src/tool.rs`
- Modify: `pirust/crates/pi-agent/src/lib.rs`

- [ ] **Step 1: Replace `pirust/crates/pi-agent/src/tool.rs` with**

```rust
//! The tool trait the agent loop executes.

use async_trait::async_trait;
use pi_ai::ToolSchema;
use serde_json::Value;
use tokio_util::sync::CancellationToken;

use crate::types::{AgentToolResult, ToolError};

/// A tool the agent can call. Implementors deserialize their own `args`
/// (no schema validation in Phase 2) and return a result or error.
#[async_trait]
pub trait AgentTool: Send + Sync {
    /// Unique name matched against the model's tool calls.
    fn name(&self) -> &str;

    /// JSON-schema description sent to the model.
    fn schema(&self) -> ToolSchema;

    /// Execute the call. Throw (Err) on failure; the loop converts it to an error result.
    async fn execute(
        &self,
        tool_call_id: &str,
        args: Value,
        cancel: CancellationToken,
    ) -> Result<AgentToolResult, ToolError>;
}
```

- [ ] **Step 2: Re-enable the tool re-export in `lib.rs`**

In `pirust/crates/pi-agent/src/lib.rs`, add this line after the `pub mod` block:
```rust
pub use tool::AgentTool;
```

- [ ] **Step 3: Add a test (with an inline tool) at the bottom of `tool.rs`**

```rust
#[cfg(test)]
mod tests {
    use super::*;
    use pi_ai::Content;
    use serde_json::json;

    struct EchoTool;

    #[async_trait]
    impl AgentTool for EchoTool {
        fn name(&self) -> &str {
            "echo"
        }
        fn schema(&self) -> ToolSchema {
            ToolSchema {
                name: "echo".into(),
                description: "echoes its text argument".into(),
                parameters: json!({
                    "type": "object",
                    "properties": { "text": { "type": "string" } },
                    "required": ["text"]
                }),
            }
        }
        async fn execute(
            &self,
            _tool_call_id: &str,
            args: Value,
            _cancel: CancellationToken,
        ) -> Result<AgentToolResult, ToolError> {
            let text = args.get("text").and_then(|v| v.as_str()).unwrap_or("");
            Ok(AgentToolResult {
                content: vec![Content::text(format!("echo: {text}"))],
                details: Value::Null,
                terminate: false,
            })
        }
    }

    #[tokio::test]
    async fn tool_executes_and_returns_content() {
        let tool = EchoTool;
        let result = tool
            .execute("call_1", json!({ "text": "hi" }), CancellationToken::new())
            .await
            .unwrap();
        assert_eq!(result.content, vec![Content::text("echo: hi")]);
        assert_eq!(tool.name(), "echo");
        assert_eq!(tool.schema().name, "echo");
    }
}
```

- [ ] **Step 4: Build + test + lint**

Run (from `pirust/`):
```bash
cargo test -p pi-agent && cargo fmt --check && cargo clippy -- -D warnings
```
Expected: `tool::tests::tool_executes_and_returns_content` passes; lint clean.

- [ ] **Step 5: Commit**

```bash
git add crates/pi-agent/src/tool.rs crates/pi-agent/src/lib.rs
git commit -m "feat(pi-agent): add AgentTool trait"
```

---

## Task 2.3: Message accumulator (delta → partial message)

Reconstructs a partial `AssistantMessage` from streaming delta events. Needed because `pi-ai` events are pure deltas (no server-side `partial`).

**Files:**
- Modify: `pirust/crates/pi-agent/src/accumulator.rs`

- [ ] **Step 1: Replace `pirust/crates/pi-agent/src/accumulator.rs` with**

```rust
//! Reconstructs a partial `AssistantMessage` from `AssistantMessageEvent` deltas.

use pi_ai::{AssistantMessage, AssistantMessageEvent, Content, StopReason, ToolCall};

enum Block {
    Text(String),
    Thinking(String),
    ToolCall {
        id: String,
        name: String,
        args_raw: String,
    },
}

/// Accumulates streamed deltas into content blocks, in index order.
#[derive(Default)]
pub struct MessageAccumulator {
    blocks: Vec<Block>,
}

impl MessageAccumulator {
    pub fn new() -> Self {
        MessageAccumulator { blocks: Vec::new() }
    }

    fn set_block(&mut self, index: usize, block: Block) {
        if index == self.blocks.len() {
            self.blocks.push(block);
        } else if index < self.blocks.len() {
            self.blocks[index] = block;
        }
        // Gaps (index > len) cannot occur with well-formed event streams; ignored.
    }

    /// Apply one delta event. `Start`, `Done`, `Error`, and `*End` are no-ops here.
    pub fn apply(&mut self, event: &AssistantMessageEvent) {
        match event {
            AssistantMessageEvent::TextStart { index } => {
                self.set_block(*index, Block::Text(String::new()))
            }
            AssistantMessageEvent::TextDelta { index, delta } => {
                if let Some(Block::Text(s)) = self.blocks.get_mut(*index) {
                    s.push_str(delta);
                }
            }
            AssistantMessageEvent::ThinkingStart { index } => {
                self.set_block(*index, Block::Thinking(String::new()))
            }
            AssistantMessageEvent::ThinkingDelta { index, delta } => {
                if let Some(Block::Thinking(s)) = self.blocks.get_mut(*index) {
                    s.push_str(delta);
                }
            }
            AssistantMessageEvent::ToolCallStart { index, id, name } => self.set_block(
                *index,
                Block::ToolCall {
                    id: id.clone(),
                    name: name.clone(),
                    args_raw: String::new(),
                },
            ),
            AssistantMessageEvent::ToolCallDelta { index, args_delta } => {
                if let Some(Block::ToolCall { args_raw, .. }) = self.blocks.get_mut(*index) {
                    args_raw.push_str(args_delta);
                }
            }
            _ => {}
        }
    }

    /// Build an `AssistantMessage` from the accumulated blocks so far.
    /// `stop_reason` is left `None` for partials; the final message comes from the `Done` event.
    pub fn snapshot(&self) -> AssistantMessage {
        let content = self
            .blocks
            .iter()
            .map(|b| match b {
                Block::Text(text) => Content::Text {
                    text: text.clone(),
                    text_signature: None,
                },
                Block::Thinking(thinking) => Content::Thinking {
                    thinking: thinking.clone(),
                    thinking_signature: None,
                    redacted: false,
                },
                Block::ToolCall { id, name, args_raw } => Content::ToolCall(ToolCall {
                    id: id.clone(),
                    name: name.clone(),
                    arguments: serde_json::from_str(args_raw).unwrap_or(serde_json::Value::Null),
                    thought_signature: None,
                }),
            })
            .collect();
        AssistantMessage {
            content,
            model: None,
            provider: None,
            usage: Default::default(),
            stop_reason: None,
            timestamp: None,
        }
    }

    /// Convenience for synthesizing an error message from accumulated content.
    pub fn into_error_message(self, text: &str) -> AssistantMessage {
        let mut msg = self.snapshot();
        msg.content.push(Content::text(text));
        msg.stop_reason = Some(StopReason::Error);
        msg
    }
}
```

- [ ] **Step 2: Add tests at the bottom of `accumulator.rs`**

```rust
#[cfg(test)]
mod tests {
    use super::*;
    use pi_ai::Content;

    #[test]
    fn accumulates_text_deltas() {
        let mut acc = MessageAccumulator::new();
        acc.apply(&AssistantMessageEvent::TextStart { index: 0 });
        acc.apply(&AssistantMessageEvent::TextDelta {
            index: 0,
            delta: "hel".into(),
        });
        acc.apply(&AssistantMessageEvent::TextDelta {
            index: 0,
            delta: "lo".into(),
        });
        acc.apply(&AssistantMessageEvent::TextEnd { index: 0 });
        assert_eq!(acc.snapshot().content, vec![Content::text("hello")]);
    }

    #[test]
    fn assembles_tool_call_arguments_from_deltas() {
        let mut acc = MessageAccumulator::new();
        acc.apply(&AssistantMessageEvent::ToolCallStart {
            index: 0,
            id: "c1".into(),
            name: "read".into(),
        });
        acc.apply(&AssistantMessageEvent::ToolCallDelta {
            index: 0,
            args_delta: "{\"path\":".into(),
        });
        acc.apply(&AssistantMessageEvent::ToolCallDelta {
            index: 0,
            args_delta: "\"a.txt\"}".into(),
        });
        acc.apply(&AssistantMessageEvent::ToolCallEnd { index: 0 });
        let snap = acc.snapshot();
        match &snap.content[0] {
            Content::ToolCall(tc) => {
                assert_eq!(tc.name, "read");
                assert_eq!(tc.arguments["path"], "a.txt");
            }
            other => panic!("expected tool call, got {other:?}"),
        }
    }

    #[test]
    fn snapshot_partial_has_no_stop_reason() {
        let mut acc = MessageAccumulator::new();
        acc.apply(&AssistantMessageEvent::TextStart { index: 0 });
        assert_eq!(acc.snapshot().stop_reason, None);
    }
}
```

- [ ] **Step 3: Build + test + lint**

Run (from `pirust/`):
```bash
cargo test -p pi-agent && cargo fmt --check && cargo clippy -- -D warnings
```
Expected: three `accumulator::tests` pass; lint clean.

- [ ] **Step 4: Commit**

```bash
git add crates/pi-agent/src/accumulator.rs
git commit -m "feat(pi-agent): add MessageAccumulator to rebuild partials from deltas"
```

---

## Task 2.4: Stream one assistant response

**Files:**
- Modify: `pirust/crates/pi-agent/src/agent_loop.rs`
- Modify: `pirust/crates/pi-agent/src/lib.rs`

- [ ] **Step 1: Replace `pirust/crates/pi-agent/src/agent_loop.rs` with**

```rust
//! The core agent loop (sequential tool execution).

use std::sync::Arc;

use futures::StreamExt;
use pi_ai::{
    AssistantMessage, AssistantMessageEvent, Context, LlmProvider, StopReason, StreamRequest,
};
use tokio::sync::mpsc::UnboundedSender;

use crate::accumulator::MessageAccumulator;
use crate::types::{AgentContext, AgentEvent, AgentLoopConfig};

/// Stream a single assistant turn: build the request, consume delta events,
/// reconstruct the partial for `message_update`, and return the final message
/// (authoritatively from the `Done` event).
async fn stream_assistant_response(
    context: &AgentContext,
    config: &AgentLoopConfig,
    provider: &Arc<dyn LlmProvider>,
    emit: &UnboundedSender<AgentEvent>,
) -> AssistantMessage {
    let llm_messages = (config.convert_to_llm)(&context.messages);
    let tools = context.tools.iter().map(|t| t.schema()).collect();
    let llm_context = Context {
        system: Some(context.system_prompt.clone()),
        messages: llm_messages,
        tools,
    };
    let request = StreamRequest {
        model: config.model.clone(),
        context: llm_context,
        options: config.options.clone(),
    };

    let mut stream = provider.stream(request).await;
    let mut acc = MessageAccumulator::new();
    let mut started = false;
    let mut final_message: Option<AssistantMessage> = None;

    while let Some(event) = stream.next().await {
        match &event {
            AssistantMessageEvent::Start => {
                started = true;
                let _ = emit.send(AgentEvent::MessageStart {
                    message: pi_ai::Message::Assistant(acc.snapshot()),
                });
            }
            AssistantMessageEvent::Done { message } => {
                final_message = Some(message.clone());
                break;
            }
            AssistantMessageEvent::Error { message } => {
                final_message = Some(MessageAccumulator::new().into_error_message(message));
                break;
            }
            other => {
                acc.apply(other);
                if started {
                    let _ = emit.send(AgentEvent::MessageUpdate {
                        message: pi_ai::Message::Assistant(acc.snapshot()),
                        event: event.clone(),
                    });
                }
            }
        }
    }

    let message = final_message.unwrap_or_else(|| {
        let mut m = acc.snapshot();
        m.stop_reason = Some(StopReason::Error);
        m
    });

    if !started {
        let _ = emit.send(AgentEvent::MessageStart {
            message: pi_ai::Message::Assistant(message.clone()),
        });
    }
    let _ = emit.send(AgentEvent::MessageEnd {
        message: pi_ai::Message::Assistant(message.clone()),
    });
    message
}

#[cfg(test)]
mod tests {
    use super::*;
    use pi_ai::{Content, FauxProvider, Model};
    use serde_json::json;
    use tokio::sync::mpsc;

    fn model() -> Model {
        Model {
            id: "faux-1".into(),
            provider: "faux".into(),
            context_window: 8192,
            max_tokens: 4096,
            supports_thinking: false,
            supports_images: false,
        }
    }

    #[tokio::test]
    async fn streams_text_turn_and_returns_final_message() {
        let faux = FauxProvider::new();
        faux.push_text("hello world");
        let provider: Arc<dyn LlmProvider> = Arc::new(faux);

        let context = AgentContext::new("sys");
        let config = AgentLoopConfig::new(model());
        let (tx, mut rx) = mpsc::unbounded_channel();

        let message = stream_assistant_response(&context, &config, &provider, &tx).await;
        assert_eq!(message.content, vec![Content::text("hello world")]);
        assert_eq!(message.stop_reason, Some(StopReason::EndTurn));

        let mut events = vec![];
        while let Ok(e) = rx.try_recv() {
            events.push(e);
        }
        assert!(matches!(events.first(), Some(AgentEvent::MessageStart { .. })));
        assert!(matches!(events.last(), Some(AgentEvent::MessageEnd { .. })));
        assert!(events
            .iter()
            .any(|e| matches!(e, AgentEvent::MessageUpdate { .. })));
    }

    #[tokio::test]
    async fn streams_tool_call_turn() {
        let faux = FauxProvider::new();
        faux.push_tool_call("c1", "echo", json!({ "text": "hi" }));
        let provider: Arc<dyn LlmProvider> = Arc::new(faux);

        let context = AgentContext::new("sys");
        let config = AgentLoopConfig::new(model());
        let (tx, _rx) = mpsc::unbounded_channel();

        let message = stream_assistant_response(&context, &config, &provider, &tx).await;
        assert_eq!(message.stop_reason, Some(StopReason::ToolUse));
        match &message.content[0] {
            Content::ToolCall(tc) => assert_eq!(tc.name, "echo"),
            other => panic!("expected tool call, got {other:?}"),
        }
    }
}
```

- [ ] **Step 2: Re-enable the agent_loop re-export in `lib.rs`**

Replace the `pub use` lines in `pirust/crates/pi-agent/src/lib.rs` so the file reads:
```rust
//! pi-agent: faithful Rust port of pi-agent-core (loop + durable harness).
//! Phase 2: the core sequential agent loop.

pub mod accumulator;
pub mod agent_loop;
pub mod tool;
pub mod types;

pub use tool::AgentTool;
pub use types::{
    AgentContext, AgentEvent, AgentLoopConfig, AgentMessage, AgentToolCall, AgentToolResult,
    ConvertToLlm, ToolError,
};
```
(The `agent_loop::{...}` re-export is added in Task 2.7 once those items exist.)

- [ ] **Step 3: Build + test + lint**

Run (from `pirust/`):
```bash
cargo test -p pi-agent && cargo fmt --check && cargo clippy -- -D warnings
```
Expected: `agent_loop::tests::streams_text_turn_and_returns_final_message` and `streams_tool_call_turn` pass; lint clean.

- [ ] **Step 4: Commit**

```bash
git add crates/pi-agent/src/agent_loop.rs crates/pi-agent/src/lib.rs
git commit -m "feat(pi-agent): stream one assistant turn with delta reconstruction"
```

---

## Task 2.5: Sequential tool execution

**Files:**
- Modify: `pirust/crates/pi-agent/src/agent_loop.rs`

- [ ] **Step 1: Add the tool-execution code above the `#[cfg(test)]` module in `agent_loop.rs`**

Insert after `stream_assistant_response` (and before the existing `#[cfg(test)] mod tests`):

```rust
use pi_ai::{Content, Message, ToolCall, ToolResultMessage};
use tokio_util::sync::CancellationToken;

use crate::types::AgentToolResult;

/// Outcome of executing the tool calls from one assistant message.
struct ExecutedBatch {
    messages: Vec<ToolResultMessage>,
    terminate: bool,
}

/// Extract tool-call blocks from an assistant message, in source order.
fn extract_tool_calls(message: &AssistantMessage) -> Vec<ToolCall> {
    message
        .content
        .iter()
        .filter_map(|c| match c {
            Content::ToolCall(tc) => Some(tc.clone()),
            _ => None,
        })
        .collect()
}

fn tool_result_message(tc: &ToolCall, result: &AgentToolResult, is_error: bool) -> ToolResultMessage {
    ToolResultMessage {
        tool_call_id: tc.id.clone(),
        tool_name: tc.name.clone(),
        content: result.content.clone(),
        is_error,
        timestamp: None,
    }
}

/// Execute tool calls one at a time. A tool that is missing, aborted, or errors
/// yields an error result. The batch `terminate`s only if every result sets it.
async fn execute_tool_calls_sequential(
    context: &AgentContext,
    tool_calls: &[ToolCall],
    cancel: &CancellationToken,
    emit: &UnboundedSender<AgentEvent>,
) -> ExecutedBatch {
    let mut messages = Vec::new();
    let mut results = Vec::new();

    for tc in tool_calls {
        let _ = emit.send(AgentEvent::ToolExecutionStart {
            tool_call_id: tc.id.clone(),
            tool_name: tc.name.clone(),
            args: tc.arguments.clone(),
        });

        let (result, is_error) = match context.tools.iter().find(|t| t.name() == tc.name) {
            None => (
                AgentToolResult::error(format!("Tool {} not found", tc.name)),
                true,
            ),
            Some(tool) if cancel.is_cancelled() => {
                (AgentToolResult::error("Operation aborted"), true)
            }
            Some(tool) => match tool
                .execute(&tc.id, tc.arguments.clone(), cancel.clone())
                .await
            {
                Ok(r) => (r, false),
                Err(e) => (AgentToolResult::error(e.to_string()), true),
            },
        };

        let _ = emit.send(AgentEvent::ToolExecutionEnd {
            tool_call_id: tc.id.clone(),
            tool_name: tc.name.clone(),
            result: result.clone(),
            is_error,
        });

        let trm = tool_result_message(tc, &result, is_error);
        let _ = emit.send(AgentEvent::MessageStart {
            message: Message::ToolResult(trm.clone()),
        });
        let _ = emit.send(AgentEvent::MessageEnd {
            message: Message::ToolResult(trm.clone()),
        });

        results.push(result);
        messages.push(trm);

        if cancel.is_cancelled() {
            break;
        }
    }

    let terminate = !results.is_empty() && results.iter().all(|r| r.terminate);
    ExecutedBatch { messages, terminate }
}
```

- [ ] **Step 2: Add tests inside the existing `#[cfg(test)] mod tests` (append after the last test, before the closing brace)**

```rust
    use crate::tool::AgentTool;
    use crate::types::ToolError;
    use async_trait::async_trait;
    use pi_ai::ToolSchema;

    struct EchoTool;
    #[async_trait]
    impl AgentTool for EchoTool {
        fn name(&self) -> &str {
            "echo"
        }
        fn schema(&self) -> ToolSchema {
            ToolSchema {
                name: "echo".into(),
                description: "echo".into(),
                parameters: json!({ "type": "object" }),
            }
        }
        async fn execute(
            &self,
            _id: &str,
            args: serde_json::Value,
            _cancel: CancellationToken,
        ) -> Result<AgentToolResult, ToolError> {
            let text = args.get("text").and_then(|v| v.as_str()).unwrap_or("");
            Ok(AgentToolResult {
                content: vec![Content::text(format!("echo: {text}"))],
                details: serde_json::Value::Null,
                terminate: false,
            })
        }
    }

    fn ctx_with_echo() -> AgentContext {
        let mut ctx = AgentContext::new("sys");
        ctx.tools.push(Arc::new(EchoTool));
        ctx
    }

    fn tool_call(id: &str, name: &str, args: serde_json::Value) -> ToolCall {
        ToolCall {
            id: id.into(),
            name: name.into(),
            arguments: args,
            thought_signature: None,
        }
    }

    #[tokio::test]
    async fn executes_known_tool() {
        let ctx = ctx_with_echo();
        let calls = vec![tool_call("c1", "echo", json!({ "text": "hi" }))];
        let (tx, _rx) = mpsc::unbounded_channel();
        let batch = execute_tool_calls_sequential(&ctx, &calls, &CancellationToken::new(), &tx).await;
        assert_eq!(batch.messages.len(), 1);
        assert!(!batch.messages[0].is_error);
        assert_eq!(batch.messages[0].content, vec![Content::text("echo: hi")]);
        assert!(!batch.terminate);
    }

    #[tokio::test]
    async fn missing_tool_yields_error_result() {
        let ctx = AgentContext::new("sys");
        let calls = vec![tool_call("c1", "ghost", json!({}))];
        let (tx, _rx) = mpsc::unbounded_channel();
        let batch = execute_tool_calls_sequential(&ctx, &calls, &CancellationToken::new(), &tx).await;
        assert_eq!(batch.messages.len(), 1);
        assert!(batch.messages[0].is_error);
    }

    #[tokio::test]
    async fn cancelled_token_aborts_after_first_call() {
        let ctx = ctx_with_echo();
        let calls = vec![
            tool_call("c1", "echo", json!({ "text": "a" })),
            tool_call("c2", "echo", json!({ "text": "b" })),
        ];
        let cancel = CancellationToken::new();
        cancel.cancel();
        let (tx, _rx) = mpsc::unbounded_channel();
        let batch = execute_tool_calls_sequential(&ctx, &calls, &cancel, &tx).await;
        assert_eq!(batch.messages.len(), 1, "should break after first call when cancelled");
        assert!(batch.messages[0].is_error);
    }
```

- [ ] **Step 3: Build + test + lint**

Run (from `pirust/`):
```bash
cargo test -p pi-agent && cargo fmt --check && cargo clippy -- -D warnings
```
Expected: the three new tool-execution tests pass. Note: clippy may flag the `Some(tool) if cancel.is_cancelled()` arm binding `tool` as unused — if so, rename that binding to `_tool` and re-run.

- [ ] **Step 4: Commit**

```bash
git add crates/pi-agent/src/agent_loop.rs
git commit -m "feat(pi-agent): add sequential tool execution"
```

---

## Task 2.6: The loop (run_agent_loop)

**Files:**
- Modify: `pirust/crates/pi-agent/src/agent_loop.rs`

- [ ] **Step 1: Add the loop functions above the `#[cfg(test)]` module in `agent_loop.rs`**

```rust
use crate::types::AgentMessage;

/// Inner loop: stream turns and execute tool calls until none remain.
/// Steering/follow-up queues are added in Phase 4.
async fn run_loop(
    context: &mut AgentContext,
    new_messages: &mut Vec<AgentMessage>,
    config: &AgentLoopConfig,
    provider: &Arc<dyn LlmProvider>,
    cancel: &CancellationToken,
    emit: &UnboundedSender<AgentEvent>,
) {
    let mut has_more = true;
    let mut first_turn = true;

    while has_more {
        if !first_turn {
            let _ = emit.send(AgentEvent::TurnStart);
        } else {
            first_turn = false;
        }

        let message = stream_assistant_response(&*context, config, provider, emit).await;
        new_messages.push(Message::Assistant(message.clone()));
        context.messages.push(Message::Assistant(message.clone()));

        if matches!(message.stop_reason, Some(StopReason::Error) | Some(StopReason::Aborted)) {
            let _ = emit.send(AgentEvent::TurnEnd {
                message: Message::Assistant(message),
                tool_results: Vec::new(),
            });
            let _ = emit.send(AgentEvent::AgentEnd {
                messages: new_messages.clone(),
            });
            return;
        }

        let tool_calls = extract_tool_calls(&message);
        let mut tool_results = Vec::new();
        has_more = false;

        if !tool_calls.is_empty() {
            let batch = execute_tool_calls_sequential(&*context, &tool_calls, cancel, emit).await;
            has_more = !batch.terminate;
            for trm in batch.messages {
                context.messages.push(Message::ToolResult(trm.clone()));
                new_messages.push(Message::ToolResult(trm.clone()));
                tool_results.push(trm);
            }
        }

        if cancel.is_cancelled() {
            has_more = false;
        }

        let _ = emit.send(AgentEvent::TurnEnd {
            message: Message::Assistant(message),
            tool_results,
        });
    }

    let _ = emit.send(AgentEvent::AgentEnd {
        messages: new_messages.clone(),
    });
}

/// Run the agent loop from a set of prompt messages. Emits events through `emit`
/// and returns the messages produced during this run (prompts + assistant/tool results).
pub async fn run_agent_loop(
    prompts: Vec<AgentMessage>,
    mut context: AgentContext,
    config: AgentLoopConfig,
    provider: Arc<dyn LlmProvider>,
    cancel: CancellationToken,
    emit: UnboundedSender<AgentEvent>,
) -> Vec<AgentMessage> {
    let mut new_messages: Vec<AgentMessage> = prompts.clone();
    context.messages.extend(prompts.iter().cloned());

    let _ = emit.send(AgentEvent::AgentStart);
    let _ = emit.send(AgentEvent::TurnStart);
    for prompt in &prompts {
        let _ = emit.send(AgentEvent::MessageStart {
            message: prompt.clone(),
        });
        let _ = emit.send(AgentEvent::MessageEnd {
            message: prompt.clone(),
        });
    }

    run_loop(
        &mut context,
        &mut new_messages,
        &config,
        &provider,
        &cancel,
        &emit,
    )
    .await;

    new_messages
}
```

- [ ] **Step 2: Add a test helper + loop tests inside `#[cfg(test)] mod tests`**

```rust
    use pi_ai::Message;

    fn drain(rx: &mut mpsc::UnboundedReceiver<AgentEvent>) -> Vec<AgentEvent> {
        let mut events = Vec::new();
        while let Ok(e) = rx.try_recv() {
            events.push(e);
        }
        events
    }

    #[tokio::test]
    async fn text_only_run_emits_lifecycle_and_stops() {
        let faux = FauxProvider::new();
        faux.push_text("done");
        let provider: Arc<dyn LlmProvider> = Arc::new(faux);

        let (tx, mut rx) = mpsc::unbounded_channel();
        let messages = run_agent_loop(
            vec![Message::user_text("hi")],
            AgentContext::new("sys"),
            AgentLoopConfig::new(model()),
            provider,
            CancellationToken::new(),
            tx,
        )
        .await;

        // user prompt + one assistant message
        assert_eq!(messages.len(), 2);
        let events = drain(&mut rx);
        assert_eq!(events.first(), Some(&AgentEvent::AgentStart));
        assert!(matches!(events.last(), Some(AgentEvent::AgentEnd { .. })));
        assert_eq!(
            events
                .iter()
                .filter(|e| matches!(e, AgentEvent::TurnStart))
                .count(),
            1,
            "single turn for a text-only run"
        );
    }

    #[tokio::test]
    async fn tool_call_run_executes_then_continues() {
        let faux = FauxProvider::new();
        faux.push_tool_call("c1", "echo", json!({ "text": "hi" }));
        faux.push_text("all done");
        let provider: Arc<dyn LlmProvider> = Arc::new(faux);

        let (tx, mut rx) = mpsc::unbounded_channel();
        let messages = run_agent_loop(
            vec![Message::user_text("please echo")],
            ctx_with_echo(),
            AgentLoopConfig::new(model()),
            provider,
            CancellationToken::new(),
            tx,
        )
        .await;

        // user prompt, assistant(toolcall), toolResult, assistant("all done")
        assert_eq!(messages.len(), 4);
        assert!(matches!(messages[1], Message::Assistant(_)));
        assert!(matches!(messages[2], Message::ToolResult(_)));
        assert!(matches!(messages[3], Message::Assistant(_)));

        let events = drain(&mut rx);
        assert!(events
            .iter()
            .any(|e| matches!(e, AgentEvent::ToolExecutionStart { .. })));
        assert!(events
            .iter()
            .any(|e| matches!(e, AgentEvent::ToolExecutionEnd { is_error: false, .. })));
        assert_eq!(
            events
                .iter()
                .filter(|e| matches!(e, AgentEvent::TurnStart))
                .count(),
            2,
            "two turns: tool call turn + follow-up text turn"
        );
    }

    #[tokio::test]
    async fn aborted_stop_reason_ends_run() {
        let faux = FauxProvider::new();
        // A turn whose Done message is marked aborted (e.g. provider honored cancellation).
        faux.push_turn(vec![
            AssistantMessageEvent::Start,
            AssistantMessageEvent::Done {
                message: AssistantMessage {
                    content: vec![Content::text("partial")],
                    model: None,
                    provider: Some("faux".into()),
                    usage: Default::default(),
                    stop_reason: Some(StopReason::Aborted),
                    timestamp: None,
                },
            },
        ]);
        let provider: Arc<dyn LlmProvider> = Arc::new(faux);

        let (tx, mut rx) = mpsc::unbounded_channel();
        let _ = run_agent_loop(
            vec![Message::user_text("go")],
            AgentContext::new("sys"),
            AgentLoopConfig::new(model()),
            provider,
            CancellationToken::new(),
            tx,
        )
        .await;

        let events = drain(&mut rx);
        assert!(matches!(events.last(), Some(AgentEvent::AgentEnd { .. })));
        // no tool execution happened
        assert!(!events
            .iter()
            .any(|e| matches!(e, AgentEvent::ToolExecutionStart { .. })));
    }
```

- [ ] **Step 3: Build + test + lint**

Run (from `pirust/`):
```bash
cargo test -p pi-agent && cargo fmt --check && cargo clippy -- -D warnings
```
Expected: the three loop tests pass alongside all earlier `pi-agent` tests.

- [ ] **Step 4: Commit**

```bash
git add crates/pi-agent/src/agent_loop.rs
git commit -m "feat(pi-agent): add the sequential agent loop (run_agent_loop)"
```

---

## Task 2.7: Stream wrapper + public-API integration test

**Files:**
- Modify: `pirust/crates/pi-agent/src/agent_loop.rs`
- Modify: `pirust/crates/pi-agent/src/lib.rs`
- Create: `pirust/crates/pi-agent/tests/loop_contract.rs`

- [ ] **Step 1: Add the `agent_loop` wrapper + `AgentRun` above the `#[cfg(test)]` module in `agent_loop.rs`**

```rust
use tokio::task::JoinHandle;
use tokio_stream::wrappers::UnboundedReceiverStream;

/// Handle to a running agent loop: a stream of events plus the final messages.
pub struct AgentRun {
    /// Live stream of `AgentEvent`s.
    pub events: UnboundedReceiverStream<AgentEvent>,
    handle: JoinHandle<Vec<AgentMessage>>,
}

impl AgentRun {
    /// Await the loop's completion and return the produced messages.
    pub async fn result(self) -> Vec<AgentMessage> {
        self.handle.await.unwrap_or_default()
    }
}

/// Start an agent loop, returning a handle to its event stream and final result.
/// Events are buffered (unbounded), so the loop runs to completion whether or not
/// the caller drains `events`.
pub fn agent_loop(
    prompts: Vec<AgentMessage>,
    context: AgentContext,
    config: AgentLoopConfig,
    provider: Arc<dyn LlmProvider>,
    cancel: CancellationToken,
) -> AgentRun {
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
    let handle = tokio::spawn(async move {
        run_agent_loop(prompts, context, config, provider, cancel, tx).await
    });
    AgentRun {
        events: UnboundedReceiverStream::new(rx),
        handle,
    }
}
```

> `AgentContext` holds `Arc<dyn AgentTool>` and `ConvertToLlm` (a boxed `Fn`), both `Send + Sync`, so the spawned task is `Send`. If the compiler complains about `Send`, confirm tools are `Arc` (not `Rc`) and the closure is `Send + Sync`.

- [ ] **Step 2: Re-enable the `agent_loop` re-export in `lib.rs`**

In `pirust/crates/pi-agent/src/lib.rs`, add after the `pub use tool::AgentTool;` line:
```rust
pub use agent_loop::{agent_loop, run_agent_loop, AgentRun};
```

- [ ] **Step 3: Create `pirust/crates/pi-agent/tests/loop_contract.rs`**

```rust
//! Integration test: drive the agent loop through the public API as an external consumer.

use std::sync::Arc;

use async_trait::async_trait;
use futures::StreamExt;
use pi_agent::{
    agent_loop, AgentContext, AgentEvent, AgentLoopConfig, AgentTool, AgentToolResult, ToolError,
};
use pi_ai::{Content, FauxProvider, LlmProvider, Message, Model, ToolSchema};
use serde_json::{json, Value};
use tokio_util::sync::CancellationToken;

struct EchoTool;

#[async_trait]
impl AgentTool for EchoTool {
    fn name(&self) -> &str {
        "echo"
    }
    fn schema(&self) -> ToolSchema {
        ToolSchema {
            name: "echo".into(),
            description: "echo".into(),
            parameters: json!({ "type": "object" }),
        }
    }
    async fn execute(
        &self,
        _id: &str,
        args: Value,
        _cancel: CancellationToken,
    ) -> Result<AgentToolResult, ToolError> {
        let text = args.get("text").and_then(|v| v.as_str()).unwrap_or("");
        Ok(AgentToolResult {
            content: vec![Content::text(format!("echo: {text}"))],
            details: Value::Null,
            terminate: false,
        })
    }
}

fn model() -> Model {
    Model {
        id: "faux-1".into(),
        provider: "faux".into(),
        context_window: 8192,
        max_tokens: 4096,
        supports_thinking: false,
        supports_images: false,
    }
}

#[tokio::test]
async fn full_tool_using_run_through_public_api() {
    let faux = FauxProvider::new();
    faux.push_tool_call("c1", "echo", json!({ "text": "world" }));
    faux.push_text("finished");
    let provider: Arc<dyn LlmProvider> = Arc::new(faux);

    let mut context = AgentContext::new("you are a test agent");
    context.tools.push(Arc::new(EchoTool));

    let run = agent_loop(
        vec![Message::user_text("echo world")],
        context,
        AgentLoopConfig::new(model()),
        provider,
        CancellationToken::new(),
    );

    // Drain the live event stream.
    let mut events = Vec::new();
    let mut stream = run.events;
    while let Some(e) = stream.next().await {
        events.push(e);
    }

    assert!(events
        .iter()
        .any(|e| matches!(e, AgentEvent::ToolExecutionEnd { is_error: false, .. })));
    assert!(matches!(events.last(), Some(AgentEvent::AgentEnd { .. })));
}
```

> Note: `AgentRun` exposes `events` as a public field, so the test moves it out (`let mut stream = run.events;`). Because events are buffered unbounded, draining them to completion also lets the spawned loop finish. (If you also need the final messages, restructure to keep the `JoinHandle`; for this test the event stream suffices.)

- [ ] **Step 4: Build + test + lint (full workspace gate)**

Run (from `pirust/`):
```bash
cargo test && cargo fmt --check && cargo clippy --all-targets -- -D warnings
```
Expected: every test in both crates passes; fmt + clippy (including the integration test target) clean.

- [ ] **Step 5: Commit**

```bash
git add crates/pi-agent/src/agent_loop.rs crates/pi-agent/src/lib.rs crates/pi-agent/tests/loop_contract.rs Cargo.lock
git commit -m "feat(pi-agent): add agent_loop stream wrapper and integration test"
```

---

## Self-review (author checklist — already applied)

- **Spec coverage (Phase 2 = sequential core loop):** stream a turn → `stream_assistant_response` (Task 2.4); reconstruct from deltas → `MessageAccumulator` (Task 2.3); execute tool calls sequentially → `execute_tool_calls_sequential` (Task 2.5); emit `AgentEvent`s → throughout; the loop + `stopReason error/aborted` exit + `terminate` batching → `run_loop`/`run_agent_loop` (Task 2.6); abort via `CancellationToken` → executor break + loop guard + tests (Tasks 2.5–2.6). Deferred items (parallel exec, before/after hooks, steering/follow-up queues, custom messages, `transformContext`/`prepareNextTurn`, schema validation, tool `onUpdate`) are listed in the Notes as belonging to Phases 3–4/harness, matching the spec build order.
- **Placeholder scan:** No TBD/TODO. Every code step has complete code; every command has an expected result. The only intentional "stub then fill" is the empty module files in Task 2.1 so the crate compiles before later tasks add their bodies.
- **Type consistency:** `AgentMessage = Message`; `AgentToolCall = ToolCall`; `AgentToolResult { content, details, terminate }` with `::error()`; `AgentEvent` variants used identically in `agent_loop.rs` and tests; `AgentContext { system_prompt, messages, tools: Vec<Arc<dyn AgentTool>> }` via `AgentContext::new`; `AgentLoopConfig { model, options, convert_to_llm }` via `::new`; `run_agent_loop(prompts, context, config, provider: Arc<dyn LlmProvider>, cancel: CancellationToken, emit: UnboundedSender<AgentEvent>) -> Vec<AgentMessage>`; `agent_loop(...) -> AgentRun { events, result() }`. All match across tasks and the integration test imports.
- **Known compile-risk spots flagged for the implementer:** `&mut`→`&` coercion (`&*context`), the `Some(tool) if …` unused-binding clippy lint (use `_tool`), `tokio-util` feature for `CancellationToken`, and `Send` of the spawned task.
```
