//! Core agent-loop types, ported from pi-agent-core's `types.ts`.

use futures::future::BoxFuture;
use pi_ai::{
    AssistantMessage, AssistantMessageEvent, Content, Message, Model, StreamOptions, ThinkingLevel,
    ToolCall, ToolResultMessage,
};
use serde_json::Value;
use thiserror::Error;

// `AgentMessage` is the role-tagged enum spanning the three LLM roles plus pi's
// four custom message roles. It lives in `crate::messages` and is re-exported here
// so existing `crate::types::AgentMessage` paths keep working.
pub use crate::messages::AgentMessage;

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
/// The standalone default keeps only the three LLM roles (`as_llm`); the harness
/// installs the richer `convert_to_llm` that also renders the custom variants.
pub type ConvertToLlm = Box<dyn Fn(&[AgentMessage]) -> Vec<Message> + Send + Sync>;

/// Transforms the agent message list before each LLM request. Ports pi's
/// `transformContext`; the harness bridges it to the `context` hook. `None` means
/// no transform (identity). Returns the (possibly replaced) message list.
pub type TransformContext =
    Box<dyn Fn(Vec<AgentMessage>) -> BoxFuture<'static, Vec<AgentMessage>> + Send + Sync>;

// ---------------------------------------------------------------------------
// Phase 3: tool execution mode, hooks, update callback
// ---------------------------------------------------------------------------

/// Controls whether tool calls in a single batch are executed sequentially or in parallel.
///
/// - `Parallel` (default): tool calls are prepared sequentially, then allowed tools execute
///   concurrently. `tool_execution_end` is emitted in tool completion order; tool-result
///   message artifacts are emitted later in assistant source order.
/// - `Sequential`: each tool call is fully prepared, executed, and finalized before the next starts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ToolExecutionMode {
    #[default]
    Parallel,
    Sequential,
}

/// Context passed to the `before_tool_call` hook.
pub struct BeforeToolCallContext {
    /// The assistant message that requested the tool call.
    pub assistant_message: AssistantMessage,
    /// The raw tool call block from `assistant_message.content`.
    pub tool_call: AgentToolCall,
    /// Tool arguments (raw JSON, no schema validation in Phase 3).
    pub args: Value,
}

/// Result returned from the `before_tool_call` hook.
///
/// Returning `block: true` prevents the tool from executing. The loop emits an error
/// tool result instead. `reason` becomes the text shown in that error result.
#[derive(Debug, Clone, Default)]
pub struct BeforeToolCallResult {
    pub block: bool,
    pub reason: Option<String>,
}

/// Context passed to the `after_tool_call` hook.
pub struct AfterToolCallContext {
    /// The assistant message that requested the tool call.
    pub assistant_message: AssistantMessage,
    /// The raw tool call block.
    pub tool_call: AgentToolCall,
    /// Tool arguments (raw JSON).
    pub args: Value,
    /// The executed tool result before any overrides.
    pub result: AgentToolResult,
    /// Whether the executed result is currently treated as an error.
    pub is_error: bool,
}

/// Partial override returned from the `after_tool_call` hook.
///
/// Merge semantics are field-by-field: only provided (Some) fields replace the original values.
#[derive(Debug, Clone, Default)]
pub struct AfterToolCallResult {
    pub content: Option<Vec<Content>>,
    pub details: Option<Value>,
    pub is_error: Option<bool>,
    pub terminate: Option<bool>,
}

/// Hook called before a tool executes. Return `Some(result)` to block or pass through.
pub type BeforeToolCall = Box<
    dyn Fn(BeforeToolCallContext) -> BoxFuture<'static, Option<BeforeToolCallResult>> + Send + Sync,
>;

/// Hook called after a tool executes. Return `Some(result)` to patch the tool result.
pub type AfterToolCall = Box<
    dyn Fn(AfterToolCallContext) -> BoxFuture<'static, Option<AfterToolCallResult>> + Send + Sync,
>;

/// Callback used by tools to stream partial execution updates to the loop.
pub type AgentToolUpdateCallback = Box<dyn Fn(AgentToolResult) + Send + Sync>;

// ---------------------------------------------------------------------------
// Phase 4: steering / follow-up queue draining
// ---------------------------------------------------------------------------

/// How a pending-message queue (steering or follow-up) is drained when polled.
///
/// - `OneAtATime` (default): each poll yields the single oldest queued message.
/// - `All`: each poll yields every queued message at once.
///
/// Ports pi-agent-core's `QueueMode` (`"one-at-a-time" | "all"`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum QueueMode {
    #[default]
    OneAtATime,
    All,
}

/// A queue-drain callback the loop polls for pending steering / follow-up messages.
///
/// Returns the messages to inject (possibly empty). Ports pi's
/// `getSteeringMessages` / `getFollowUpMessages` (`() => Promise<AgentMessage[]>`).
pub type MessageQueueFn = Box<dyn Fn() -> BoxFuture<'static, Vec<AgentMessage>> + Send + Sync>;

/// Replacement runtime state the loop adopts before the next provider request.
/// Ports pi's `AgentLoopTurnUpdate`. Each `Some` field replaces the loop's working
/// value for subsequent turns; `None` keeps the current value.
#[derive(Default)]
pub struct AgentLoopTurnUpdate {
    /// Replacement context for the next provider request (`None` = keep current).
    pub context: Option<AgentContext>,
    /// Replacement model for subsequent turns (`None` = keep current).
    pub model: Option<Model>,
    /// Replacement thinking level for subsequent turns (`None` = keep current).
    pub thinking_level: Option<ThinkingLevel>,
}

/// Called after `turn_end` and before the loop starts another provider request.
/// Returns `Some(update)` to swap context/model/thinking for subsequent turns, or
/// `None` to keep the current values. Ports pi's `prepareNextTurn`.
pub type PrepareNextTurnFn =
    Box<dyn Fn() -> BoxFuture<'static, Option<AgentLoopTurnUpdate>> + Send + Sync>;

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------

/// Per-run loop configuration.
pub struct AgentLoopConfig {
    pub model: Model,
    pub options: StreamOptions,
    pub convert_to_llm: ConvertToLlm,
    /// Optional transform applied to the message list before each LLM request.
    /// Ports pi's `transformContext`. `None` means identity (Phase 2 behavior).
    pub transform_context: Option<TransformContext>,
    /// Whether tool calls in a batch are executed sequentially or in parallel (default: `Parallel`).
    pub tool_execution: ToolExecutionMode,
    /// Optional hook called before each tool executes.
    pub before_tool_call: Option<BeforeToolCall>,
    /// Optional hook called after each tool executes.
    pub after_tool_call: Option<AfterToolCall>,
    /// Polled once before the loop starts and again after each turn for steering
    /// messages to inject before the next assistant response. Ports pi's
    /// `getSteeringMessages`. `None` means no steering (Phase 2 behavior).
    pub get_steering_messages: Option<MessageQueueFn>,
    /// Polled when the agent would otherwise stop; non-empty results re-enter the
    /// outer loop as pending messages. Ports pi's `getFollowUpMessages`. `None`
    /// means no follow-ups.
    pub get_follow_up_messages: Option<MessageQueueFn>,
    /// Called after each `turn_end`, before the next provider request. Returning an
    /// update swaps the loop's working model/thinking/context for subsequent turns.
    /// Ports pi's `prepareNextTurn`. `None` = identity (Phases 2–4 behavior).
    pub prepare_next_turn: Option<PrepareNextTurnFn>,
    // NOTE(Phase 7): pi's `shouldStopAfterTurn` is deferred to a later phase.
}

impl AgentLoopConfig {
    pub fn new(model: Model) -> Self {
        AgentLoopConfig {
            model,
            options: StreamOptions::default(),
            convert_to_llm: Box::new(|messages: &[AgentMessage]| {
                messages.iter().filter_map(|m| m.as_llm()).collect()
            }),
            transform_context: None,
            tool_execution: ToolExecutionMode::Parallel,
            before_tool_call: None,
            after_tool_call: None,
            get_steering_messages: None,
            get_follow_up_messages: None,
            prepare_next_turn: None,
        }
    }
}

// ---------------------------------------------------------------------------
// Events
// ---------------------------------------------------------------------------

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
    ToolExecutionUpdate {
        tool_call_id: String,
        tool_name: String,
        args: Value,
        partial_result: AgentToolResult,
    },
    ToolExecutionEnd {
        tool_call_id: String,
        tool_name: String,
        result: AgentToolResult,
        is_error: bool,
    },
}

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
    fn default_convert_to_llm_keeps_llm_roles() {
        let model = Model {
            id: "faux-1".into(),
            provider: "faux".into(),
            context_window: 8192,
            max_tokens: 4096,
            supports_thinking: false,
            supports_images: false,
        };
        let config = AgentLoopConfig::new(model);
        let input = vec![AgentMessage::user_text("hi")];
        let out = (config.convert_to_llm)(&input);
        assert_eq!(out, vec![Message::user_text("hi")]);
    }

    #[test]
    fn tool_execution_mode_default_is_parallel() {
        assert_eq!(ToolExecutionMode::default(), ToolExecutionMode::Parallel);
    }

    #[test]
    fn agent_loop_config_defaults_to_parallel_and_no_hooks() {
        let model = Model {
            id: "faux-1".into(),
            provider: "faux".into(),
            context_window: 8192,
            max_tokens: 4096,
            supports_thinking: false,
            supports_images: false,
        };
        let config = AgentLoopConfig::new(model);
        assert_eq!(config.tool_execution, ToolExecutionMode::Parallel);
        assert!(config.before_tool_call.is_none());
        assert!(config.after_tool_call.is_none());
    }

    #[test]
    fn before_tool_call_result_default() {
        let r = BeforeToolCallResult::default();
        assert!(!r.block);
        assert!(r.reason.is_none());
    }

    #[test]
    fn after_tool_call_result_default() {
        let r = AfterToolCallResult::default();
        assert!(r.content.is_none());
        assert!(r.details.is_none());
        assert!(r.is_error.is_none());
        assert!(r.terminate.is_none());
    }

    #[test]
    fn queue_mode_default_is_one_at_a_time() {
        assert_eq!(QueueMode::default(), QueueMode::OneAtATime);
    }

    #[test]
    fn agent_loop_config_queue_callbacks_default_to_none() {
        let model = Model {
            id: "faux-1".into(),
            provider: "faux".into(),
            context_window: 8192,
            max_tokens: 4096,
            supports_thinking: false,
            supports_images: false,
        };
        let config = AgentLoopConfig::new(model);
        assert!(config.get_steering_messages.is_none());
        assert!(config.get_follow_up_messages.is_none());
    }
}
