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
