//! Streaming events emitted by a provider during one assistant turn.
//! Ported from pi-ai's `AssistantMessageEvent`. The terminal `Done` event
//! carries the fully reconstructed message.

use crate::types::AssistantMessage;

#[derive(Debug, Clone, PartialEq)]
pub enum AssistantMessageEvent {
    Start,
    TextStart {
        index: usize,
    },
    TextDelta {
        index: usize,
        delta: String,
    },
    TextEnd {
        index: usize,
    },
    ThinkingStart {
        index: usize,
    },
    ThinkingDelta {
        index: usize,
        delta: String,
    },
    ThinkingEnd {
        index: usize,
    },
    ToolCallStart {
        index: usize,
        id: String,
        name: String,
    },
    ToolCallDelta {
        index: usize,
        args_delta: String,
    },
    ToolCallEnd {
        index: usize,
    },
    Done {
        message: AssistantMessage,
    },
    Error {
        message: String,
    },
}
