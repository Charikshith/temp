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
