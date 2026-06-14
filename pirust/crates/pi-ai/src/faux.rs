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
        assert!(events.iter().any(
            |e| matches!(e, AssistantMessageEvent::TextDelta { delta, .. } if delta == "hello")
        ));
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

        let m1 = collect_result(faux.stream(test_request()).await)
            .await
            .unwrap();
        let m2 = collect_result(faux.stream(test_request()).await)
            .await
            .unwrap();

        assert_eq!(m1.content, vec![Content::text("first")]);
        assert_eq!(m2.content, vec![Content::text("second")]);
    }

    #[tokio::test]
    async fn tool_call_turn_yields_tool_call_content() {
        let faux = FauxProvider::new();
        faux.push_tool_call("call_1", "read", json!({ "path": "a.txt" }));

        let message = collect_result(faux.stream(test_request()).await)
            .await
            .unwrap();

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
