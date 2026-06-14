//! Anthropic Messages API provider.
//!
//! Port of `packages/ai/src/providers/anthropic.ts`.
//! Wire field names verified against node_modules/@anthropic-ai/sdk/resources/messages.d.ts.

use async_trait::async_trait;
use futures::StreamExt;
use pi_ai::{
    AssistantMessage, AssistantMessageEvent, Content, EventStream, LlmProvider, StopReason,
    StreamRequest, ToolCall, Usage,
};
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::sync::mpsc;

use crate::sse::{parse_data_line, SseBytesReader};
use crate::transform::{build_anthropic_messages, build_anthropic_tools};

// ---------------------------------------------------------------------------
// Wire shapes for Anthropic SSE events
// (Field names from @anthropic-ai/sdk/resources/messages.d.ts)
// ---------------------------------------------------------------------------

/// Discriminated union of all Anthropic SSE event payloads.
/// `type` is snake_case; inner field names are also snake_case (SDK JSON shape).
#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub(crate) enum AnthropicEvent {
    MessageStart {
        message: MessageStartPayload,
    },
    ContentBlockStart {
        index: usize,
        content_block: ContentBlockStartPayload,
    },
    ContentBlockDelta {
        index: usize,
        delta: ContentBlockDelta,
    },
    ContentBlockStop {
        index: usize,
    },
    MessageDelta {
        delta: MessageDeltaPayload,
        usage: MessageDeltaUsage,
    },
    MessageStop,
    Ping,
    Error {
        error: AnthropicErrorPayload,
    },
}

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct MessageStartPayload {
    #[allow(dead_code)]
    pub id: String,
    pub usage: MessageStartUsage,
}

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct MessageStartUsage {
    pub input_tokens: Option<u64>,
    pub output_tokens: Option<u64>,
    pub cache_read_input_tokens: Option<u64>,
    pub cache_creation_input_tokens: Option<u64>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub(crate) enum ContentBlockStartPayload {
    /// The initial text value from Anthropic is always empty; we ignore it.
    Text {
        #[allow(dead_code)]
        text: String,
    },
    /// The initial thinking value from Anthropic is always empty; we ignore it.
    Thinking {
        #[allow(dead_code)]
        thinking: String,
    },
    RedactedThinking {
        data: String,
    },
    ToolUse {
        id: String,
        name: String,
    },
}

// Variant names must match the Anthropic wire `type` values (text_delta, etc.).
#[allow(clippy::enum_variant_names)]
#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub(crate) enum ContentBlockDelta {
    TextDelta { text: String },
    ThinkingDelta { thinking: String },
    SignatureDelta { signature: String },
    InputJsonDelta { partial_json: String },
}

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct MessageDeltaPayload {
    pub stop_reason: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct MessageDeltaUsage {
    pub input_tokens: Option<u64>,
    pub output_tokens: Option<u64>,
    pub cache_read_input_tokens: Option<u64>,
    pub cache_creation_input_tokens: Option<u64>,
}

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct AnthropicErrorPayload {
    pub message: String,
}

// ---------------------------------------------------------------------------
// Block accumulator (module-level so it's shareable across functions)
// ---------------------------------------------------------------------------

/// Accumulated state for one content block during streaming.
#[derive(Debug)]
pub(crate) enum BlockAcc {
    Text {
        text: String,
    },
    Thinking {
        thinking: String,
        signature: String,
    },
    RedactedThinking {
        data: String,
    },
    ToolUse {
        id: String,
        name: String,
        partial_json: String,
    },
}

fn set_block(blocks: &mut Vec<Option<BlockAcc>>, index: usize, b: BlockAcc) {
    if index >= blocks.len() {
        blocks.resize_with(index + 1, || None);
    }
    blocks[index] = Some(b);
}

/// Build the final `Vec<Content>` from the per-block accumulator array.
fn reconstruct_content(blocks: &[Option<BlockAcc>]) -> Vec<Content> {
    blocks
        .iter()
        .filter_map(|b| b.as_ref())
        .map(|b| match b {
            BlockAcc::Text { text } => Content::Text {
                text: text.clone(),
                text_signature: None,
            },
            BlockAcc::Thinking {
                thinking,
                signature,
            } => Content::Thinking {
                thinking: thinking.clone(),
                thinking_signature: if signature.is_empty() {
                    None
                } else {
                    Some(signature.clone())
                },
                redacted: false,
            },
            BlockAcc::RedactedThinking { data } => Content::Thinking {
                thinking: String::new(),
                thinking_signature: Some(data.clone()),
                redacted: true,
            },
            BlockAcc::ToolUse {
                id,
                name,
                partial_json,
            } => Content::ToolCall(ToolCall {
                id: id.clone(),
                name: name.clone(),
                arguments: parse_streaming_json(partial_json),
                thought_signature: None,
            }),
        })
        .collect()
}

/// Best-effort parse of a (possibly partial/empty) streaming-JSON tool-call
/// argument buffer. Port of pi's `parseStreamingJson(...) || {}`.
pub(crate) fn parse_streaming_json(raw: &str) -> Value {
    if raw.trim().is_empty() {
        return json!({});
    }
    serde_json::from_str(raw).unwrap_or_else(|_| json!({}))
}

/// Map Anthropic `stop_reason` strings to our `StopReason`.
/// Port of `mapStopReason` in anthropic.ts.
pub(crate) fn map_stop_reason(reason: &str) -> StopReason {
    match reason {
        "end_turn" | "stop_sequence" | "pause_turn" => StopReason::EndTurn,
        "max_tokens" => StopReason::MaxTokens,
        "tool_use" => StopReason::ToolUse,
        _ => StopReason::Error,
    }
}

// ---------------------------------------------------------------------------
// Request body builder
// ---------------------------------------------------------------------------

/// Build the full Anthropic Messages API request JSON body.
pub(crate) fn build_request_body(request: &StreamRequest) -> Value {
    let messages = build_anthropic_messages(&request.context.messages);
    let tools = build_anthropic_tools(&request.context.tools);

    let mut body = json!({
        "model": request.model.id,
        "max_tokens": request.options.max_tokens,
        "messages": messages,
        "stream": true,
    });

    if let Some(sys) = &request.context.system {
        if !sys.trim().is_empty() {
            body["system"] = json!([{"type": "text", "text": sys}]);
        }
    }

    if !tools.is_empty() {
        body["tools"] = json!(tools);
    }

    if let Some(temp) = request.options.temperature {
        body["temperature"] = json!(temp);
    }

    body
}

// ---------------------------------------------------------------------------
// Pure SSE event dispatcher (testable without HTTP)
// ---------------------------------------------------------------------------

/// Process one parsed `AnthropicEvent`, updating accumulator state and sending
/// mapped events through `tx`. Returns `Err` only on hard parse/logic failures.
pub(crate) fn dispatch_anthropic_event(
    event: AnthropicEvent,
    blocks: &mut Vec<Option<BlockAcc>>,
    usage: &mut Usage,
    stop_reason: &mut StopReason,
    tx: &mpsc::UnboundedSender<AssistantMessageEvent>,
) -> Result<(), String> {
    match event {
        AnthropicEvent::MessageStart { message } => {
            usage.input = message.usage.input_tokens.unwrap_or(0);
            usage.output = message.usage.output_tokens.unwrap_or(0);
            usage.cache_read = message.usage.cache_read_input_tokens.unwrap_or(0);
            usage.cache_write = message.usage.cache_creation_input_tokens.unwrap_or(0);
            let _ = tx.send(AssistantMessageEvent::Start);
        }

        AnthropicEvent::ContentBlockStart {
            index,
            content_block,
        } => match content_block {
            ContentBlockStartPayload::Text { .. } => {
                set_block(
                    blocks,
                    index,
                    BlockAcc::Text {
                        text: String::new(),
                    },
                );
                let _ = tx.send(AssistantMessageEvent::TextStart { index });
            }
            ContentBlockStartPayload::Thinking { .. } => {
                set_block(
                    blocks,
                    index,
                    BlockAcc::Thinking {
                        thinking: String::new(),
                        signature: String::new(),
                    },
                );
                let _ = tx.send(AssistantMessageEvent::ThinkingStart { index });
            }
            ContentBlockStartPayload::RedactedThinking { data } => {
                set_block(blocks, index, BlockAcc::RedactedThinking { data });
                let _ = tx.send(AssistantMessageEvent::ThinkingStart { index });
            }
            ContentBlockStartPayload::ToolUse { id, name } => {
                set_block(
                    blocks,
                    index,
                    BlockAcc::ToolUse {
                        id: id.clone(),
                        name: name.clone(),
                        partial_json: String::new(),
                    },
                );
                let _ = tx.send(AssistantMessageEvent::ToolCallStart { index, id, name });
            }
        },

        AnthropicEvent::ContentBlockDelta { index, delta } => {
            let slot = blocks.get_mut(index).and_then(|s| s.as_mut());
            match (delta, slot) {
                (ContentBlockDelta::TextDelta { text: d }, Some(BlockAcc::Text { text })) => {
                    text.push_str(&d);
                    let _ = tx.send(AssistantMessageEvent::TextDelta { index, delta: d });
                }
                (
                    ContentBlockDelta::ThinkingDelta { thinking: d },
                    Some(BlockAcc::Thinking { thinking, .. }),
                ) => {
                    thinking.push_str(&d);
                    let _ = tx.send(AssistantMessageEvent::ThinkingDelta { index, delta: d });
                }
                (
                    ContentBlockDelta::SignatureDelta { signature: sig },
                    Some(BlockAcc::Thinking { signature, .. }),
                ) => {
                    signature.push_str(&sig);
                    // No external event for signature_delta — internal state only.
                }
                (
                    ContentBlockDelta::InputJsonDelta { partial_json: frag },
                    Some(BlockAcc::ToolUse { partial_json, .. }),
                ) => {
                    partial_json.push_str(&frag);
                    let _ = tx.send(AssistantMessageEvent::ToolCallDelta {
                        index,
                        args_delta: frag,
                    });
                }
                _ => {} // mismatched or unknown — drop
            }
        }

        AnthropicEvent::ContentBlockStop { index } => {
            if let Some(Some(acc)) = blocks.get(index) {
                match acc {
                    BlockAcc::Text { .. } => {
                        let _ = tx.send(AssistantMessageEvent::TextEnd { index });
                    }
                    BlockAcc::Thinking { .. } | BlockAcc::RedactedThinking { .. } => {
                        let _ = tx.send(AssistantMessageEvent::ThinkingEnd { index });
                    }
                    BlockAcc::ToolUse { .. } => {
                        let _ = tx.send(AssistantMessageEvent::ToolCallEnd { index });
                    }
                }
            }
        }

        AnthropicEvent::MessageDelta { delta, usage: u } => {
            if let Some(reason) = delta.stop_reason {
                *stop_reason = map_stop_reason(&reason);
            }
            if let Some(v) = u.input_tokens {
                usage.input = v;
            }
            if let Some(v) = u.output_tokens {
                usage.output = v;
            }
            if let Some(v) = u.cache_read_input_tokens {
                usage.cache_read = v;
            }
            if let Some(v) = u.cache_creation_input_tokens {
                usage.cache_write = v;
            }
        }

        AnthropicEvent::MessageStop => {
            let content = reconstruct_content(blocks);
            let message = AssistantMessage {
                content,
                model: None,
                provider: Some("anthropic".into()),
                usage: usage.clone(),
                stop_reason: Some(*stop_reason),
                timestamp: None,
            };
            let _ = tx.send(AssistantMessageEvent::Done { message });
        }

        AnthropicEvent::Error { error } => {
            return Err(error.message);
        }

        AnthropicEvent::Ping => {}
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// HTTP + SSE transport
// ---------------------------------------------------------------------------

/// Anthropic Messages API `LlmProvider`.
///
/// Reads `ANTHROPIC_API_KEY` from env when `api_key` is not provided.
/// `base_url` defaults to `https://api.anthropic.com`.
#[derive(Debug, Clone)]
pub struct AnthropicProvider {
    pub api_key: String,
    pub base_url: String,
}

impl AnthropicProvider {
    /// Create from env var `ANTHROPIC_API_KEY`. Panics if not set.
    pub fn from_env() -> Self {
        let api_key = std::env::var("ANTHROPIC_API_KEY").expect("ANTHROPIC_API_KEY not set");
        AnthropicProvider {
            api_key,
            base_url: "https://api.anthropic.com".into(),
        }
    }

    /// Create with an explicit key and default base URL.
    pub fn new(api_key: impl Into<String>) -> Self {
        AnthropicProvider {
            api_key: api_key.into(),
            base_url: "https://api.anthropic.com".into(),
        }
    }

    /// Create with explicit key and base URL (for testing / proxies).
    pub fn with_base_url(api_key: impl Into<String>, base_url: impl Into<String>) -> Self {
        AnthropicProvider {
            api_key: api_key.into(),
            base_url: base_url.into(),
        }
    }
}

#[async_trait]
impl LlmProvider for AnthropicProvider {
    async fn stream(&self, request: StreamRequest) -> EventStream {
        let (tx, rx) = mpsc::unbounded_channel::<AssistantMessageEvent>();
        let api_key = self.api_key.clone();
        let base_url = self.base_url.clone();

        tokio::spawn(async move {
            if let Err(msg) = run_anthropic_stream(base_url, api_key, request, &tx).await {
                let _ = tx.send(AssistantMessageEvent::Error { message: msg });
            }
        });

        Box::pin(tokio_stream::wrappers::UnboundedReceiverStream::new(rx))
    }
}

async fn run_anthropic_stream(
    base_url: String,
    api_key: String,
    request: StreamRequest,
    tx: &mpsc::UnboundedSender<AssistantMessageEvent>,
) -> Result<(), String> {
    let body = build_request_body(&request);
    let body_json = serde_json::to_vec(&body).map_err(|e| format!("serialize: {e}"))?;
    let url = format!("{}/v1/messages", base_url.trim_end_matches('/'));

    let client = reqwest::Client::new();
    let response = client
        .post(&url)
        .header("x-api-key", &api_key)
        .header("anthropic-version", "2023-06-01")
        .header("content-type", "application/json")
        .header("accept", "text/event-stream")
        .body(body_json)
        .send()
        .await
        .map_err(|e| format!("Anthropic HTTP error: {e}"))?;

    if !response.status().is_success() {
        let status = response.status();
        let text = response.text().await.unwrap_or_default();
        let detail = serde_json::from_str::<Value>(&text).ok().and_then(|v| {
            v.get("error")
                .and_then(|e| e.get("message"))
                .and_then(|m| m.as_str())
                .map(str::to_string)
        });
        return Err(match detail {
            Some(d) => format!("Anthropic error: {d}"),
            None => format!("Anthropic error: HTTP {status}"),
        });
    }

    let mut blocks: Vec<Option<BlockAcc>> = Vec::new();
    let mut usage = Usage::default();
    let mut stop_reason = StopReason::EndTurn;
    let mut saw_message_start = false;
    let mut saw_message_stop = false;
    let mut byte_stream = response.bytes_stream();
    let mut reader = SseBytesReader::new();

    let mut handle_line = |line: &str| -> Result<(), String> {
        let Some(payload) = parse_data_line(line) else {
            return Ok(());
        };
        let event: AnthropicEvent = serde_json::from_str(payload)
            .map_err(|e| format!("Anthropic SSE parse error: {e}; raw={payload}"))?;
        match &event {
            AnthropicEvent::MessageStart { .. } => saw_message_start = true,
            AnthropicEvent::MessageStop => saw_message_stop = true,
            _ => {}
        }
        dispatch_anthropic_event(event, &mut blocks, &mut usage, &mut stop_reason, tx)
    };

    while let Some(chunk) = byte_stream.next().await {
        let chunk = chunk.map_err(|e| format!("Anthropic stream read: {e}"))?;
        let lines = reader.feed(&chunk);
        for line in lines {
            handle_line(&line)?;
        }
    }
    if let Some(line) = reader.flush() {
        handle_line(&line)?;
    }

    // Mirrors anthropic.ts: a stream that started (message_start) but never
    // delivered message_stop was truncated; surface it as an error rather than
    // ending silently with no terminal Done event.
    if saw_message_start && !saw_message_stop {
        return Err("Anthropic stream ended before message_stop".into());
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use pi_ai::{collect_result, Context, Model, StreamOptions};
    use serde_json::json;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    fn model() -> Model {
        Model {
            id: "claude-3-5-sonnet-20241022".into(),
            provider: "anthropic".into(),
            context_window: 200000,
            max_tokens: 8192,
            supports_thinking: false,
            supports_images: false,
        }
    }

    fn request(ctx: Context) -> StreamRequest {
        StreamRequest {
            model: model(),
            context: ctx,
            options: StreamOptions::default(),
        }
    }

    // --- request building ---

    #[test]
    fn request_body_has_required_fields() {
        use pi_ai::{Content, Message, UserMessage};
        let ctx = Context {
            system: Some("You are helpful.".into()),
            messages: vec![Message::User(UserMessage {
                content: vec![Content::text("hello")],
                timestamp: None,
            })],
            tools: vec![],
        };
        let body = build_request_body(&request(ctx));
        assert_eq!(body["model"], "claude-3-5-sonnet-20241022");
        assert_eq!(body["stream"], true);
        assert!(body["max_tokens"].is_number());
        assert!(body["system"].is_array());
        let msgs = body["messages"].as_array().unwrap();
        assert_eq!(msgs[0]["role"], "user");
    }

    #[test]
    fn request_body_with_tools() {
        use pi_ai::{Context, ToolSchema};
        let ctx = Context {
            system: None,
            messages: vec![],
            tools: vec![ToolSchema {
                name: "read".into(),
                description: "Read a file".into(),
                parameters: json!({
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"]
                }),
            }],
        };
        let body = build_request_body(&request(ctx));
        let tools = body["tools"].as_array().unwrap();
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0]["name"], "read");
        assert_eq!(tools[0]["input_schema"]["type"], "object");
    }

    #[test]
    fn request_body_no_tools_omits_tools_field() {
        let ctx = Context {
            system: None,
            messages: vec![],
            tools: vec![],
        };
        let body = build_request_body(&request(ctx));
        assert!(body.get("tools").is_none());
    }

    // --- stop reason mapping ---

    #[test]
    fn stop_reason_mapping() {
        assert_eq!(map_stop_reason("end_turn"), StopReason::EndTurn);
        assert_eq!(map_stop_reason("max_tokens"), StopReason::MaxTokens);
        assert_eq!(map_stop_reason("tool_use"), StopReason::ToolUse);
        assert_eq!(map_stop_reason("refusal"), StopReason::Error);
        assert_eq!(map_stop_reason("sensitive"), StopReason::Error);
        assert_eq!(map_stop_reason("stop_sequence"), StopReason::EndTurn);
        assert_eq!(map_stop_reason("pause_turn"), StopReason::EndTurn);
    }

    // --- streaming JSON parse ---

    #[test]
    fn parse_streaming_json_empty_returns_empty_object() {
        assert_eq!(parse_streaming_json(""), json!({}));
        assert_eq!(parse_streaming_json("  "), json!({}));
    }

    #[test]
    fn parse_streaming_json_partial_returns_empty_object() {
        assert_eq!(parse_streaming_json("{\"key\":"), json!({}));
    }

    #[test]
    fn parse_streaming_json_complete_returns_value() {
        assert_eq!(
            parse_streaming_json("{\"path\":\"a.txt\"}"),
            json!({"path": "a.txt"})
        );
    }

    // --- pure SSE event dispatch ---

    fn drive_events(
        events_json: &[&str],
    ) -> (Vec<AssistantMessageEvent>, Option<AssistantMessage>) {
        let (tx, mut rx) = mpsc::unbounded_channel::<AssistantMessageEvent>();
        let mut blocks: Vec<Option<BlockAcc>> = Vec::new();
        let mut usage = Usage::default();
        let mut stop_reason = StopReason::EndTurn;

        for raw in events_json {
            let event: AnthropicEvent = serde_json::from_str(raw).unwrap();
            dispatch_anthropic_event(event, &mut blocks, &mut usage, &mut stop_reason, &tx)
                .unwrap();
        }
        drop(tx);

        let mut events = Vec::new();
        let mut done_msg = None;
        while let Ok(ev) = rx.try_recv() {
            if let AssistantMessageEvent::Done { message } = &ev {
                done_msg = Some(message.clone());
            }
            events.push(ev);
        }
        (events, done_msg)
    }

    #[test]
    fn canned_text_stream_emits_events_and_done() {
        let events_json: &[&str] = &[
            r#"{"type":"message_start","message":{"id":"msg_01","type":"message","role":"assistant","content":[],"model":"x","stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":25,"output_tokens":1,"cache_read_input_tokens":0,"cache_creation_input_tokens":0}}}"#,
            r#"{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}"#,
            r#"{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hello"}}"#,
            r#"{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":", world"}}"#,
            r#"{"type":"content_block_stop","index":0}"#,
            r#"{"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"input_tokens":25,"output_tokens":10,"cache_read_input_tokens":0,"cache_creation_input_tokens":0}}"#,
            r#"{"type":"message_stop"}"#,
        ];

        let (events, done_msg) = drive_events(events_json);
        let kinds: Vec<&str> = events
            .iter()
            .map(|e| match e {
                AssistantMessageEvent::Start => "start",
                AssistantMessageEvent::TextStart { .. } => "text_start",
                AssistantMessageEvent::TextDelta { .. } => "text_delta",
                AssistantMessageEvent::TextEnd { .. } => "text_end",
                AssistantMessageEvent::Done { .. } => "done",
                _ => "other",
            })
            .collect();
        assert_eq!(
            kinds,
            vec![
                "start",
                "text_start",
                "text_delta",
                "text_delta",
                "text_end",
                "done"
            ]
        );

        let msg = done_msg.unwrap();
        assert_eq!(msg.stop_reason, Some(StopReason::EndTurn));
        assert_eq!(msg.usage.input, 25);
        assert_eq!(msg.usage.output, 10);
        match &msg.content[0] {
            Content::Text { text, .. } => assert_eq!(text, "Hello, world"),
            other => panic!("expected text, got {other:?}"),
        }
    }

    #[test]
    fn canned_tool_use_stream_reconstructs_tool_call() {
        let events_json: &[&str] = &[
            r#"{"type":"message_start","message":{"id":"msg_02","type":"message","role":"assistant","content":[],"model":"x","stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":50,"output_tokens":1,"cache_read_input_tokens":0,"cache_creation_input_tokens":0}}}"#,
            r#"{"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"toolu_01","name":"read"}}"#,
            r#"{"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\"path\":"}}"#,
            r#"{"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"\"a.txt\"}"}}"#,
            r#"{"type":"content_block_stop","index":0}"#,
            r#"{"type":"message_delta","delta":{"stop_reason":"tool_use","stop_sequence":null},"usage":{"input_tokens":50,"output_tokens":20,"cache_read_input_tokens":0,"cache_creation_input_tokens":0}}"#,
            r#"{"type":"message_stop"}"#,
        ];

        let (_events, done_msg) = drive_events(events_json);
        let msg = done_msg.unwrap();
        assert_eq!(msg.stop_reason, Some(StopReason::ToolUse));
        assert_eq!(msg.content.len(), 1);
        match &msg.content[0] {
            Content::ToolCall(tc) => {
                assert_eq!(tc.id, "toolu_01");
                assert_eq!(tc.name, "read");
                assert_eq!(tc.arguments, json!({"path": "a.txt"}));
            }
            other => panic!("expected tool call, got {other:?}"),
        }
    }

    #[test]
    fn canned_thinking_stream_with_signature() {
        let events_json: &[&str] = &[
            r#"{"type":"message_start","message":{"id":"msg_03","type":"message","role":"assistant","content":[],"model":"x","stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":10,"output_tokens":1,"cache_read_input_tokens":0,"cache_creation_input_tokens":0}}}"#,
            r#"{"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}"#,
            r#"{"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"let me think"}}"#,
            r#"{"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"sig_abc"}}"#,
            r#"{"type":"content_block_stop","index":0}"#,
            r#"{"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}}"#,
            r#"{"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"result"}}"#,
            r#"{"type":"content_block_stop","index":1}"#,
            r#"{"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"input_tokens":10,"output_tokens":15,"cache_read_input_tokens":0,"cache_creation_input_tokens":0}}"#,
            r#"{"type":"message_stop"}"#,
        ];

        let (_events, done_msg) = drive_events(events_json);
        let msg = done_msg.unwrap();
        assert_eq!(msg.content.len(), 2);
        match &msg.content[0] {
            Content::Thinking {
                thinking,
                thinking_signature,
                redacted,
            } => {
                assert_eq!(thinking, "let me think");
                assert_eq!(thinking_signature.as_deref(), Some("sig_abc"));
                assert!(!redacted);
            }
            other => panic!("expected thinking, got {other:?}"),
        }
        match &msg.content[1] {
            Content::Text { text, .. } => assert_eq!(text, "result"),
            other => panic!("expected text, got {other:?}"),
        }
    }

    #[test]
    fn partial_tool_args_default_to_empty_object() {
        let events_json: &[&str] = &[
            r#"{"type":"message_start","message":{"id":"m","type":"message","role":"assistant","content":[],"model":"x","stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":1,"output_tokens":1,"cache_read_input_tokens":0,"cache_creation_input_tokens":0}}}"#,
            r#"{"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"t1","name":"do"}}"#,
            r#"{"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\"incomplete\":"}}"#,
            r#"{"type":"content_block_stop","index":0}"#,
            r#"{"type":"message_delta","delta":{"stop_reason":"tool_use","stop_sequence":null},"usage":{"input_tokens":1,"output_tokens":5,"cache_read_input_tokens":0,"cache_creation_input_tokens":0}}"#,
            r#"{"type":"message_stop"}"#,
        ];
        let (_events, done_msg) = drive_events(events_json);
        let msg = done_msg.unwrap();
        match &msg.content[0] {
            Content::ToolCall(tc) => assert_eq!(tc.arguments, json!({})),
            other => panic!("expected tool call, got {other:?}"),
        }
    }

    #[test]
    fn cache_usage_fields_populated() {
        let events_json: &[&str] = &[
            r#"{"type":"message_start","message":{"id":"m","type":"message","role":"assistant","content":[],"model":"x","stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":100,"output_tokens":1,"cache_read_input_tokens":50,"cache_creation_input_tokens":25}}}"#,
            r#"{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}"#,
            r#"{"type":"content_block_stop","index":0}"#,
            r#"{"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"input_tokens":100,"output_tokens":5,"cache_read_input_tokens":50,"cache_creation_input_tokens":25}}"#,
            r#"{"type":"message_stop"}"#,
        ];
        let (_events, done_msg) = drive_events(events_json);
        let msg = done_msg.unwrap();
        assert_eq!(msg.usage.cache_read, 50);
        assert_eq!(msg.usage.cache_write, 25);
    }

    #[test]
    fn dispatch_without_message_stop_emits_no_done() {
        // Events arrive but the stream is cut off before message_stop. The pure
        // dispatcher must never synthesize a spurious Done on its own; the Done
        // event is only produced by an explicit message_stop event.
        let events_json: &[&str] = &[
            r#"{"type":"message_start","message":{"id":"m","type":"message","role":"assistant","content":[],"model":"x","stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":10,"output_tokens":1,"cache_read_input_tokens":0,"cache_creation_input_tokens":0}}}"#,
            r#"{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}"#,
            r#"{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"partial"}}"#,
            // No content_block_stop, no message_delta, no message_stop.
        ];
        let (events, done_msg) = drive_events(events_json);
        assert!(
            done_msg.is_none(),
            "no Done event expected on premature close"
        );
        assert!(
            !events
                .iter()
                .any(|e| matches!(e, AssistantMessageEvent::Done { .. })),
            "no Done event should be emitted"
        );
    }

    // --- mock HTTP server round-trips ---

    async fn spawn_mock_server(body: Vec<u8>) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut buf = vec![0u8; 8192];
            let _ = socket.read(&mut buf).await;
            let head =
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
            socket.write_all(head.as_bytes()).await.unwrap();
            socket.write_all(&body).await.unwrap();
            socket.flush().await.unwrap();
        });
        format!("http://{addr}")
    }

    fn canned_text_sse() -> Vec<u8> {
        concat!(
            "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_01\",\"type\":\"message\",\"role\":\"assistant\",\"content\":[],\"model\":\"x\",\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{\"input_tokens\":10,\"output_tokens\":1,\"cache_read_input_tokens\":0,\"cache_creation_input_tokens\":0}}}\n\n",
            "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"hello world\"}}\n\n",
            "data: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
            "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\",\"stop_sequence\":null},\"usage\":{\"input_tokens\":10,\"output_tokens\":5,\"cache_read_input_tokens\":0,\"cache_creation_input_tokens\":0}}\n\n",
            "data: {\"type\":\"message_stop\"}\n\n",
        ).as_bytes().to_vec()
    }

    #[tokio::test]
    async fn mock_server_round_trip_text_only() {
        let base_url = spawn_mock_server(canned_text_sse()).await;
        let provider = AnthropicProvider::with_base_url("test-key", base_url);
        let ctx = Context {
            system: None,
            messages: vec![pi_ai::Message::user_text("hi")],
            tools: vec![],
        };
        let msg = collect_result(provider.stream(request(ctx)).await)
            .await
            .expect("Done");
        assert_eq!(msg.stop_reason, Some(StopReason::EndTurn));
        assert_eq!(msg.usage.input, 10);
        assert_eq!(msg.usage.output, 5);
        match &msg.content[0] {
            Content::Text { text, .. } => assert_eq!(text, "hello world"),
            other => panic!("expected text, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn mock_server_round_trip_tool_use() {
        let sse = concat!(
            "data: {\"type\":\"message_start\",\"message\":{\"id\":\"m\",\"type\":\"message\",\"role\":\"assistant\",\"content\":[],\"model\":\"x\",\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{\"input_tokens\":30,\"output_tokens\":1,\"cache_read_input_tokens\":0,\"cache_creation_input_tokens\":0}}}\n\n",
            "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"tu1\",\"name\":\"search\"}}\n\n",
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"q\\\":\"}}\n\n",
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"\\\"rust\\\"\"}}\n\n",
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"}\"}}\n\n",
            "data: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
            "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\",\"stop_sequence\":null},\"usage\":{\"input_tokens\":30,\"output_tokens\":15,\"cache_read_input_tokens\":0,\"cache_creation_input_tokens\":0}}\n\n",
            "data: {\"type\":\"message_stop\"}\n\n",
        ).as_bytes().to_vec();

        let base_url = spawn_mock_server(sse).await;
        let provider = AnthropicProvider::with_base_url("k", base_url);
        let ctx = Context {
            system: None,
            messages: vec![pi_ai::Message::user_text("search")],
            tools: vec![],
        };
        let msg = collect_result(provider.stream(request(ctx)).await)
            .await
            .unwrap();
        assert_eq!(msg.stop_reason, Some(StopReason::ToolUse));
        match &msg.content[0] {
            Content::ToolCall(tc) => {
                assert_eq!(tc.name, "search");
                assert_eq!(tc.arguments["q"], "rust");
            }
            other => panic!("expected tool call, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn premature_stream_close_surfaces_error_not_done() {
        // Stream sends message_start and some content, then the connection is
        // closed WITHOUT message_stop. The provider must surface this as an
        // Error (mirroring "Anthropic stream ended before message_stop" in
        // anthropic.ts), not a spurious Done and not a silent NoTerminalEvent.
        let sse = concat!(
            "data: {\"type\":\"message_start\",\"message\":{\"id\":\"m\",\"type\":\"message\",\"role\":\"assistant\",\"content\":[],\"model\":\"x\",\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{\"input_tokens\":10,\"output_tokens\":1,\"cache_read_input_tokens\":0,\"cache_creation_input_tokens\":0}}}\n\n",
            "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"partial\"}}\n\n",
            // connection closes here — no content_block_stop, no message_stop
        )
        .as_bytes()
        .to_vec();

        let base_url = spawn_mock_server(sse).await;
        let provider = AnthropicProvider::with_base_url("k", base_url);
        let ctx = Context {
            system: None,
            messages: vec![pi_ai::Message::user_text("hi")],
            tools: vec![],
        };
        let err = collect_result(provider.stream(request(ctx)).await)
            .await
            .unwrap_err();
        match err {
            pi_ai::ProviderError::Request(m) => {
                assert!(
                    m.contains("message_stop"),
                    "expected 'message_stop' in error, got: {m}"
                );
            }
            other => panic!("expected Request error on premature close, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn mock_server_http_error_maps_to_provider_error() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut buf = vec![0u8; 4096];
            let _ = socket.read(&mut buf).await;
            let body = r#"{"type":"error","error":{"type":"invalid_request_error","message":"bad request"}}"#;
            let resp = format!(
                "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            socket.write_all(resp.as_bytes()).await.unwrap();
            socket.flush().await.unwrap();
        });

        let provider = AnthropicProvider::with_base_url("k", format!("http://{addr}"));
        let ctx = Context {
            system: None,
            messages: vec![],
            tools: vec![],
        };
        let err = collect_result(provider.stream(request(ctx)).await)
            .await
            .unwrap_err();
        match err {
            pi_ai::ProviderError::Request(m) => {
                assert!(m.contains("bad request") || m.contains("400"), "msg: {m}");
            }
            other => panic!("expected Request error, got {other:?}"),
        }
    }

    /// Live smoke test — only runs when ANTHROPIC_API_KEY is set.
    #[tokio::test]
    #[ignore]
    async fn live_smoke_test() {
        let provider = AnthropicProvider::from_env();
        let ctx = Context {
            system: Some("You are a test assistant.".into()),
            messages: vec![pi_ai::Message::user_text(
                "Say exactly: hello from Anthropic",
            )],
            tools: vec![],
        };
        let req = StreamRequest {
            model: Model {
                id: "claude-3-5-haiku-20241022".into(),
                provider: "anthropic".into(),
                context_window: 200000,
                max_tokens: 100,
                supports_thinking: false,
                supports_images: false,
            },
            context: ctx,
            options: StreamOptions {
                max_tokens: 100,
                ..StreamOptions::default()
            },
        };
        let msg = collect_result(provider.stream(req).await)
            .await
            .expect("live response");
        let text: String = msg
            .content
            .iter()
            .filter_map(|c| match c {
                Content::Text { text, .. } => Some(text.as_str()),
                _ => None,
            })
            .collect();
        assert!(!text.is_empty(), "expected non-empty response");
        assert!(
            matches!(msg.stop_reason, Some(StopReason::EndTurn)),
            "stop_reason: {:?}",
            msg.stop_reason
        );
    }
}
