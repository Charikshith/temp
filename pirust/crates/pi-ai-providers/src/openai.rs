//! OpenAI Chat Completions provider.
//!
//! Port of `packages/ai/src/providers/openai-completions.ts`.
//! Wire field names verified against node_modules/openai/resources/chat/completions.d.ts.

use async_trait::async_trait;
use futures::StreamExt;
use pi_ai::{
    AssistantMessage, AssistantMessageEvent, Content, EventStream, LlmProvider, StopReason,
    StreamRequest, ToolCall, Usage,
};
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::sync::mpsc;

use crate::sse::{is_done_sentinel, parse_data_line, SseBytesReader};
use crate::transform::{build_openai_messages, build_openai_tools};

// ---------------------------------------------------------------------------
// Wire shapes for OpenAI Chat Completions SSE chunks
// (Field names from openai/resources/chat/completions.d.ts)
// ---------------------------------------------------------------------------

/// A single `data: ` payload from the OpenAI streaming response.
/// Each chunk can carry zero or more choices; the final chunk carries `usage`.
#[derive(Debug, Clone, Deserialize)]
pub(crate) struct ChatCompletionChunk {
    #[allow(dead_code)]
    pub id: Option<String>,
    pub choices: Option<Vec<ChunkChoice>>,
    pub usage: Option<ChunkUsage>,
}

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct ChunkChoice {
    pub delta: Option<ChunkDelta>,
    pub finish_reason: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct ChunkDelta {
    pub content: Option<String>,
    pub tool_calls: Option<Vec<ToolCallDelta>>,
    /// Some reasoning-capable providers (e.g. o1) emit reasoning here.
    pub reasoning_content: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct ToolCallDelta {
    pub index: Option<usize>,
    pub id: Option<String>,
    pub function: Option<FunctionDelta>,
}

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct FunctionDelta {
    pub name: Option<String>,
    pub arguments: Option<String>,
}

/// Usage reported in the final chunk (when `stream_options.include_usage=true`).
#[derive(Debug, Clone, Deserialize)]
pub(crate) struct ChunkUsage {
    pub prompt_tokens: Option<u64>,
    pub completion_tokens: Option<u64>,
    pub prompt_tokens_details: Option<PromptTokensDetails>,
}

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct PromptTokensDetails {
    pub cached_tokens: Option<u64>,
    /// OpenAI does not document/emit this, but OpenRouter-compatible providers
    /// report cache-write (creation) tokens here as a separate count.
    pub cache_write_tokens: Option<u64>,
}

// ---------------------------------------------------------------------------
// Block accumulator
// ---------------------------------------------------------------------------

/// Accumulated state for one streaming content block.
#[derive(Debug)]
pub(crate) enum BlockAcc {
    Text {
        text: String,
    },
    Thinking {
        thinking: String,
    },
    ToolCall {
        id: String,
        name: String,
        partial_args: String,
        #[allow(dead_code)]
        stream_index: Option<usize>,
    },
}

fn parse_streaming_json(raw: &str) -> Value {
    if raw.trim().is_empty() {
        return json!({});
    }
    serde_json::from_str(raw).unwrap_or_else(|_| json!({}))
}

fn parse_chunk_usage(u: &ChunkUsage) -> Usage {
    let prompt = u.prompt_tokens.unwrap_or(0);
    let cache_read = u
        .prompt_tokens_details
        .as_ref()
        .and_then(|d| d.cached_tokens)
        .unwrap_or(0);
    let cache_write = u
        .prompt_tokens_details
        .as_ref()
        .and_then(|d| d.cache_write_tokens)
        .unwrap_or(0);
    let output = u.completion_tokens.unwrap_or(0);
    // Mirrors parseChunkUsage in openai-completions.ts:
    //   input = max(0, prompt - cacheRead - cacheWrite)
    // cached_tokens is cache-read (hits); cache_write_tokens is a separate
    // creation count reported by OpenRouter-compatible providers. Both are
    // subtracted (saturating) so spec-compliant providers aren't under-reported.
    let input = prompt
        .saturating_sub(cache_read)
        .saturating_sub(cache_write);
    Usage {
        input,
        output,
        cache_read,
        cache_write,
    }
}

/// Map OpenAI `finish_reason` to our `StopReason`.
/// Port of `mapStopReason` in openai-completions.ts.
pub(crate) fn map_stop_reason(reason: &str) -> StopReason {
    match reason {
        "stop" | "end" => StopReason::EndTurn,
        "length" => StopReason::MaxTokens,
        "tool_calls" | "function_call" => StopReason::ToolUse,
        _ => StopReason::Error,
    }
}

// ---------------------------------------------------------------------------
// Request body builder
// ---------------------------------------------------------------------------

/// Build the full OpenAI Chat Completions streaming request JSON body.
pub(crate) fn build_request_body(request: &StreamRequest) -> Value {
    let messages = build_openai_messages(&request.context);
    let tools = build_openai_tools(&request.context.tools);

    let mut body = json!({
        "model": request.model.id,
        "messages": messages,
        "stream": true,
        "stream_options": { "include_usage": true },
    });

    if !tools.is_empty() {
        body["tools"] = json!(tools);
    }

    if let Some(temp) = request.options.temperature {
        body["temperature"] = json!(temp);
    }

    if request.options.max_tokens > 0 {
        body["max_completion_tokens"] = json!(request.options.max_tokens);
    }

    body
}

// ---------------------------------------------------------------------------
// Pure chunk dispatcher (testable without HTTP)
// ---------------------------------------------------------------------------

/// Mutable streaming state passed through the chunk dispatcher.
pub(crate) struct OpenAiStreamState {
    pub blocks: Vec<BlockAcc>,
    pub text_block_idx: Option<usize>,
    pub tool_blocks_by_stream_idx: std::collections::HashMap<usize, usize>,
    pub usage: Usage,
    pub stop_reason: StopReason,
    pub has_finish_reason: bool,
}

impl OpenAiStreamState {
    pub fn new() -> Self {
        OpenAiStreamState {
            blocks: Vec::new(),
            text_block_idx: None,
            tool_blocks_by_stream_idx: std::collections::HashMap::new(),
            usage: Usage::default(),
            stop_reason: StopReason::EndTurn,
            has_finish_reason: false,
        }
    }
}

/// Process one deserialized `ChatCompletionChunk`, updating accumulator state
/// and sending mapped events through `tx`.
pub(crate) fn dispatch_openai_chunk(
    chunk: &ChatCompletionChunk,
    state: &mut OpenAiStreamState,
    tx: &mpsc::UnboundedSender<AssistantMessageEvent>,
) {
    let blocks = &mut state.blocks;
    let text_block_idx = &mut state.text_block_idx;
    let tool_blocks_by_stream_idx = &mut state.tool_blocks_by_stream_idx;
    let usage = &mut state.usage;
    let stop_reason = &mut state.stop_reason;
    let has_finish_reason = &mut state.has_finish_reason;
    // Usage in the trailing chunk (stream_options.include_usage=true).
    if let Some(u) = &chunk.usage {
        *usage = parse_chunk_usage(u);
    }

    let Some(choices) = &chunk.choices else {
        return;
    };
    let Some(choice) = choices.first() else {
        return;
    };

    if let Some(fr) = &choice.finish_reason {
        *stop_reason = map_stop_reason(fr.as_str());
        *has_finish_reason = true;
    }

    let Some(delta) = &choice.delta else {
        return;
    };

    // --- text content ---
    if let Some(text_frag) = &delta.content {
        if !text_frag.is_empty() {
            let idx = match *text_block_idx {
                Some(i) => i,
                None => {
                    let i = blocks.len();
                    blocks.push(BlockAcc::Text {
                        text: String::new(),
                    });
                    *text_block_idx = Some(i);
                    let _ = tx.send(AssistantMessageEvent::TextStart { index: i });
                    i
                }
            };
            if let BlockAcc::Text { text } = &mut blocks[idx] {
                text.push_str(text_frag);
            }
            let _ = tx.send(AssistantMessageEvent::TextDelta {
                index: idx,
                delta: text_frag.clone(),
            });
        }
    }

    // --- reasoning / thinking content ---
    if let Some(thinking_frag) = &delta.reasoning_content {
        if !thinking_frag.is_empty() {
            // Find or create a thinking block. We reuse index 0 if it's a
            // Thinking block; otherwise create one at the end.
            let thinking_idx = blocks
                .iter()
                .position(|b| matches!(b, BlockAcc::Thinking { .. }));
            let idx = match thinking_idx {
                Some(i) => i,
                None => {
                    let i = blocks.len();
                    blocks.push(BlockAcc::Thinking {
                        thinking: String::new(),
                    });
                    let _ = tx.send(AssistantMessageEvent::ThinkingStart { index: i });
                    i
                }
            };
            if let BlockAcc::Thinking { thinking } = &mut blocks[idx] {
                thinking.push_str(thinking_frag);
            }
            let _ = tx.send(AssistantMessageEvent::ThinkingDelta {
                index: idx,
                delta: thinking_frag.clone(),
            });
        }
    }

    // --- tool calls ---
    if let Some(tool_calls) = &delta.tool_calls {
        for tc in tool_calls {
            let stream_idx = tc.index.unwrap_or(0);
            let block_idx = if let Some(&i) = tool_blocks_by_stream_idx.get(&stream_idx) {
                i
            } else {
                let i = blocks.len();
                blocks.push(BlockAcc::ToolCall {
                    id: tc.id.clone().unwrap_or_default(),
                    name: tc
                        .function
                        .as_ref()
                        .and_then(|f| f.name.clone())
                        .unwrap_or_default(),
                    partial_args: String::new(),
                    stream_index: Some(stream_idx),
                });
                tool_blocks_by_stream_idx.insert(stream_idx, i);
                let id = tc.id.clone().unwrap_or_default();
                let name = tc
                    .function
                    .as_ref()
                    .and_then(|f| f.name.clone())
                    .unwrap_or_default();
                let _ = tx.send(AssistantMessageEvent::ToolCallStart { index: i, id, name });
                i
            };

            let BlockAcc::ToolCall {
                id,
                name,
                partial_args,
                ..
            } = &mut blocks[block_idx]
            else {
                continue;
            };

            // Fill in id/name if they arrive in later deltas.
            if let Some(tc_id) = &tc.id {
                if id.is_empty() {
                    *id = tc_id.clone();
                }
            }
            if let Some(f) = &tc.function {
                if let Some(n) = &f.name {
                    if name.is_empty() {
                        *name = n.clone();
                    }
                }
                if let Some(args_frag) = &f.arguments {
                    partial_args.push_str(args_frag);
                    let _ = tx.send(AssistantMessageEvent::ToolCallDelta {
                        index: block_idx,
                        args_delta: args_frag.clone(),
                    });
                }
            }
        }
    }
}

/// Finalize all accumulated blocks (emit end events + parse tool args).
fn finalize_blocks(
    blocks: &mut [BlockAcc],
    tx: &mpsc::UnboundedSender<AssistantMessageEvent>,
) -> Vec<Content> {
    let mut content = Vec::new();
    for (i, b) in blocks.iter_mut().enumerate() {
        match b {
            BlockAcc::Text { text } => {
                let _ = tx.send(AssistantMessageEvent::TextEnd { index: i });
                content.push(Content::Text {
                    text: text.clone(),
                    text_signature: None,
                });
            }
            BlockAcc::Thinking { thinking } => {
                let _ = tx.send(AssistantMessageEvent::ThinkingEnd { index: i });
                content.push(Content::Thinking {
                    thinking: thinking.clone(),
                    thinking_signature: None,
                    redacted: false,
                });
            }
            BlockAcc::ToolCall {
                id,
                name,
                partial_args,
                ..
            } => {
                let arguments = parse_streaming_json(partial_args);
                let _ = tx.send(AssistantMessageEvent::ToolCallEnd { index: i });
                content.push(Content::ToolCall(ToolCall {
                    id: id.clone(),
                    name: name.clone(),
                    arguments,
                    thought_signature: None,
                }));
            }
        }
    }
    content
}

// ---------------------------------------------------------------------------
// Provider
// ---------------------------------------------------------------------------

/// OpenAI Chat Completions `LlmProvider`.
///
/// Reads `OPENAI_API_KEY` from env when `api_key` is not provided.
/// `base_url` defaults to `https://api.openai.com`.
#[derive(Debug, Clone)]
pub struct OpenAiProvider {
    pub api_key: String,
    pub base_url: String,
}

impl OpenAiProvider {
    pub fn from_env() -> Self {
        let api_key = std::env::var("OPENAI_API_KEY").expect("OPENAI_API_KEY not set");
        OpenAiProvider {
            api_key,
            base_url: "https://api.openai.com".into(),
        }
    }

    pub fn new(api_key: impl Into<String>) -> Self {
        OpenAiProvider {
            api_key: api_key.into(),
            base_url: "https://api.openai.com".into(),
        }
    }

    pub fn with_base_url(api_key: impl Into<String>, base_url: impl Into<String>) -> Self {
        OpenAiProvider {
            api_key: api_key.into(),
            base_url: base_url.into(),
        }
    }
}

#[async_trait]
impl LlmProvider for OpenAiProvider {
    async fn stream(&self, request: StreamRequest) -> EventStream {
        let (tx, rx) = mpsc::unbounded_channel::<AssistantMessageEvent>();
        let api_key = self.api_key.clone();
        let base_url = self.base_url.clone();

        tokio::spawn(async move {
            if let Err(msg) = run_openai_stream(base_url, api_key, request, &tx).await {
                let _ = tx.send(AssistantMessageEvent::Error { message: msg });
            }
        });

        Box::pin(tokio_stream::wrappers::UnboundedReceiverStream::new(rx))
    }
}

async fn run_openai_stream(
    base_url: String,
    api_key: String,
    request: StreamRequest,
    tx: &mpsc::UnboundedSender<AssistantMessageEvent>,
) -> Result<(), String> {
    let body = build_request_body(&request);
    let body_json = serde_json::to_vec(&body).map_err(|e| format!("serialize: {e}"))?;
    let url = format!("{}/v1/chat/completions", base_url.trim_end_matches('/'));

    let client = reqwest::Client::new();
    let response = client
        .post(&url)
        .header("Authorization", format!("Bearer {api_key}"))
        .header("content-type", "application/json")
        .header("accept", "text/event-stream")
        .body(body_json)
        .send()
        .await
        .map_err(|e| format!("OpenAI HTTP error: {e}"))?;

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
            Some(d) => format!("OpenAI error: {d}"),
            None => format!("OpenAI error: HTTP {status}"),
        });
    }

    let mut state = OpenAiStreamState::new();
    let mut done_sentinel_seen = false;

    let mut byte_stream = response.bytes_stream();
    let mut reader = SseBytesReader::new();

    let mut handle_line = |line: &str| -> Result<(), String> {
        if is_done_sentinel(line) {
            done_sentinel_seen = true;
            return Ok(());
        }
        let Some(payload) = parse_data_line(line) else {
            return Ok(());
        };
        let chunk: ChatCompletionChunk = serde_json::from_str(payload)
            .map_err(|e| format!("OpenAI SSE parse error: {e}; raw={payload}"))?;
        dispatch_openai_chunk(&chunk, &mut state, tx);
        Ok(())
    };

    while let Some(chunk) = byte_stream.next().await {
        let chunk = chunk.map_err(|e| format!("OpenAI stream read: {e}"))?;
        let lines = reader.feed(&chunk);
        for line in lines {
            handle_line(&line)?;
        }
    }
    if let Some(line) = reader.flush() {
        handle_line(&line)?;
    }

    if !state.has_finish_reason && !done_sentinel_seen {
        return Err("OpenAI stream ended without finish_reason".into());
    }

    let content = finalize_blocks(&mut state.blocks, tx);
    let message = AssistantMessage {
        content,
        model: None,
        provider: Some("openai".into()),
        usage: state.usage,
        stop_reason: Some(state.stop_reason),
        timestamp: None,
    };
    let _ = tx.send(AssistantMessageEvent::Done { message });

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
            id: "gpt-4o".into(),
            provider: "openai".into(),
            context_window: 128000,
            max_tokens: 16384,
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
            system: Some("Be helpful.".into()),
            messages: vec![Message::User(UserMessage {
                content: vec![Content::text("hello")],
                timestamp: None,
            })],
            tools: vec![],
        };
        let body = build_request_body(&request(ctx));
        assert_eq!(body["model"], "gpt-4o");
        assert_eq!(body["stream"], true);
        assert_eq!(body["stream_options"]["include_usage"], true);
        let msgs = body["messages"].as_array().unwrap();
        assert_eq!(msgs[0]["role"], "system");
        assert_eq!(msgs[1]["role"], "user");
    }

    #[test]
    fn request_body_with_tools() {
        use pi_ai::{Context, ToolSchema};
        let ctx = Context {
            system: None,
            messages: vec![],
            tools: vec![ToolSchema {
                name: "search".into(),
                description: "Search the web".into(),
                parameters: json!({"type": "object", "properties": {"q": {"type": "string"}}}),
            }],
        };
        let body = build_request_body(&request(ctx));
        let tools = body["tools"].as_array().unwrap();
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0]["type"], "function");
        assert_eq!(tools[0]["function"]["name"], "search");
    }

    // --- stop reason mapping ---

    #[test]
    fn stop_reason_mapping() {
        assert_eq!(map_stop_reason("stop"), StopReason::EndTurn);
        assert_eq!(map_stop_reason("length"), StopReason::MaxTokens);
        assert_eq!(map_stop_reason("tool_calls"), StopReason::ToolUse);
        assert_eq!(map_stop_reason("function_call"), StopReason::ToolUse);
        assert_eq!(map_stop_reason("content_filter"), StopReason::Error);
    }

    // --- pure SSE chunk dispatch ---

    fn drive_chunks(
        chunks_json: &[&str],
    ) -> (Vec<AssistantMessageEvent>, Option<AssistantMessage>) {
        let (tx, mut rx) = mpsc::unbounded_channel::<AssistantMessageEvent>();
        let mut state = OpenAiStreamState::new();

        for raw in chunks_json {
            let chunk: ChatCompletionChunk = serde_json::from_str(raw).unwrap();
            dispatch_openai_chunk(&chunk, &mut state, &tx);
        }

        // Finalize
        let content = finalize_blocks(&mut state.blocks, &tx);
        let message = AssistantMessage {
            content,
            model: None,
            provider: Some("openai".into()),
            usage: state.usage,
            stop_reason: Some(state.stop_reason),
            timestamp: None,
        };
        let _ = tx.send(AssistantMessageEvent::Done { message });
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
        // Matches real OpenAI streaming wire format
        let chunks: &[&str] = &[
            r#"{"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,"model":"gpt-4o","choices":[{"index":0,"delta":{"role":"assistant","content":""},"logprobs":null,"finish_reason":null}]}"#,
            r#"{"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,"model":"gpt-4o","choices":[{"index":0,"delta":{"content":"Hello"},"logprobs":null,"finish_reason":null}]}"#,
            r#"{"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,"model":"gpt-4o","choices":[{"index":0,"delta":{"content":", world"},"logprobs":null,"finish_reason":null}]}"#,
            r#"{"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,"model":"gpt-4o","choices":[{"index":0,"delta":{},"logprobs":null,"finish_reason":"stop"}]}"#,
            r#"{"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,"model":"gpt-4o","choices":[],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}}"#,
        ];

        let (events, done_msg) = drive_chunks(chunks);
        let kinds: Vec<&str> = events
            .iter()
            .map(|e| match e {
                AssistantMessageEvent::TextStart { .. } => "text_start",
                AssistantMessageEvent::TextDelta { .. } => "text_delta",
                AssistantMessageEvent::TextEnd { .. } => "text_end",
                AssistantMessageEvent::Done { .. } => "done",
                _ => "other",
            })
            .collect();
        assert_eq!(
            kinds,
            vec!["text_start", "text_delta", "text_delta", "text_end", "done"]
        );

        let msg = done_msg.unwrap();
        assert_eq!(msg.stop_reason, Some(StopReason::EndTurn));
        assert_eq!(msg.usage.input, 10);
        assert_eq!(msg.usage.output, 5);
        match &msg.content[0] {
            Content::Text { text, .. } => assert_eq!(text, "Hello, world"),
            other => panic!("expected text, got {other:?}"),
        }
    }

    #[test]
    fn canned_tool_call_stream_assembles_args_and_done() {
        // OpenAI streams tool call arguments in fragments across multiple chunks.
        let chunks: &[&str] = &[
            r#"{"id":"chatcmpl-2","choices":[{"index":0,"delta":{"role":"assistant","content":null,"tool_calls":[{"index":0,"id":"call_abc","type":"function","function":{"name":"search","arguments":""}}]},"finish_reason":null}]}"#,
            r#"{"id":"chatcmpl-2","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"q\":"}}]},"finish_reason":null}]}"#,
            r#"{"id":"chatcmpl-2","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"rust\"}"}}]},"finish_reason":null}]}"#,
            r#"{"id":"chatcmpl-2","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}"#,
            r#"{"id":"chatcmpl-2","choices":[],"usage":{"prompt_tokens":30,"completion_tokens":15}}"#,
        ];

        let (_events, done_msg) = drive_chunks(chunks);
        let msg = done_msg.unwrap();
        assert_eq!(msg.stop_reason, Some(StopReason::ToolUse));
        assert_eq!(msg.content.len(), 1);
        match &msg.content[0] {
            Content::ToolCall(tc) => {
                assert_eq!(tc.id, "call_abc");
                assert_eq!(tc.name, "search");
                assert_eq!(tc.arguments["q"], "rust");
            }
            other => panic!("expected tool call, got {other:?}"),
        }
    }

    #[test]
    fn usage_cache_read_from_prompt_tokens_details() {
        let usage = ChunkUsage {
            prompt_tokens: Some(100),
            completion_tokens: Some(20),
            prompt_tokens_details: Some(PromptTokensDetails {
                cached_tokens: Some(40),
                cache_write_tokens: None,
            }),
        };
        let u = parse_chunk_usage(&usage);
        // input = 100 - 40 = 60, output = 20, cache_read = 40
        assert_eq!(u.input, 60);
        assert_eq!(u.output, 20);
        assert_eq!(u.cache_read, 40);
    }

    #[test]
    fn usage_subtracts_both_cache_read_and_cache_write_from_input() {
        // Mirrors parseChunkUsage in openai-completions.ts:
        // input = max(0, prompt - cacheRead - cacheWrite), and cacheWrite is reported.
        let usage = ChunkUsage {
            prompt_tokens: Some(100),
            completion_tokens: Some(20),
            prompt_tokens_details: Some(PromptTokensDetails {
                cached_tokens: Some(40),
                cache_write_tokens: Some(25),
            }),
        };
        let u = parse_chunk_usage(&usage);
        // input = 100 - 40 - 25 = 35
        assert_eq!(u.input, 35);
        assert_eq!(u.output, 20);
        assert_eq!(u.cache_read, 40);
        assert_eq!(u.cache_write, 25);
    }

    #[test]
    fn partial_tool_args_default_to_empty_object() {
        let chunks: &[&str] = &[
            r#"{"id":"x","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"c1","type":"function","function":{"name":"do","arguments":""}}]},"finish_reason":null}]}"#,
            r#"{"id":"x","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"incomplete\":"}}]},"finish_reason":null}]}"#,
            r#"{"id":"x","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}"#,
        ];
        let (_events, done_msg) = drive_chunks(chunks);
        let msg = done_msg.unwrap();
        match &msg.content[0] {
            Content::ToolCall(tc) => assert_eq!(tc.arguments, json!({})),
            other => panic!("expected tool call, got {other:?}"),
        }
    }

    // --- mock HTTP server round-trips ---

    async fn spawn_mock_openai_server(body: Vec<u8>) -> String {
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

    fn canned_openai_text_sse() -> Vec<u8> {
        concat!(
            "data: {\"id\":\"chatcmpl-1\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\"},\"finish_reason\":null}]}\n\n",
            "data: {\"id\":\"chatcmpl-1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hello\"},\"finish_reason\":null}]}\n\n",
            "data: {\"id\":\"chatcmpl-1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\" world\"},\"finish_reason\":null}]}\n\n",
            "data: {\"id\":\"chatcmpl-1\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
            "data: {\"id\":\"chatcmpl-1\",\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":5}}\n\n",
            "data: [DONE]\n\n",
        ).as_bytes().to_vec()
    }

    #[tokio::test]
    async fn mock_server_round_trip_text_only() {
        let base_url = spawn_mock_openai_server(canned_openai_text_sse()).await;
        let provider = OpenAiProvider::with_base_url("test-key", base_url);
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
    async fn mock_server_round_trip_tool_call() {
        let sse = concat!(
            "data: {\"id\":\"c\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"read\",\"arguments\":\"\"}}]},\"finish_reason\":null}]}\n\n",
            "data: {\"id\":\"c\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"{\\\"path\\\":\\\"a.txt\\\"}\"}}]},\"finish_reason\":null}]}\n\n",
            "data: {\"id\":\"c\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n",
            "data: {\"id\":\"c\",\"choices\":[],\"usage\":{\"prompt_tokens\":20,\"completion_tokens\":10}}\n\n",
            "data: [DONE]\n\n",
        ).as_bytes().to_vec();

        let base_url = spawn_mock_openai_server(sse).await;
        let provider = OpenAiProvider::with_base_url("k", base_url);
        let ctx = Context {
            system: None,
            messages: vec![pi_ai::Message::user_text("read")],
            tools: vec![],
        };
        let msg = collect_result(provider.stream(request(ctx)).await)
            .await
            .unwrap();
        assert_eq!(msg.stop_reason, Some(StopReason::ToolUse));
        match &msg.content[0] {
            Content::ToolCall(tc) => {
                assert_eq!(tc.id, "call_1");
                assert_eq!(tc.name, "read");
                assert_eq!(tc.arguments["path"], "a.txt");
            }
            other => panic!("expected tool call, got {other:?}"),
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
            let body = r#"{"error":{"message":"invalid api key","type":"invalid_request_error"}}"#;
            let resp = format!(
                "HTTP/1.1 401 Unauthorized\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            socket.write_all(resp.as_bytes()).await.unwrap();
            socket.flush().await.unwrap();
        });

        let provider = OpenAiProvider::with_base_url("bad-key", format!("http://{addr}"));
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
                assert!(
                    m.contains("invalid api key") || m.contains("401"),
                    "msg: {m}"
                );
            }
            other => panic!("expected Request error, got {other:?}"),
        }
    }

    /// Live smoke test — only runs when OPENAI_API_KEY is set.
    #[tokio::test]
    #[ignore]
    async fn live_smoke_test() {
        let provider = OpenAiProvider::from_env();
        let ctx = Context {
            system: Some("You are a test assistant.".into()),
            messages: vec![pi_ai::Message::user_text("Say exactly: hello from OpenAI")],
            tools: vec![],
        };
        let req = StreamRequest {
            model: Model {
                id: "gpt-4o-mini".into(),
                provider: "openai".into(),
                context_window: 128000,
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
