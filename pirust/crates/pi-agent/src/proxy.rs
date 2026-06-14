//! Proxy transport: an `LlmProvider` that routes LLM calls through a server.
//!
//! Port of pi's `streamProxy` (`packages/agent/src/proxy.ts`). The proxy server
//! owns auth/provider access and streams back *bandwidth-stripped* events (the
//! `partial` field is removed from every delta). The client reconstructs the
//! `AssistantMessage` from those deltas, mirroring the Phase-1 `MessageAccumulator`.
//!
//! Two halves:
//! 1. A **pure**, fully-tested event mapper: [`ProxyEvent`] (serde) + a
//!    [`ProxyReconstructor`] accumulator + [`process_proxy_event`], which maps
//!    proxy events to our [`pi_ai::AssistantMessageEvent`]s and builds the final
//!    message for the terminal `Done`.
//! 2. A thin [`ProxyProvider`] implementing [`pi_ai::LlmProvider`] that does the
//!    HTTP POST + SSE read and drives the mapper.

use pi_ai::{AssistantMessage, AssistantMessageEvent, Content, StopReason, ToolCall, Usage};
use serde::{Deserialize, Serialize};

// ---------------------------------------------------------------------------
// Wire types
// ---------------------------------------------------------------------------

/// A proxy event off the SSE wire.
///
/// Matches the JSON shape the proxy server emits (proxy.ts:36–57): the `type`
/// tag is `snake_case` and the fields are `camelCase` (`contentIndex`,
/// `toolName`, `errorMessage`). These are bandwidth-stripped: deltas carry no
/// reconstructed `partial` message — the client rebuilds it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ProxyEvent {
    Start,
    #[serde(rename_all = "camelCase")]
    TextStart {
        content_index: usize,
    },
    #[serde(rename_all = "camelCase")]
    TextDelta {
        content_index: usize,
        delta: String,
    },
    #[serde(rename_all = "camelCase")]
    TextEnd {
        content_index: usize,
        #[serde(skip_serializing_if = "Option::is_none", default)]
        content_signature: Option<String>,
    },
    #[serde(rename_all = "camelCase")]
    ThinkingStart {
        content_index: usize,
    },
    #[serde(rename_all = "camelCase")]
    ThinkingDelta {
        content_index: usize,
        delta: String,
    },
    #[serde(rename_all = "camelCase")]
    ThinkingEnd {
        content_index: usize,
        #[serde(skip_serializing_if = "Option::is_none", default)]
        content_signature: Option<String>,
    },
    #[serde(rename_all = "camelCase")]
    ToolcallStart {
        content_index: usize,
        id: String,
        tool_name: String,
    },
    #[serde(rename_all = "camelCase")]
    ToolcallDelta {
        content_index: usize,
        delta: String,
    },
    #[serde(rename_all = "camelCase")]
    ToolcallEnd {
        content_index: usize,
    },
    #[serde(rename_all = "camelCase")]
    Done {
        reason: ProxyStopReason,
        usage: Usage,
    },
    #[serde(rename_all = "camelCase")]
    Error {
        reason: ProxyErrorReason,
        #[serde(skip_serializing_if = "Option::is_none", default)]
        error_message: Option<String>,
        usage: Usage,
    },
}

/// The subset of stop reasons a successful proxy `done` event can carry
/// (proxy.ts:49 — `Extract<StopReason, "stop" | "length" | "toolUse">`).
///
/// Note pi's wire value for the normal stop is `"stop"`, which we map to our
/// `StopReason::EndTurn`; `"length"` maps to `MaxTokens`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum ProxyStopReason {
    Stop,
    Length,
    ToolUse,
}

impl From<ProxyStopReason> for StopReason {
    fn from(r: ProxyStopReason) -> Self {
        match r {
            ProxyStopReason::Stop => StopReason::EndTurn,
            ProxyStopReason::Length => StopReason::MaxTokens,
            ProxyStopReason::ToolUse => StopReason::ToolUse,
        }
    }
}

/// The subset of stop reasons a proxy `error` event can carry
/// (proxy.ts:54 — `Extract<StopReason, "aborted" | "error">`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum ProxyErrorReason {
    Aborted,
    Error,
}

impl From<ProxyErrorReason> for StopReason {
    fn from(r: ProxyErrorReason) -> Self {
        match r {
            ProxyErrorReason::Aborted => StopReason::Aborted,
            ProxyErrorReason::Error => StopReason::Error,
        }
    }
}

// ---------------------------------------------------------------------------
// Reconstruction accumulator
// ---------------------------------------------------------------------------

/// One in-progress content block, indexed by `content_index`.
#[derive(Debug, Clone)]
enum Block {
    Text {
        text: String,
        signature: Option<String>,
    },
    Thinking {
        thinking: String,
        signature: Option<String>,
    },
    ToolCall {
        id: String,
        name: String,
        partial_json: String,
    },
}

/// Accumulates bandwidth-stripped proxy deltas into content blocks, by index.
///
/// Mirrors the Phase-1 [`crate::accumulator::MessageAccumulator`], but tracks the
/// extra per-block state the proxy port needs (text/thinking signatures, the raw
/// streaming-JSON buffer for tool-call args) so it can build the final message
/// content on `Done`.
#[derive(Debug, Default)]
pub struct ProxyReconstructor {
    blocks: Vec<Option<Block>>,
}

impl ProxyReconstructor {
    pub fn new() -> Self {
        ProxyReconstructor { blocks: Vec::new() }
    }

    /// Place `block` at `index`, growing the backing vec with `None` gaps as
    /// needed (proxy events index directly, like `partial.content[idx] = ...`).
    fn set_block(&mut self, index: usize, block: Block) {
        if index >= self.blocks.len() {
            self.blocks.resize(index + 1, None);
        }
        self.blocks[index] = Some(block);
    }

    /// Build the reconstructed content blocks, in index order. `None` gaps are
    /// skipped (they cannot occur with well-formed event streams).
    fn content(&self) -> Vec<Content> {
        self.blocks
            .iter()
            .filter_map(|b| b.as_ref())
            .map(|b| match b {
                Block::Text { text, signature } => Content::Text {
                    text: text.clone(),
                    text_signature: signature.clone(),
                },
                Block::Thinking {
                    thinking,
                    signature,
                } => Content::Thinking {
                    thinking: thinking.clone(),
                    thinking_signature: signature.clone(),
                    redacted: false,
                },
                Block::ToolCall {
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
}

/// Best-effort parse of a (possibly partial / empty) streaming-JSON tool-call
/// argument buffer. Port of pi's `parseStreamingJson(...) || {}`: a clean parse
/// returns the value, anything else (partial fragment, empty) defaults to `{}`.
fn parse_streaming_json(raw: &str) -> serde_json::Value {
    if raw.trim().is_empty() {
        return serde_json::json!({});
    }
    serde_json::from_str(raw).unwrap_or_else(|_| serde_json::json!({}))
}

// ---------------------------------------------------------------------------
// Pure event mapper
// ---------------------------------------------------------------------------

/// Process one proxy event, updating `acc`, and map it to our event shape.
///
/// Port of `processProxyEvent` (proxy.ts:238–367). The `content_index` field
/// becomes our `index`. On `Done` we emit `Done { message }` carrying the
/// reconstructed content + mapped `stop_reason` + `usage` (our events carry the
/// final message on `Done`, unlike pi's per-event `partial`). On `Error` we emit
/// `Error { message }` (the `error_message`, defaulting to the stringified reason).
///
/// Mismatched-content-type deltas (e.g. a `text_delta` for a non-text block) are
/// dropped (returns `None`) rather than panicking — the original throws, but a
/// dropped event is the safer transport behaviour.
pub fn process_proxy_event(
    event: &ProxyEvent,
    acc: &mut ProxyReconstructor,
) -> Option<AssistantMessageEvent> {
    match event {
        ProxyEvent::Start => Some(AssistantMessageEvent::Start),

        ProxyEvent::TextStart { content_index } => {
            acc.set_block(
                *content_index,
                Block::Text {
                    text: String::new(),
                    signature: None,
                },
            );
            Some(AssistantMessageEvent::TextStart {
                index: *content_index,
            })
        }

        ProxyEvent::TextDelta {
            content_index,
            delta,
        } => match acc.blocks.get_mut(*content_index) {
            Some(Some(Block::Text { text, .. })) => {
                text.push_str(delta);
                Some(AssistantMessageEvent::TextDelta {
                    index: *content_index,
                    delta: delta.clone(),
                })
            }
            _ => None,
        },

        ProxyEvent::TextEnd {
            content_index,
            content_signature,
        } => match acc.blocks.get_mut(*content_index) {
            Some(Some(Block::Text { signature, .. })) => {
                *signature = content_signature.clone();
                Some(AssistantMessageEvent::TextEnd {
                    index: *content_index,
                })
            }
            _ => None,
        },

        ProxyEvent::ThinkingStart { content_index } => {
            acc.set_block(
                *content_index,
                Block::Thinking {
                    thinking: String::new(),
                    signature: None,
                },
            );
            Some(AssistantMessageEvent::ThinkingStart {
                index: *content_index,
            })
        }

        ProxyEvent::ThinkingDelta {
            content_index,
            delta,
        } => match acc.blocks.get_mut(*content_index) {
            Some(Some(Block::Thinking { thinking, .. })) => {
                thinking.push_str(delta);
                Some(AssistantMessageEvent::ThinkingDelta {
                    index: *content_index,
                    delta: delta.clone(),
                })
            }
            _ => None,
        },

        ProxyEvent::ThinkingEnd {
            content_index,
            content_signature,
        } => match acc.blocks.get_mut(*content_index) {
            Some(Some(Block::Thinking { signature, .. })) => {
                *signature = content_signature.clone();
                Some(AssistantMessageEvent::ThinkingEnd {
                    index: *content_index,
                })
            }
            _ => None,
        },

        ProxyEvent::ToolcallStart {
            content_index,
            id,
            tool_name,
        } => {
            acc.set_block(
                *content_index,
                Block::ToolCall {
                    id: id.clone(),
                    name: tool_name.clone(),
                    partial_json: String::new(),
                },
            );
            Some(AssistantMessageEvent::ToolCallStart {
                index: *content_index,
                id: id.clone(),
                name: tool_name.clone(),
            })
        }

        ProxyEvent::ToolcallDelta {
            content_index,
            delta,
        } => match acc.blocks.get_mut(*content_index) {
            Some(Some(Block::ToolCall { partial_json, .. })) => {
                partial_json.push_str(delta);
                Some(AssistantMessageEvent::ToolCallDelta {
                    index: *content_index,
                    args_delta: delta.clone(),
                })
            }
            _ => None,
        },

        ProxyEvent::ToolcallEnd { content_index } => match acc.blocks.get(*content_index) {
            Some(Some(Block::ToolCall { .. })) => Some(AssistantMessageEvent::ToolCallEnd {
                index: *content_index,
            }),
            // proxy.ts returns undefined for a toolcall_end on a non-toolcall block.
            _ => None,
        },

        ProxyEvent::Done { reason, usage } => {
            let message = AssistantMessage {
                content: acc.content(),
                model: None,
                provider: None,
                usage: usage.clone(),
                stop_reason: Some((*reason).into()),
                timestamp: None,
            };
            Some(AssistantMessageEvent::Done { message })
        }

        ProxyEvent::Error {
            reason,
            error_message,
            ..
        } => {
            let message = error_message.clone().unwrap_or_else(|| {
                match reason {
                    ProxyErrorReason::Aborted => "aborted",
                    ProxyErrorReason::Error => "error",
                }
                .to_string()
            });
            Some(AssistantMessageEvent::Error { message })
        }
    }
}

// ---------------------------------------------------------------------------
// HTTP / SSE transport
// ---------------------------------------------------------------------------

use futures::StreamExt;
use pi_ai::{Context, EventStream, LlmProvider, Model, StreamOptions, StreamRequest};

/// The serializable subset of stream options the proxy server accepts.
///
/// Port of pi's `ProxySerializableStreamOptions` (proxy.ts:59–71). Our
/// [`StreamOptions`] is runtime-only and far smaller than pi's, so we send the
/// subset we model: `maxTokens` and `temperature`. `thinking_level` is mapped to
/// a `reasoning` string so the server can honor it. Fields are camelCase to match
/// the wire shape pi's server reads.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct ProxyRequestOptions {
    max_tokens: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning: Option<String>,
}

impl From<&StreamOptions> for ProxyRequestOptions {
    fn from(o: &StreamOptions) -> Self {
        let reasoning = match o.thinking_level {
            pi_ai::ThinkingLevel::Off => None,
            level => Some(
                serde_json::to_value(level)
                    .ok()
                    .and_then(|v| v.as_str().map(str::to_string))
                    .unwrap_or_default(),
            ),
        };
        ProxyRequestOptions {
            max_tokens: o.max_tokens,
            temperature: o.temperature,
            reasoning,
        }
    }
}

/// The JSON body POSTed to `{proxy_url}/api/stream` (proxy.ts:158–162).
#[derive(Debug, Clone, Serialize)]
struct ProxyRequestBody<'a> {
    model: &'a Model,
    context: &'a Context,
    options: ProxyRequestOptions,
}

/// An [`LlmProvider`] that routes LLM calls through a proxy server.
///
/// Port of pi's `streamProxy`. The server owns auth/provider access; this client
/// POSTs the request, reads the SSE response, reconstructs the message via
/// [`process_proxy_event`], and emits our [`AssistantMessageEvent`]s. Any HTTP /
/// parse / abort failure becomes a single terminal `Error` event.
#[derive(Debug, Clone)]
pub struct ProxyProvider {
    /// Proxy server base URL (e.g. `"https://genai.example.com"`). The provider
    /// POSTs to `{proxy_url}/api/stream`.
    pub proxy_url: String,
    /// Bearer token sent as `Authorization: Bearer {auth_token}`.
    pub auth_token: String,
}

impl ProxyProvider {
    pub fn new(proxy_url: impl Into<String>, auth_token: impl Into<String>) -> Self {
        ProxyProvider {
            proxy_url: proxy_url.into(),
            auth_token: auth_token.into(),
        }
    }
}

#[async_trait::async_trait]
impl LlmProvider for ProxyProvider {
    async fn stream(&self, request: StreamRequest) -> EventStream {
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<AssistantMessageEvent>();
        let url = format!("{}/api/stream", self.proxy_url);
        let auth = self.auth_token.clone();

        tokio::spawn(async move {
            // Port of streamProxy's async body: POST, read SSE, map events.
            // On any failure, emit a single terminal Error event (proxy.ts:214–224).
            if let Err(message) = run_proxy_stream(url, auth, request, &tx).await {
                let _ = tx.send(AssistantMessageEvent::Error { message });
            }
        });

        Box::pin(tokio_stream::wrappers::UnboundedReceiverStream::new(rx))
    }
}

/// Run the POST + SSE read loop, sending mapped events through `tx`.
/// Returns `Err(message)` if the transport itself failed (the caller emits the
/// terminal `Error` event). A proxy-level `error` event arrives as a normal
/// mapped `AssistantMessageEvent::Error` through `tx`, not via this `Err`.
async fn run_proxy_stream(
    url: String,
    auth_token: String,
    request: StreamRequest,
    tx: &tokio::sync::mpsc::UnboundedSender<AssistantMessageEvent>,
) -> Result<(), String> {
    let body = ProxyRequestBody {
        model: &request.model,
        context: &request.context,
        options: ProxyRequestOptions::from(&request.options),
    };
    let body_json = serde_json::to_vec(&body).map_err(|e| format!("serialize request: {e}"))?;

    let client = reqwest::Client::new();
    let response = client
        .post(&url)
        .header(
            reqwest::header::AUTHORIZATION,
            format!("Bearer {auth_token}"),
        )
        .header(reqwest::header::CONTENT_TYPE, "application/json")
        .body(body_json)
        .send()
        .await
        .map_err(|e| format!("Proxy error: {e}"))?;

    if !response.status().is_success() {
        // Mirror proxy.ts:166–177: try to surface a JSON `error` field, else status.
        let status = response.status();
        let text = response.text().await.unwrap_or_default();
        let detail = serde_json::from_str::<serde_json::Value>(&text)
            .ok()
            .and_then(|v| v.get("error").and_then(|e| e.as_str()).map(str::to_string));
        return Err(match detail {
            Some(d) => format!("Proxy error: {d}"),
            None => format!("Proxy error: {status}"),
        });
    }

    // Read the SSE body as a byte stream; buffer + split on the byte `b'\n'`,
    // parsing each `data: ` line. Keep the trailing partial line's bytes in the
    // buffer across chunk boundaries (proxy.ts:179–207).
    //
    // The buffer is `Vec<u8>` (not `String`) and we decode ONLY each complete,
    // newline-terminated line. Decoding per chunk with `from_utf8_lossy` would
    // corrupt a multi-byte UTF-8 character whose bytes straddle a chunk boundary
    // (the leading bytes become U+FFFD). Byte-level buffering guarantees a char
    // is decoded only once its full byte sequence has arrived — pi's streaming
    // `TextDecoder({stream:true})` equivalent.
    let mut acc = ProxyReconstructor::new();
    let mut byte_stream = response.bytes_stream();
    let mut buffer: Vec<u8> = Vec::new();

    while let Some(chunk) = byte_stream.next().await {
        let chunk = chunk.map_err(|e| format!("Proxy error: {e}"))?;
        buffer.extend_from_slice(&chunk);

        // Split off all complete lines, keeping the trailing partial bytes.
        while let Some(nl) = buffer.iter().position(|&b| b == b'\n') {
            let line_bytes: Vec<u8> = buffer.drain(..=nl).collect();
            // Decode the complete line; trim the trailing CR/LF.
            let line = String::from_utf8_lossy(&line_bytes);
            let line = line.trim_end_matches(['\r', '\n']);
            if let Some(payload) = parse_sse_data_line(line) {
                let proxy_event: ProxyEvent =
                    serde_json::from_str(payload).map_err(|e| format!("Proxy parse error: {e}"))?;
                if let Some(event) = process_proxy_event(&proxy_event, &mut acc) {
                    // Receiver dropped -> nothing more to do.
                    if tx.send(event).is_err() {
                        return Ok(());
                    }
                }
            }
        }
    }

    // Flush any final buffered line that lacked a trailing newline.
    let line = String::from_utf8_lossy(&buffer);
    let line = line.trim_end_matches(['\r', '\n']);
    if let Some(payload) = parse_sse_data_line(line) {
        let proxy_event: ProxyEvent =
            serde_json::from_str(payload).map_err(|e| format!("Proxy parse error: {e}"))?;
        if let Some(event) = process_proxy_event(&proxy_event, &mut acc) {
            let _ = tx.send(event);
        }
    }

    Ok(())
}

/// Extract the JSON payload of an SSE `data: ` line, or `None` for any other
/// line (comments, blanks, `event:` fields). Mirrors proxy.ts:196–198.
fn parse_sse_data_line(line: &str) -> Option<&str> {
    let payload = line.strip_prefix("data: ")?.trim();
    if payload.is_empty() {
        None
    } else {
        Some(payload)
    }
}

// ---------------------------------------------------------------------------
// Tests (pure mapper)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn map(event: ProxyEvent, acc: &mut ProxyReconstructor) -> Option<AssistantMessageEvent> {
        process_proxy_event(&event, acc)
    }

    #[test]
    fn canned_text_then_toolcall_then_done_sequence() {
        let mut acc = ProxyReconstructor::new();

        // start
        assert_eq!(
            map(ProxyEvent::Start, &mut acc),
            Some(AssistantMessageEvent::Start)
        );

        // text block at index 0
        assert_eq!(
            map(ProxyEvent::TextStart { content_index: 0 }, &mut acc),
            Some(AssistantMessageEvent::TextStart { index: 0 })
        );
        assert_eq!(
            map(
                ProxyEvent::TextDelta {
                    content_index: 0,
                    delta: "hello ".into(),
                },
                &mut acc
            ),
            Some(AssistantMessageEvent::TextDelta {
                index: 0,
                delta: "hello ".into(),
            })
        );
        assert_eq!(
            map(
                ProxyEvent::TextDelta {
                    content_index: 0,
                    delta: "world".into(),
                },
                &mut acc
            ),
            Some(AssistantMessageEvent::TextDelta {
                index: 0,
                delta: "world".into(),
            })
        );
        assert_eq!(
            map(
                ProxyEvent::TextEnd {
                    content_index: 0,
                    content_signature: Some("sig".into()),
                },
                &mut acc
            ),
            Some(AssistantMessageEvent::TextEnd { index: 0 })
        );

        // tool call at index 1, args streamed in fragments
        assert_eq!(
            map(
                ProxyEvent::ToolcallStart {
                    content_index: 1,
                    id: "c1".into(),
                    tool_name: "read".into(),
                },
                &mut acc
            ),
            Some(AssistantMessageEvent::ToolCallStart {
                index: 1,
                id: "c1".into(),
                name: "read".into(),
            })
        );
        assert_eq!(
            map(
                ProxyEvent::ToolcallDelta {
                    content_index: 1,
                    delta: "{\"path\":".into(),
                },
                &mut acc
            ),
            Some(AssistantMessageEvent::ToolCallDelta {
                index: 1,
                args_delta: "{\"path\":".into(),
            })
        );
        assert_eq!(
            map(
                ProxyEvent::ToolcallDelta {
                    content_index: 1,
                    delta: "\"a.txt\"}".into(),
                },
                &mut acc
            ),
            Some(AssistantMessageEvent::ToolCallDelta {
                index: 1,
                args_delta: "\"a.txt\"}".into(),
            })
        );
        assert_eq!(
            map(ProxyEvent::ToolcallEnd { content_index: 1 }, &mut acc),
            Some(AssistantMessageEvent::ToolCallEnd { index: 1 })
        );

        // done -> reconstructed message
        let done = map(
            ProxyEvent::Done {
                reason: ProxyStopReason::ToolUse,
                usage: Usage {
                    input: 10,
                    output: 5,
                    cache_read: 0,
                    cache_write: 0,
                },
            },
            &mut acc,
        )
        .expect("done event");

        match done {
            AssistantMessageEvent::Done { message } => {
                assert_eq!(message.stop_reason, Some(StopReason::ToolUse));
                assert_eq!(message.usage.input, 10);
                assert_eq!(message.usage.output, 5);
                // text block + tool call block
                assert_eq!(message.content.len(), 2);
                match &message.content[0] {
                    Content::Text {
                        text,
                        text_signature,
                    } => {
                        assert_eq!(text, "hello world");
                        assert_eq!(text_signature.as_deref(), Some("sig"));
                    }
                    other => panic!("expected text, got {other:?}"),
                }
                match &message.content[1] {
                    Content::ToolCall(tc) => {
                        assert_eq!(tc.id, "c1");
                        assert_eq!(tc.name, "read");
                        assert_eq!(tc.arguments, json!({ "path": "a.txt" }));
                    }
                    other => panic!("expected tool call, got {other:?}"),
                }
            }
            other => panic!("expected Done, got {other:?}"),
        }
    }

    #[test]
    fn thinking_block_reconstructs_with_signature() {
        let mut acc = ProxyReconstructor::new();
        map(ProxyEvent::Start, &mut acc);
        map(ProxyEvent::ThinkingStart { content_index: 0 }, &mut acc);
        map(
            ProxyEvent::ThinkingDelta {
                content_index: 0,
                delta: "let me think".into(),
            },
            &mut acc,
        );
        map(
            ProxyEvent::ThinkingEnd {
                content_index: 0,
                content_signature: Some("tsig".into()),
            },
            &mut acc,
        );
        let done = map(
            ProxyEvent::Done {
                reason: ProxyStopReason::Stop,
                usage: Usage::default(),
            },
            &mut acc,
        )
        .unwrap();
        match done {
            AssistantMessageEvent::Done { message } => {
                assert_eq!(message.stop_reason, Some(StopReason::EndTurn));
                match &message.content[0] {
                    Content::Thinking {
                        thinking,
                        thinking_signature,
                        redacted,
                    } => {
                        assert_eq!(thinking, "let me think");
                        assert_eq!(thinking_signature.as_deref(), Some("tsig"));
                        assert!(!redacted);
                    }
                    other => panic!("expected thinking, got {other:?}"),
                }
            }
            other => panic!("expected Done, got {other:?}"),
        }
    }

    #[test]
    fn error_sequence_emits_error_event() {
        let mut acc = ProxyReconstructor::new();
        map(ProxyEvent::Start, &mut acc);
        let err = map(
            ProxyEvent::Error {
                reason: ProxyErrorReason::Error,
                error_message: Some("upstream exploded".into()),
                usage: Usage::default(),
            },
            &mut acc,
        )
        .unwrap();
        assert_eq!(
            err,
            AssistantMessageEvent::Error {
                message: "upstream exploded".into(),
            }
        );
    }

    #[test]
    fn error_without_message_defaults_to_reason() {
        let mut acc = ProxyReconstructor::new();
        let err = map(
            ProxyEvent::Error {
                reason: ProxyErrorReason::Aborted,
                error_message: None,
                usage: Usage::default(),
            },
            &mut acc,
        )
        .unwrap();
        assert_eq!(
            err,
            AssistantMessageEvent::Error {
                message: "aborted".into(),
            }
        );
    }

    #[test]
    fn partial_tool_args_default_to_empty_object() {
        // A tool call whose streamed JSON never completes -> args default to {}.
        let mut acc = ProxyReconstructor::new();
        map(ProxyEvent::Start, &mut acc);
        map(
            ProxyEvent::ToolcallStart {
                content_index: 0,
                id: "c1".into(),
                tool_name: "do".into(),
            },
            &mut acc,
        );
        map(
            ProxyEvent::ToolcallDelta {
                content_index: 0,
                delta: "{\"partial\":".into(), // incomplete JSON
            },
            &mut acc,
        );
        let done = map(
            ProxyEvent::Done {
                reason: ProxyStopReason::ToolUse,
                usage: Usage::default(),
            },
            &mut acc,
        )
        .unwrap();
        match done {
            AssistantMessageEvent::Done { message } => match &message.content[0] {
                Content::ToolCall(tc) => assert_eq!(tc.arguments, json!({})),
                other => panic!("expected tool call, got {other:?}"),
            },
            other => panic!("expected Done, got {other:?}"),
        }
    }

    #[test]
    fn length_reason_maps_to_max_tokens() {
        let mut acc = ProxyReconstructor::new();
        let done = map(
            ProxyEvent::Done {
                reason: ProxyStopReason::Length,
                usage: Usage::default(),
            },
            &mut acc,
        )
        .unwrap();
        match done {
            AssistantMessageEvent::Done { message } => {
                assert_eq!(message.stop_reason, Some(StopReason::MaxTokens));
            }
            other => panic!("expected Done, got {other:?}"),
        }
    }

    #[test]
    fn mismatched_delta_is_dropped_not_panicking() {
        // A text_delta arriving for a tool-call block is dropped (None).
        let mut acc = ProxyReconstructor::new();
        map(
            ProxyEvent::ToolcallStart {
                content_index: 0,
                id: "c1".into(),
                tool_name: "do".into(),
            },
            &mut acc,
        );
        let mapped = map(
            ProxyEvent::TextDelta {
                content_index: 0,
                delta: "oops".into(),
            },
            &mut acc,
        );
        assert_eq!(mapped, None);
    }

    // --- serde round-trips (camelCase fields, snake_case type tags) ---

    #[test]
    fn text_delta_serde_round_trip_uses_camel_case() {
        let event = ProxyEvent::TextDelta {
            content_index: 3,
            delta: "hi".into(),
        };
        let value = serde_json::to_value(&event).unwrap();
        assert_eq!(value["type"], "text_delta");
        assert_eq!(value["contentIndex"], 3);
        assert_eq!(value["delta"], "hi");
        let back: ProxyEvent = serde_json::from_value(value).unwrap();
        assert_eq!(back, event);
    }

    #[test]
    fn toolcall_start_serde_uses_tool_name_camel_case() {
        let event = ProxyEvent::ToolcallStart {
            content_index: 1,
            id: "c1".into(),
            tool_name: "read".into(),
        };
        let value = serde_json::to_value(&event).unwrap();
        assert_eq!(value["type"], "toolcall_start");
        assert_eq!(value["contentIndex"], 1);
        assert_eq!(value["toolName"], "read");
        let back: ProxyEvent = serde_json::from_value(value).unwrap();
        assert_eq!(back, event);
    }

    #[test]
    fn error_event_serde_uses_error_message_camel_case() {
        let event = ProxyEvent::Error {
            reason: ProxyErrorReason::Error,
            error_message: Some("boom".into()),
            usage: Usage::default(),
        };
        let value = serde_json::to_value(&event).unwrap();
        assert_eq!(value["type"], "error");
        assert_eq!(value["reason"], "error");
        assert_eq!(value["errorMessage"], "boom");
        let back: ProxyEvent = serde_json::from_value(value).unwrap();
        assert_eq!(back, event);
    }

    #[test]
    fn done_event_serde_round_trip() {
        let event = ProxyEvent::Done {
            reason: ProxyStopReason::ToolUse,
            usage: Usage {
                input: 1,
                output: 2,
                cache_read: 3,
                cache_write: 4,
            },
        };
        let value = serde_json::to_value(&event).unwrap();
        assert_eq!(value["type"], "done");
        assert_eq!(value["reason"], "toolUse");
        let back: ProxyEvent = serde_json::from_value(value).unwrap();
        assert_eq!(back, event);
    }

    #[test]
    fn start_event_serde_round_trip() {
        let event = ProxyEvent::Start;
        let value = serde_json::to_value(&event).unwrap();
        assert_eq!(value, json!({ "type": "start" }));
        let back: ProxyEvent = serde_json::from_value(value).unwrap();
        assert_eq!(back, event);
    }

    #[test]
    fn parses_wire_data_with_camel_case_fields() {
        // The exact wire shape the proxy server emits.
        let raw = r#"{"type":"toolcall_start","contentIndex":2,"id":"x","toolName":"grep"}"#;
        let event: ProxyEvent = serde_json::from_str(raw).unwrap();
        assert_eq!(
            event,
            ProxyEvent::ToolcallStart {
                content_index: 2,
                id: "x".into(),
                tool_name: "grep".into(),
            }
        );
    }
}

// ---------------------------------------------------------------------------
// Tests (HTTP / SSE transport, hermetic mock server)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod transport_tests {
    use super::*;
    use pi_ai::{collect_result, Context, Model, StreamOptions, StreamRequest};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    // `TcpListener` for the hermetic mock SSE server requires tokio's "net"
    // feature (enabled in Cargo.toml for this test).
    use tokio::net::TcpListener;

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

    fn request() -> StreamRequest {
        StreamRequest {
            model: model(),
            context: Context::default(),
            options: StreamOptions::default(),
        }
    }

    /// Spawn a one-shot mock SSE server that, on the first connection, reads the
    /// HTTP request, captures the `Authorization` header, then writes the given
    /// raw response body (split across two writes to exercise chunk-boundary
    /// buffering). Returns the bound `host:port` and a channel that yields the
    /// observed `Authorization` header value.
    async fn spawn_mock_sse(
        first_write: &'static str,
        second_write: &'static str,
    ) -> (String, tokio::sync::oneshot::Receiver<String>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let (auth_tx, auth_rx) = tokio::sync::oneshot::channel::<String>();

        tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();

            // Read the request headers (up to the blank line). A small read is
            // enough for our tiny request bodies in test.
            let mut buf = vec![0u8; 4096];
            let n = socket.read(&mut buf).await.unwrap_or(0);
            let req = String::from_utf8_lossy(&buf[..n]).to_string();
            // Header names are case-insensitive (hyper lowercases them on the wire).
            let auth = req
                .lines()
                .find_map(|l| {
                    let (name, value) = l.split_once(':')?;
                    name.trim()
                        .eq_ignore_ascii_case("authorization")
                        .then(|| value.trim().to_string())
                })
                .unwrap_or_default();
            let _ = auth_tx.send(auth);

            // Status line + headers. No Content-Length: we close the connection
            // to signal end-of-body (the byte stream ends, flushing the buffer).
            let head =
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
            socket.write_all(head.as_bytes()).await.unwrap();
            socket.write_all(first_write.as_bytes()).await.unwrap();
            socket.flush().await.unwrap();
            // Second write completes a line that began in `first_write`,
            // exercising the cross-chunk buffer.
            socket.write_all(second_write.as_bytes()).await.unwrap();
            socket.flush().await.unwrap();
            // Drop the socket -> EOF -> client's byte stream ends.
        });

        (format!("http://{addr}"), auth_rx)
    }

    /// Like [`spawn_mock_sse`] but takes raw byte slices for the two writes, so a
    /// test can split a multi-byte UTF-8 character across the chunk boundary
    /// (impossible with `&str`, which cannot be sliced mid-codepoint).
    async fn spawn_mock_sse_bytes(first_write: Vec<u8>, second_write: Vec<u8>) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut buf = vec![0u8; 4096];
            let _ = socket.read(&mut buf).await;

            let head =
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
            socket.write_all(head.as_bytes()).await.unwrap();
            socket.write_all(&first_write).await.unwrap();
            socket.flush().await.unwrap();
            // Pause so the client's byte stream yields the first write as its own
            // chunk before the second arrives — otherwise the TCP stack coalesces
            // both writes into one chunk and the mid-codepoint split never reaches
            // the decoder.
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
            socket.write_all(&second_write).await.unwrap();
            socket.flush().await.unwrap();
        });

        format!("http://{addr}")
    }

    #[tokio::test]
    async fn mock_sse_round_trip_reconstructs_message() {
        // A full canned stream: start, a text block, a tool call, then done.
        // The `data: {"type":"text_delta"...` line is intentionally split across
        // the two writes to test buffering across chunk boundaries.
        let first = concat!(
            "data: {\"type\":\"start\"}\n",
            "data: {\"type\":\"text_start\",\"contentIndex\":0}\n",
            "data: {\"type\":\"text_delta\",\"contentIndex\":0,\"de",
        );
        let second = concat!(
            "lta\":\"hi there\"}\n",
            "data: {\"type\":\"text_end\",\"contentIndex\":0}\n",
            "data: {\"type\":\"toolcall_start\",\"contentIndex\":1,\"id\":\"c1\",\"toolName\":\"read\"}\n",
            "data: {\"type\":\"toolcall_delta\",\"contentIndex\":1,\"delta\":\"{\\\"path\\\":\\\"a.txt\\\"}\"}\n",
            "data: {\"type\":\"toolcall_end\",\"contentIndex\":1}\n",
            "data: {\"type\":\"done\",\"reason\":\"toolUse\",\"usage\":{\"input\":12,\"output\":3,\"cacheRead\":0,\"cacheWrite\":0}}\n",
        );

        let (base_url, auth_rx) = spawn_mock_sse(first, second).await;
        let provider = ProxyProvider::new(base_url, "secret-token");

        let stream = provider.stream(request()).await;
        let message = collect_result(stream).await.expect("a Done message");

        // Server saw our bearer token.
        let observed_auth = auth_rx.await.unwrap();
        assert_eq!(observed_auth, "Bearer secret-token");

        // Reconstructed content: text block + tool call with parsed args.
        assert_eq!(message.stop_reason, Some(StopReason::ToolUse));
        assert_eq!(message.usage.input, 12);
        assert_eq!(message.usage.output, 3);
        assert_eq!(message.content.len(), 2);
        match &message.content[0] {
            Content::Text { text, .. } => assert_eq!(text, "hi there"),
            other => panic!("expected text, got {other:?}"),
        }
        match &message.content[1] {
            Content::ToolCall(tc) => {
                assert_eq!(tc.id, "c1");
                assert_eq!(tc.name, "read");
                assert_eq!(tc.arguments, serde_json::json!({ "path": "a.txt" }));
            }
            other => panic!("expected tool call, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn mock_sse_collects_individual_events_in_order() {
        // Drive the raw event stream and assert the mapped event ordering.
        let first =
            "data: {\"type\":\"start\"}\ndata: {\"type\":\"text_start\",\"contentIndex\":0}\n";
        let second = concat!(
            "data: {\"type\":\"text_delta\",\"contentIndex\":0,\"delta\":\"yo\"}\n",
            "data: {\"type\":\"text_end\",\"contentIndex\":0}\n",
            "data: {\"type\":\"done\",\"reason\":\"stop\",\"usage\":{\"input\":1,\"output\":1,\"cacheRead\":0,\"cacheWrite\":0}}\n",
        );
        let (base_url, _auth) = spawn_mock_sse(first, second).await;
        let provider = ProxyProvider::new(base_url, "t");

        let mut stream = provider.stream(request()).await;
        let mut kinds = Vec::new();
        while let Some(event) = stream.next().await {
            kinds.push(match event {
                AssistantMessageEvent::Start => "start",
                AssistantMessageEvent::TextStart { .. } => "text_start",
                AssistantMessageEvent::TextDelta { .. } => "text_delta",
                AssistantMessageEvent::TextEnd { .. } => "text_end",
                AssistantMessageEvent::Done { .. } => "done",
                AssistantMessageEvent::Error { .. } => "error",
                _ => "other",
            });
        }
        assert_eq!(
            kinds,
            vec!["start", "text_start", "text_delta", "text_end", "done"]
        );
    }

    #[tokio::test]
    async fn http_error_status_maps_to_error_event() {
        // Mock server returns 500 with a JSON error body.
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut buf = vec![0u8; 2048];
            let _ = socket.read(&mut buf).await;
            let body = "{\"error\":\"upstream down\"}";
            let resp = format!(
                "HTTP/1.1 500 Internal Server Error\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            socket.write_all(resp.as_bytes()).await.unwrap();
            socket.flush().await.unwrap();
        });

        let provider = ProxyProvider::new(format!("http://{addr}"), "t");
        let err = collect_result(provider.stream(request()).await)
            .await
            .unwrap_err();
        match err {
            pi_ai::ProviderError::Request(m) => {
                assert!(m.contains("upstream down"), "unexpected error: {m}");
            }
            other => panic!("expected Request error, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn connection_failure_maps_to_error_event() {
        // Nothing is listening on this port -> the POST fails -> Error event.
        // Port 1 is reserved/unbindable; the connection refuses fast.
        let provider = ProxyProvider::new("http://127.0.0.1:1", "t");
        let mut stream = provider.stream(request()).await;

        let mut saw_error = false;
        while let Some(event) = stream.next().await {
            if let AssistantMessageEvent::Error { message } = event {
                assert!(
                    message.starts_with("Proxy error:"),
                    "unexpected error message: {message}"
                );
                saw_error = true;
            }
        }
        assert!(saw_error, "expected a terminal Error event on conn failure");
    }

    #[tokio::test]
    async fn multibyte_char_split_across_chunks_is_not_corrupted() {
        // Regression: a multi-byte UTF-8 character whose bytes straddle a TCP
        // chunk boundary must NOT be turned into U+FFFD. With per-chunk
        // `from_utf8_lossy` decoding this fails (the leading bytes decode to the
        // replacement char); byte-level buffering decodes the char only once its
        // full sequence has arrived.
        //
        // Build a full SSE stream, then split the raw bytes IN THE MIDDLE of the
        // "😀" emoji (4 bytes: F0 9F 98 80) inside the text_delta payload.
        let stream_text = concat!(
            "data: {\"type\":\"start\"}\n",
            "data: {\"type\":\"text_start\",\"contentIndex\":0}\n",
            "data: {\"type\":\"text_delta\",\"contentIndex\":0,\"delta\":\"hi 😀 世界\"}\n",
            "data: {\"type\":\"text_end\",\"contentIndex\":0}\n",
            "data: {\"type\":\"done\",\"reason\":\"stop\",\"usage\":{\"input\":1,\"output\":1,\"cacheRead\":0,\"cacheWrite\":0}}\n",
        );
        let all_bytes = stream_text.as_bytes();

        // Find the emoji's byte offset and split 2 bytes into its 4-byte sequence
        // so its UTF-8 bytes are guaranteed to straddle the two writes.
        let emoji_start = stream_text.find('😀').expect("emoji present");
        let split_at = emoji_start + 2;
        let first = all_bytes[..split_at].to_vec();
        let second = all_bytes[split_at..].to_vec();
        // Sanity: the split really lands inside a multi-byte char (the boundary is
        // not a valid char boundary), so a naive per-chunk decode would corrupt it.
        assert!(
            !stream_text.is_char_boundary(split_at),
            "split must land mid-codepoint to exercise the bug"
        );

        let base_url = spawn_mock_sse_bytes(first, second).await;
        let provider = ProxyProvider::new(base_url, "t");

        let message = collect_result(provider.stream(request()).await)
            .await
            .expect("a Done message");

        match &message.content[0] {
            Content::Text { text, .. } => {
                assert_eq!(
                    text, "hi 😀 世界",
                    "multi-byte chars split across chunks must survive intact (no U+FFFD)"
                );
                assert!(
                    !text.contains('\u{FFFD}'),
                    "text must not contain the replacement char: {text:?}"
                );
            }
            other => panic!("expected text, got {other:?}"),
        }
    }
}
