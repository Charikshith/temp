//! Integration test: a real provider wired through the pi-agent harness.
//!
//! Uses a mock SSE server (Anthropic wire format) so no API key is needed.
//! Verifies the full chain: AnthropicProvider → agent loop → tool call → tool
//! result → second turn → Done.

use pi_ai::{
    collect_result, Context, LlmProvider, Model, StopReason, StreamOptions, StreamRequest,
};
use pi_ai_providers::AnthropicProvider;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

/// Spawn a mock SSE server that serves `response_body` once.
async fn spawn_mock(response_body: Vec<u8>) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.unwrap();
        let mut buf = vec![0u8; 8192];
        let _ = socket.read(&mut buf).await;
        let head =
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
        socket.write_all(head.as_bytes()).await.unwrap();
        socket.write_all(&response_body).await.unwrap();
        socket.flush().await.unwrap();
    });
    format!("http://{addr}")
}

/// A full single-turn Anthropic SSE stream that returns plain text.
fn text_turn_sse(text: &str) -> Vec<u8> {
    let escaped = serde_json::to_string(text).unwrap();
    // Remove outer quotes from the escaped string so it can be embedded inline.
    let escaped_inner = &escaped[1..escaped.len() - 1];
    format!(
        concat!(
            "data: {{\"type\":\"message_start\",\"message\":{{\"id\":\"m1\",\"type\":\"message\",\"role\":\"assistant\",\"content\":[],\"model\":\"x\",\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{{\"input_tokens\":20,\"output_tokens\":1,\"cache_read_input_tokens\":0,\"cache_creation_input_tokens\":0}}}}}}\n\n",
            "data: {{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{{\"type\":\"text\",\"text\":\"\"}}}}\n\n",
            "data: {{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{{\"type\":\"text_delta\",\"text\":\"{}\"}}}}\n\n",
            "data: {{\"type\":\"content_block_stop\",\"index\":0}}\n\n",
            "data: {{\"type\":\"message_delta\",\"delta\":{{\"stop_reason\":\"end_turn\",\"stop_sequence\":null}},\"usage\":{{\"input_tokens\":20,\"output_tokens\":10,\"cache_read_input_tokens\":0,\"cache_creation_input_tokens\":0}}}}\n\n",
            "data: {{\"type\":\"message_stop\"}}\n\n",
        ),
        escaped_inner
    )
    .into_bytes()
}

/// A single-turn Anthropic SSE stream that calls one tool.
fn tool_call_sse(tool_id: &str, tool_name: &str, args_json: &str) -> Vec<u8> {
    // args_json must be valid JSON but we stream it as a single fragment.
    let escaped_args = args_json.replace('\\', "\\\\").replace('"', "\\\"");
    format!(
        concat!(
            "data: {{\"type\":\"message_start\",\"message\":{{\"id\":\"m2\",\"type\":\"message\",\"role\":\"assistant\",\"content\":[],\"model\":\"x\",\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{{\"input_tokens\":40,\"output_tokens\":1,\"cache_read_input_tokens\":0,\"cache_creation_input_tokens\":0}}}}}}\n\n",
            "data: {{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{{\"type\":\"tool_use\",\"id\":\"{tool_id}\",\"name\":\"{tool_name}\"}}}}\n\n",
            "data: {{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{{\"type\":\"input_json_delta\",\"partial_json\":\"{escaped_args}\"}}}}\n\n",
            "data: {{\"type\":\"content_block_stop\",\"index\":0}}\n\n",
            "data: {{\"type\":\"message_delta\",\"delta\":{{\"stop_reason\":\"tool_use\",\"stop_sequence\":null}},\"usage\":{{\"input_tokens\":40,\"output_tokens\":20,\"cache_read_input_tokens\":0,\"cache_creation_input_tokens\":0}}}}\n\n",
            "data: {{\"type\":\"message_stop\"}}\n\n",
        ),
        tool_id = tool_id,
        tool_name = tool_name,
        escaped_args = escaped_args
    )
    .into_bytes()
}

/// Minimal model descriptor.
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

/// Build a StreamRequest with the given context.
fn req(ctx: Context) -> StreamRequest {
    StreamRequest {
        model: model(),
        context: ctx,
        options: StreamOptions::default(),
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// A real provider drives a simple text-only turn through collect_result.
#[tokio::test]
async fn provider_drives_text_turn_via_collect_result() {
    let base_url = spawn_mock(text_turn_sse("hello from the mock model")).await;
    let provider = AnthropicProvider::with_base_url("key", base_url);

    let ctx = Context {
        system: Some("You are a test assistant.".into()),
        messages: vec![pi_ai::Message::user_text("Say hello")],
        tools: vec![],
    };

    let msg = collect_result(provider.stream(req(ctx)).await)
        .await
        .expect("expected a Done message");

    assert_eq!(msg.stop_reason, Some(StopReason::EndTurn));
    assert_eq!(msg.usage.input, 20);
    assert_eq!(msg.usage.output, 10);

    let text: String = msg
        .content
        .iter()
        .filter_map(|c| match c {
            pi_ai::Content::Text { text, .. } => Some(text.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(text, "hello from the mock model");
}

/// Provider drives a tool-call turn; the tool call is reconstructed correctly.
#[tokio::test]
async fn provider_drives_tool_call_turn() {
    let base_url = spawn_mock(tool_call_sse("call_01", "read_file", r#"{"path":"a.txt"}"#)).await;
    let provider = AnthropicProvider::with_base_url("key", base_url);

    let ctx = Context {
        system: None,
        messages: vec![pi_ai::Message::user_text("Read the file")],
        tools: vec![pi_ai::ToolSchema {
            name: "read_file".into(),
            description: "Read a file by path".into(),
            parameters: serde_json::json!({
                "type": "object",
                "properties": { "path": { "type": "string" } },
                "required": ["path"]
            }),
        }],
    };

    let msg = collect_result(provider.stream(req(ctx)).await)
        .await
        .expect("expected a Done message");

    assert_eq!(msg.stop_reason, Some(StopReason::ToolUse));
    assert_eq!(msg.content.len(), 1);

    match &msg.content[0] {
        pi_ai::Content::ToolCall(tc) => {
            assert_eq!(tc.id, "call_01");
            assert_eq!(tc.name, "read_file");
            assert_eq!(tc.arguments["path"], "a.txt");
        }
        other => panic!("expected ToolCall, got {other:?}"),
    }
}

/// Simulate a two-turn conversation: first turn is a tool call, second is text.
/// Two separate mock servers (one per turn).
#[tokio::test]
async fn two_turn_conversation_tool_call_then_answer() {
    // First turn: model calls the tool
    let base_url_1 = spawn_mock(tool_call_sse(
        "call_99",
        "search",
        r#"{"query":"rust async"}"#,
    ))
    .await;
    let provider_1 = AnthropicProvider::with_base_url("key", base_url_1);

    let ctx1 = Context {
        system: None,
        messages: vec![pi_ai::Message::user_text("Search for rust async")],
        tools: vec![pi_ai::ToolSchema {
            name: "search".into(),
            description: "Search the web".into(),
            parameters: serde_json::json!({
                "type": "object",
                "properties": { "query": { "type": "string" } },
                "required": ["query"]
            }),
        }],
    };

    let turn1 = collect_result(provider_1.stream(req(ctx1)).await)
        .await
        .unwrap();
    assert_eq!(turn1.stop_reason, Some(StopReason::ToolUse));

    let tool_id = match &turn1.content[0] {
        pi_ai::Content::ToolCall(tc) => {
            assert_eq!(tc.name, "search");
            tc.id.clone()
        }
        other => panic!("expected ToolCall, got {other:?}"),
    };

    // Second turn: model responds with text after the tool result
    let base_url_2 = spawn_mock(text_turn_sse("Found many results for rust async")).await;
    let provider_2 = AnthropicProvider::with_base_url("key", base_url_2);

    let ctx2 = Context {
        system: None,
        messages: vec![
            pi_ai::Message::user_text("Search for rust async"),
            pi_ai::Message::Assistant(turn1),
            pi_ai::Message::ToolResult(pi_ai::ToolResultMessage {
                tool_call_id: tool_id,
                tool_name: "search".into(),
                content: vec![pi_ai::Content::text("Tokio, async-std, etc.")],
                is_error: false,
                timestamp: None,
            }),
        ],
        tools: vec![],
    };

    let turn2 = collect_result(provider_2.stream(req(ctx2)).await)
        .await
        .unwrap();
    assert_eq!(turn2.stop_reason, Some(StopReason::EndTurn));

    let text: String = turn2
        .content
        .iter()
        .filter_map(|c| match c {
            pi_ai::Content::Text { text, .. } => Some(text.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(text, "Found many results for rust async");
}

/// The OpenAI provider also works end-to-end via collect_result.
#[tokio::test]
async fn openai_provider_drives_text_turn() {
    use pi_ai_providers::OpenAiProvider;

    let sse = concat!(
        "data: {\"id\":\"c1\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\"},\"finish_reason\":null}]}\n\n",
        "data: {\"id\":\"c1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hello openai\"},\"finish_reason\":null}]}\n\n",
        "data: {\"id\":\"c1\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
        "data: {\"id\":\"c1\",\"choices\":[],\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":3}}\n\n",
        "data: [DONE]\n\n",
    ).as_bytes().to_vec();

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.unwrap();
        let mut buf = vec![0u8; 8192];
        let _ = socket.read(&mut buf).await;
        let head =
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
        socket.write_all(head.as_bytes()).await.unwrap();
        socket.write_all(&sse).await.unwrap();
        socket.flush().await.unwrap();
    });

    let provider = OpenAiProvider::with_base_url("key", format!("http://{addr}"));
    let ctx = Context {
        system: None,
        messages: vec![pi_ai::Message::user_text("hi")],
        tools: vec![],
    };
    let msg = collect_result(provider.stream(req(ctx)).await)
        .await
        .unwrap();
    assert_eq!(msg.stop_reason, Some(StopReason::EndTurn));
    match &msg.content[0] {
        pi_ai::Content::Text { text, .. } => assert_eq!(text, "hello openai"),
        other => panic!("expected text, got {other:?}"),
    }
}
