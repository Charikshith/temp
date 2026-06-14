//! Integration test: drive the agent loop through the public API as an external consumer.

use std::sync::Arc;

use async_trait::async_trait;
use futures::StreamExt;
use pi_agent::{
    agent_loop, AgentContext, AgentEvent, AgentLoopConfig, AgentMessage, AgentTool,
    AgentToolResult, AgentToolUpdateCallback, BeforeToolCall, BeforeToolCallResult, ToolError,
    ToolExecutionMode,
};
use pi_ai::{Content, FauxProvider, LlmProvider, Model, ToolSchema};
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
        _on_update: &AgentToolUpdateCallback,
    ) -> Result<AgentToolResult, ToolError> {
        let text = args.get("text").and_then(|v| v.as_str()).unwrap_or("");
        Ok(AgentToolResult {
            content: vec![Content::text(format!("echo: {text}"))],
            details: Value::Null,
            terminate: false,
        })
    }
}

/// A tool that refuses to execute (for hook-blocking integration test).
struct BlockedTool;

#[async_trait]
impl AgentTool for BlockedTool {
    fn name(&self) -> &str {
        "blocked"
    }
    fn schema(&self) -> ToolSchema {
        ToolSchema {
            name: "blocked".into(),
            description: "should be blocked by hook".into(),
            parameters: json!({ "type": "object" }),
        }
    }
    async fn execute(
        &self,
        _id: &str,
        _args: Value,
        _cancel: CancellationToken,
        _on_update: &AgentToolUpdateCallback,
    ) -> Result<AgentToolResult, ToolError> {
        // Should never be reached — the before_tool_call hook blocks it.
        panic!("BlockedTool.execute should never be called");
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
        vec![AgentMessage::user_text("echo world")],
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

    assert!(events.iter().any(|e| matches!(
        e,
        AgentEvent::ToolExecutionEnd {
            is_error: false,
            ..
        }
    )));
    assert!(matches!(events.last(), Some(AgentEvent::AgentEnd { .. })));
}

#[tokio::test]
async fn before_hook_blocking_honored_end_to_end() {
    let faux = FauxProvider::new();
    faux.push_tool_call("c1", "blocked", json!({}));
    faux.push_text("done after block");
    let provider: Arc<dyn LlmProvider> = Arc::new(faux);

    let mut context = AgentContext::new("test agent");
    context.tools.push(Arc::new(BlockedTool));

    // Block any call to "blocked" tool
    let hook: BeforeToolCall = Box::new(|ctx| {
        Box::pin(async move {
            if ctx.tool_call.name == "blocked" {
                Some(BeforeToolCallResult {
                    block: true,
                    reason: Some("integration-test block".into()),
                })
            } else {
                None
            }
        })
    });

    let mut config = AgentLoopConfig::new(model());
    config.before_tool_call = Some(hook);

    let run = agent_loop(
        vec![AgentMessage::user_text("use blocked tool")],
        context,
        config,
        provider,
        CancellationToken::new(),
    );

    let mut events = Vec::new();
    let mut stream = run.events;
    while let Some(e) = stream.next().await {
        events.push(e);
    }

    // ToolExecutionEnd should have is_error: true (hook blocked it)
    let end_event = events
        .iter()
        .find(|e| matches!(e, AgentEvent::ToolExecutionEnd { .. }))
        .expect("should have ToolExecutionEnd");

    match end_event {
        AgentEvent::ToolExecutionEnd {
            is_error, result, ..
        } => {
            assert!(is_error, "blocked tool should be is_error=true");
            let text = result
                .content
                .iter()
                .filter_map(|c| match c {
                    Content::Text { text, .. } => Some(text.as_str()),
                    _ => None,
                })
                .collect::<Vec<_>>()
                .join("");
            assert!(
                text.contains("integration-test block"),
                "reason not in content: {text}"
            );
        }
        _ => panic!("unexpected event type"),
    }

    assert!(matches!(events.last(), Some(AgentEvent::AgentEnd { .. })));
}

#[tokio::test]
async fn sequential_mode_config_works_through_public_api() {
    let faux = FauxProvider::new();
    faux.push_tool_call("c1", "echo", json!({ "text": "seq-test" }));
    faux.push_text("done");
    let provider: Arc<dyn LlmProvider> = Arc::new(faux);

    let mut context = AgentContext::new("test agent");
    context.tools.push(Arc::new(EchoTool));

    let mut config = AgentLoopConfig::new(model());
    config.tool_execution = ToolExecutionMode::Sequential;

    let run = agent_loop(
        vec![AgentMessage::user_text("go")],
        context,
        config,
        provider,
        CancellationToken::new(),
    );

    let mut events = Vec::new();
    let mut stream = run.events;
    while let Some(e) = stream.next().await {
        events.push(e);
    }

    assert!(events.iter().any(|e| matches!(
        e,
        AgentEvent::ToolExecutionEnd {
            is_error: false,
            ..
        }
    )));
    assert!(matches!(events.last(), Some(AgentEvent::AgentEnd { .. })));
}
