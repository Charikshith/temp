//! Integration contract test for the Phase 7 `AgentHarness`.
//!
//! Drives a real tool-using prompt through the harness over an in-memory session
//! and a faux provider, asserts the transcript persisted, that a
//! `before_provider_request` hook fired, and that constructing a NEW harness over
//! the SAME session resumes the prior transcript.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use async_trait::async_trait;
use pi_ai::{Content, FauxProvider, LlmProvider, Model, ToolSchema};
use serde_json::{json, Value};
use tokio_util::sync::CancellationToken;

use pi_agent::{
    AgentHarness, AgentHarnessOptions, AgentHarnessOwnEvent, AgentMessage, AgentTool,
    AgentToolResult, AgentToolUpdateCallback, ExecutionEnv, HarnessEventResult, HookType,
    LocalExecutionEnv, MemorySessionStorage, Session, SessionStorage, ToolError,
};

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

struct EchoTool;
#[async_trait]
impl AgentTool for EchoTool {
    fn name(&self) -> &str {
        "echo"
    }
    fn schema(&self) -> ToolSchema {
        ToolSchema {
            name: "echo".into(),
            description: "echoes its text".into(),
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

struct NoopTool;
#[async_trait]
impl AgentTool for NoopTool {
    fn name(&self) -> &str {
        "noop"
    }
    fn schema(&self) -> ToolSchema {
        ToolSchema {
            name: "noop".into(),
            description: "does nothing".into(),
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
        Ok(AgentToolResult {
            content: vec![Content::text("noop")],
            details: Value::Null,
            terminate: false,
        })
    }
}

fn content_text(content: &[Content]) -> String {
    content
        .iter()
        .filter_map(|c| match c {
            Content::Text { text, .. } => Some(text.clone()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("")
}

#[tokio::test]
async fn harness_runs_tool_prompt_persists_transcript_and_resumes() {
    // Shared in-memory storage so a second harness can resume the same session.
    let storage = Arc::new(MemorySessionStorage::new(None, None).unwrap());

    let faux = FauxProvider::new();
    faux.push_tool_call("c1", "echo", json!({ "text": "hi" }));
    faux.push_text("all done");
    let provider: Arc<dyn LlmProvider> = Arc::new(faux);

    let env: Arc<dyn ExecutionEnv> = Arc::new(LocalExecutionEnv::new("."));
    let session = Session::new(Arc::clone(&storage));
    let mut opts = AgentHarnessOptions::new(env, session, provider, model());
    opts.tools = vec![Arc::new(EchoTool), Arc::new(NoopTool)];
    let harness = AgentHarness::new(opts).unwrap();

    // Track that the before_provider_request hook fired.
    let request_hook_count = Arc::new(AtomicUsize::new(0));
    let count_clone = Arc::clone(&request_hook_count);
    harness
        .on(
            HookType::BeforeProviderRequest,
            Arc::new(move |event| {
                let count = Arc::clone(&count_clone);
                Box::pin(async move {
                    if matches!(event, AgentHarnessOwnEvent::BeforeProviderRequest { .. }) {
                        count.fetch_add(1, Ordering::Relaxed);
                    }
                    Ok::<Option<HarnessEventResult>, _>(None)
                })
            }),
        )
        .await;

    let result = harness.prompt("please echo", &[]).await.unwrap();
    assert_eq!(content_text(&result.content), "all done");

    // The before_provider_request hook fired (twice: tool-call turn + text turn).
    assert!(
        request_hook_count.load(Ordering::Relaxed) >= 1,
        "before_provider_request should have fired"
    );

    // The full transcript persisted: user, assistant(tool call), toolResult, assistant(text).
    let roles = transcript_roles(&Session::new(Arc::clone(&storage))).await;
    assert_eq!(
        roles,
        vec!["user", "assistant", "toolResult", "assistant"],
        "persisted transcript shape"
    );

    // Resume: a NEW harness over the SAME session sees the prior transcript.
    let env2: Arc<dyn ExecutionEnv> = Arc::new(LocalExecutionEnv::new("."));
    let faux2 = FauxProvider::new();
    faux2.push_text("resumed reply");
    let resume_session = Session::new(Arc::clone(&storage));
    let resumed_context = resume_session.build_context().await.unwrap();
    assert_eq!(
        resumed_context.messages.len(),
        4,
        "resume sees the prior 4 messages"
    );

    let opts2 = AgentHarnessOptions::new(env2, resume_session, Arc::new(faux2), model());
    let harness2 = AgentHarness::new(opts2).unwrap();
    // A follow-up prompt on the resumed harness appends to the same transcript.
    let result2 = harness2.prompt("and again", &[]).await.unwrap();
    assert_eq!(content_text(&result2.content), "resumed reply");

    let roles_after = transcript_roles(&Session::new(Arc::clone(&storage))).await;
    // prior 4 + new user + new assistant = 6
    assert_eq!(
        roles_after,
        vec![
            "user",
            "assistant",
            "toolResult",
            "assistant",
            "user",
            "assistant"
        ],
    );
}

async fn transcript_roles<S: SessionStorage>(session: &Session<S>) -> Vec<&'static str> {
    session
        .build_context()
        .await
        .unwrap()
        .messages
        .iter()
        .map(|m| match m {
            AgentMessage::User(_) => "user",
            AgentMessage::Assistant(_) => "assistant",
            AgentMessage::ToolResult(_) => "toolResult",
            AgentMessage::BashExecution(_) => "bashExecution",
            AgentMessage::Custom(_) => "custom",
            AgentMessage::BranchSummary(_) => "branchSummary",
            AgentMessage::CompactionSummary(_) => "compactionSummary",
        })
        .collect()
}
