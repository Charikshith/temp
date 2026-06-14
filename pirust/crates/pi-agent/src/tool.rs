//! The tool trait the agent loop executes.

use async_trait::async_trait;
use pi_ai::ToolSchema;
use serde_json::Value;
use tokio_util::sync::CancellationToken;

use crate::types::{AgentToolResult, AgentToolUpdateCallback, ToolError, ToolExecutionMode};

/// A tool the agent can call. Implementors deserialize their own `args`
/// (no schema validation in Phase 3) and return a result or error.
#[async_trait]
pub trait AgentTool: Send + Sync {
    /// Unique name matched against the model's tool calls.
    fn name(&self) -> &str;

    /// JSON-schema description sent to the model.
    fn schema(&self) -> ToolSchema;

    /// Per-tool execution mode override. `None` means use the config default.
    fn execution_mode(&self) -> Option<ToolExecutionMode> {
        None
    }

    /// Execute the call. Throw (Err) on failure; the loop converts it to an error result.
    /// `on_update` may be called zero or more times with partial results during execution.
    async fn execute(
        &self,
        tool_call_id: &str,
        args: Value,
        cancel: CancellationToken,
        on_update: &AgentToolUpdateCallback,
    ) -> Result<AgentToolResult, ToolError>;
}

#[cfg(test)]
mod tests {
    use super::*;
    use pi_ai::Content;
    use serde_json::json;
    use std::sync::{Arc, Mutex};

    struct EchoTool;

    #[async_trait]
    impl AgentTool for EchoTool {
        fn name(&self) -> &str {
            "echo"
        }
        fn schema(&self) -> ToolSchema {
            ToolSchema {
                name: "echo".into(),
                description: "echoes its text argument".into(),
                parameters: json!({
                    "type": "object",
                    "properties": { "text": { "type": "string" } },
                    "required": ["text"]
                }),
            }
        }
        async fn execute(
            &self,
            _tool_call_id: &str,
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

    #[tokio::test]
    async fn tool_executes_and_returns_content() {
        let tool = EchoTool;
        let cb: AgentToolUpdateCallback = Box::new(|_| {});
        let result = tool
            .execute(
                "call_1",
                json!({ "text": "hi" }),
                CancellationToken::new(),
                &cb,
            )
            .await
            .unwrap();
        assert_eq!(result.content, vec![Content::text("echo: hi")]);
        assert_eq!(tool.name(), "echo");
        assert_eq!(tool.schema().name, "echo");
    }

    #[test]
    fn default_execution_mode_is_none() {
        assert_eq!(EchoTool.execution_mode(), None);
    }

    /// A tool that streams a partial update before returning its final result.
    struct StreamingTool;

    #[async_trait]
    impl AgentTool for StreamingTool {
        fn name(&self) -> &str {
            "streaming"
        }
        fn schema(&self) -> ToolSchema {
            ToolSchema {
                name: "streaming".into(),
                description: "streams one update then finishes".into(),
                parameters: json!({ "type": "object" }),
            }
        }
        async fn execute(
            &self,
            _tool_call_id: &str,
            _args: Value,
            _cancel: CancellationToken,
            on_update: &AgentToolUpdateCallback,
        ) -> Result<AgentToolResult, ToolError> {
            on_update(AgentToolResult {
                content: vec![Content::text("partial")],
                details: Value::Null,
                terminate: false,
            });
            Ok(AgentToolResult {
                content: vec![Content::text("final")],
                details: Value::Null,
                terminate: false,
            })
        }
    }

    #[tokio::test]
    async fn on_update_callback_delivers_partial_result() {
        let captured: Arc<Mutex<Vec<AgentToolResult>>> = Arc::new(Mutex::new(Vec::new()));
        let captured_clone = Arc::clone(&captured);
        let cb: AgentToolUpdateCallback = Box::new(move |partial| {
            captured_clone.lock().unwrap().push(partial);
        });

        let tool = StreamingTool;
        let result = tool
            .execute("c1", json!({}), CancellationToken::new(), &cb)
            .await
            .unwrap();

        let updates = captured.lock().unwrap();
        assert_eq!(updates.len(), 1, "one partial update delivered");
        assert_eq!(updates[0].content, vec![Content::text("partial")]);
        assert_eq!(result.content, vec![Content::text("final")]);
    }
}
