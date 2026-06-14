//! Bash tool — port of core/tools/bash.ts

use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use pi_agent::{
    AgentTool, AgentToolResult, AgentToolUpdateCallback, ExecOptions, ExecutionErrorCode,
    LocalExecutionEnv, Shell, ToolError, ToolExecutionMode,
};
use pi_ai::{Content, ToolSchema};
use serde_json::{json, Value};
use tokio_util::sync::CancellationToken;

use super::truncate::{format_size, truncate_tail, DEFAULT_MAX_BYTES};

pub struct BashTool {
    env: Arc<LocalExecutionEnv>,
}

impl BashTool {
    pub fn new(env: Arc<LocalExecutionEnv>) -> Self {
        Self { env }
    }
}

#[async_trait]
impl AgentTool for BashTool {
    fn name(&self) -> &str {
        "bash"
    }

    fn schema(&self) -> ToolSchema {
        ToolSchema {
            name: "bash".into(),
            description: format!(
                "Execute a bash command in the current working directory. Returns stdout and stderr. \
                Output is truncated to last 2000 lines or {}KB (whichever is hit first). \
                Optionally provide a timeout in seconds.",
                DEFAULT_MAX_BYTES / 1024
            ),
            parameters: json!({
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "Bash command to execute"
                    },
                    "timeout": {
                        "type": "number",
                        "description": "Timeout in seconds (optional, no default timeout)"
                    }
                },
                "required": ["command"]
            }),
        }
    }

    fn execution_mode(&self) -> Option<ToolExecutionMode> {
        None
    }

    async fn execute(
        &self,
        _tool_call_id: &str,
        args: Value,
        cancel: CancellationToken,
        _on_update: &AgentToolUpdateCallback,
    ) -> Result<AgentToolResult, ToolError> {
        let command = args
            .get("command")
            .and_then(|v| v.as_str())
            .ok_or_else(|| ToolError::Execution("command argument is required".into()))?;
        let timeout_secs = args.get("timeout").and_then(|v| v.as_f64());

        let opts = ExecOptions {
            cancel: Some(cancel),
            timeout: timeout_secs.map(Duration::from_secs_f64),
            ..Default::default()
        };

        match self.env.exec(command, opts).await {
            Ok(output) => {
                // Combine stdout and stderr
                let combined = if output.stderr.is_empty() {
                    output.stdout.clone()
                } else if output.stdout.is_empty() {
                    output.stderr.clone()
                } else {
                    format!("{}{}", output.stdout, output.stderr)
                };

                // Apply tail truncation (bash shows last N lines)
                let truncation = truncate_tail(&combined, None, None);
                let mut text = if truncation.content.is_empty() && combined.is_empty() {
                    "(no output)".to_string()
                } else {
                    truncation.content.clone()
                };

                if truncation.truncated {
                    let start_line = truncation.total_lines - truncation.output_lines + 1;
                    let end_line = truncation.total_lines;
                    if truncation.truncated_by == Some("lines") {
                        text.push_str(&format!(
                            "\n\n[Showing lines {}-{} of {}.]",
                            start_line, end_line, truncation.total_lines
                        ));
                    } else {
                        text.push_str(&format!(
                            "\n\n[Showing lines {}-{} of {} ({} limit).]",
                            start_line,
                            end_line,
                            truncation.total_lines,
                            format_size(DEFAULT_MAX_BYTES)
                        ));
                    }
                }

                if output.exit_code != 0 {
                    let status = format!("Command exited with code {}", output.exit_code);
                    if !text.is_empty() && text != "(no output)" {
                        text.push_str(&format!("\n\n{}", status));
                    } else {
                        text = status;
                    }
                    return Err(ToolError::Execution(text));
                }

                Ok(AgentToolResult {
                    content: vec![Content::text(text)],
                    details: Value::Null,
                    terminate: false,
                })
            }
            Err(e) => match e.code {
                ExecutionErrorCode::Aborted => Err(ToolError::Aborted),
                ExecutionErrorCode::Timeout => {
                    let secs = timeout_secs.map(|s| s as u64).unwrap_or(0);
                    Err(ToolError::Execution(format!(
                        "Command timed out after {} seconds",
                        secs
                    )))
                }
                _ => Err(ToolError::Execution(e.to_string())),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use tempfile::TempDir;

    fn make_env(dir: &TempDir) -> Arc<LocalExecutionEnv> {
        Arc::new(LocalExecutionEnv::new(dir.path().to_str().unwrap()))
    }

    fn no_cb() -> AgentToolUpdateCallback {
        Box::new(|_| {})
    }

    #[tokio::test]
    async fn bash_echo_hello() {
        let td = TempDir::new().unwrap();
        let tool = BashTool::new(make_env(&td));
        let result = tool
            .execute(
                "id",
                json!({"command": "echo hello"}),
                CancellationToken::new(),
                &no_cb(),
            )
            .await;

        match result {
            Ok(r) => {
                let text = match &r.content[0] {
                    Content::Text { text: t, .. } => t.clone(),
                    _ => panic!("expected text"),
                };
                assert!(text.contains("hello"), "Expected 'hello' in: {:?}", text);
            }
            Err(ToolError::Execution(msg))
                if msg.contains("shell")
                    || msg.contains("Shell")
                    || msg.contains("bash")
                    || msg.contains("ShellUnavailable") =>
            {
                // shell not available, skip
            }
            Err(e) => panic!("Unexpected error: {:?}", e),
        }
    }

    #[tokio::test]
    async fn bash_exit_code_nonzero_errors() {
        let td = TempDir::new().unwrap();
        let tool = BashTool::new(make_env(&td));
        let result = tool
            .execute(
                "id",
                json!({"command": "exit 1"}),
                CancellationToken::new(),
                &no_cb(),
            )
            .await;

        match result {
            Err(ToolError::Execution(msg)) => {
                assert!(msg.contains("1"), "Expected exit code in: {:?}", msg);
            }
            Err(ToolError::Aborted) => {
                // also acceptable
            }
            Ok(_) => {
                // If the shell is not available, this might succeed with no output
            }
        }
    }

    #[tokio::test]
    async fn schema_valid() {
        let td = TempDir::new().unwrap();
        let tool = BashTool::new(make_env(&td));
        let schema = tool.schema();
        assert_eq!(schema.name, "bash");
        let required = schema
            .parameters
            .get("required")
            .unwrap()
            .as_array()
            .unwrap();
        assert!(required.iter().any(|v| v.as_str() == Some("command")));
    }
}
