//! Read tool — port of core/tools/read.ts

use std::sync::Arc;

use async_trait::async_trait;
use pi_agent::{
    AgentTool, AgentToolResult, AgentToolUpdateCallback, FileSystem, LocalExecutionEnv, ToolError,
    ToolExecutionMode,
};
use pi_ai::{Content, ToolSchema};
use serde_json::{json, Value};
use tokio_util::sync::CancellationToken;

use super::truncate::{format_size, truncate_head, DEFAULT_MAX_BYTES, DEFAULT_MAX_LINES};

pub struct ReadTool {
    env: Arc<LocalExecutionEnv>,
}

impl ReadTool {
    pub fn new(env: Arc<LocalExecutionEnv>) -> Self {
        Self { env }
    }
}

#[async_trait]
impl AgentTool for ReadTool {
    fn name(&self) -> &str {
        "read"
    }

    fn schema(&self) -> ToolSchema {
        ToolSchema {
            name: "read".into(),
            description: format!(
                "Read the contents of a file. Supports text files. \
                Output is truncated to {} lines or {}KB (whichever is hit first). \
                Use offset/limit for large files. When you need the full file, continue with offset until complete.",
                DEFAULT_MAX_LINES,
                DEFAULT_MAX_BYTES / 1024
            ),
            parameters: json!({
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Path to the file to read (relative or absolute)"
                    },
                    "offset": {
                        "type": "number",
                        "description": "Line number to start reading from (1-indexed)"
                    },
                    "limit": {
                        "type": "number",
                        "description": "Maximum number of lines to read"
                    }
                },
                "required": ["path"]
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
        let path = args
            .get("path")
            .and_then(|v| v.as_str())
            .ok_or_else(|| ToolError::Execution("path argument is required".into()))?;
        let offset = args
            .get("offset")
            .and_then(|v| v.as_u64())
            .map(|n| n as usize);
        let limit = args
            .get("limit")
            .and_then(|v| v.as_u64())
            .map(|n| n as usize);

        let content = self
            .env
            .read_text_file(path, Some(&cancel))
            .await
            .map_err(|e| ToolError::Execution(e.to_string()))?;

        let all_lines: Vec<&str> = content.split('\n').collect();
        let total_file_lines = all_lines.len();

        let start_line = if let Some(off) = offset {
            if off == 0 {
                0
            } else {
                off - 1
            }
        } else {
            0
        };

        if start_line >= total_file_lines {
            return Err(ToolError::Execution(format!(
                "Offset {} is beyond end of file ({} lines total)",
                offset.unwrap_or(1),
                total_file_lines
            )));
        }

        let start_line_display = start_line + 1;

        let (selected_content, user_limited_lines) = if let Some(lim) = limit {
            let end_line = (start_line + lim).min(total_file_lines);
            let sel = all_lines[start_line..end_line].join("\n");
            let cnt = end_line - start_line;
            (sel, Some(cnt))
        } else {
            let sel = all_lines[start_line..].join("\n");
            (sel, None)
        };

        let truncation = truncate_head(&selected_content, None, None);

        let output_text = if truncation.first_line_exceeds_limit {
            let first_line_size = format_size(all_lines[start_line].len());
            format!(
                "[Line {} is {}, exceeds {} limit. Use bash: sed -n '{}p' {} | head -c {}]",
                start_line_display,
                first_line_size,
                format_size(DEFAULT_MAX_BYTES),
                start_line_display,
                path,
                DEFAULT_MAX_BYTES
            )
        } else if truncation.truncated {
            let end_line_display = start_line_display + truncation.output_lines - 1;
            let next_offset = end_line_display + 1;
            let mut text = truncation.content.clone();
            if truncation.truncated_by == Some("lines") {
                text.push_str(&format!(
                    "\n\n[Showing lines {}-{} of {}. Use offset={} to continue.]",
                    start_line_display, end_line_display, total_file_lines, next_offset
                ));
            } else {
                text.push_str(&format!(
                    "\n\n[Showing lines {}-{} of {} ({} limit). Use offset={} to continue.]",
                    start_line_display,
                    end_line_display,
                    total_file_lines,
                    format_size(DEFAULT_MAX_BYTES),
                    next_offset
                ));
            }
            text
        } else if let Some(ul) = user_limited_lines {
            if start_line + ul < total_file_lines {
                let remaining = total_file_lines - (start_line + ul);
                let next_offset = start_line + ul + 1;
                format!(
                    "{}\n\n[{} more lines in file. Use offset={} to continue.]",
                    truncation.content, remaining, next_offset
                )
            } else {
                truncation.content
            }
        } else {
            truncation.content
        };

        Ok(AgentToolResult {
            content: vec![Content::text(output_text)],
            details: Value::Null,
            terminate: false,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pi_agent::FileSystem;
    use std::sync::Arc;
    use tempfile::TempDir;

    fn make_env(dir: &TempDir) -> Arc<LocalExecutionEnv> {
        Arc::new(LocalExecutionEnv::new(dir.path().to_str().unwrap()))
    }

    fn no_cb() -> AgentToolUpdateCallback {
        Box::new(|_| {})
    }

    #[tokio::test]
    async fn read_whole_file() {
        let td = TempDir::new().unwrap();
        let env = make_env(&td);
        let path = td.path().join("test.txt");
        let path_str = path.to_str().unwrap();
        env.write_file(path_str, b"line1\nline2\nline3", None)
            .await
            .unwrap();

        let tool = ReadTool::new(Arc::clone(&env));
        let result = tool
            .execute(
                "id",
                json!({"path": path_str}),
                CancellationToken::new(),
                &no_cb(),
            )
            .await
            .unwrap();

        let text = match &result.content[0] {
            Content::Text { text: t, .. } => t.clone(),
            _ => panic!("expected text"),
        };
        assert!(text.contains("line1"));
        assert!(text.contains("line3"));
    }

    #[tokio::test]
    async fn read_with_offset() {
        let td = TempDir::new().unwrap();
        let env = make_env(&td);
        let path = td.path().join("test.txt");
        let path_str = path.to_str().unwrap();
        env.write_file(path_str, b"line1\nline2\nline3\nline4\nline5", None)
            .await
            .unwrap();

        let tool = ReadTool::new(Arc::clone(&env));
        let result = tool
            .execute(
                "id",
                json!({"path": path_str, "offset": 3}),
                CancellationToken::new(),
                &no_cb(),
            )
            .await
            .unwrap();

        let text = match &result.content[0] {
            Content::Text { text: t, .. } => t.clone(),
            _ => panic!("expected text"),
        };
        assert!(!text.contains("line1"));
        assert!(text.contains("line3"));
    }

    #[tokio::test]
    async fn read_missing_file_errors() {
        let td = TempDir::new().unwrap();
        let env = make_env(&td);
        let tool = ReadTool::new(env);
        let result = tool
            .execute(
                "id",
                json!({"path": "/nonexistent/path/file.txt"}),
                CancellationToken::new(),
                &no_cb(),
            )
            .await;
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn schema_has_required_path() {
        let td = TempDir::new().unwrap();
        let env = make_env(&td);
        let tool = ReadTool::new(env);
        let schema = tool.schema();
        assert_eq!(schema.name, "read");
        let required = schema.parameters.get("required").unwrap();
        assert!(required
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v.as_str() == Some("path")));
    }
}
