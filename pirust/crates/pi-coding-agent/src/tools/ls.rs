//! Ls tool — port of core/tools/ls.ts

use std::sync::Arc;

use async_trait::async_trait;
use pi_agent::{
    AgentTool, AgentToolResult, AgentToolUpdateCallback, FileKind, FileSystem, LocalExecutionEnv,
    ToolError, ToolExecutionMode,
};
use pi_ai::{Content, ToolSchema};
use serde_json::{json, Value};
use tokio_util::sync::CancellationToken;

use super::truncate::{format_size, truncate_head, DEFAULT_MAX_BYTES};

const DEFAULT_LIMIT: usize = 500;

pub struct LsTool {
    env: Arc<LocalExecutionEnv>,
}

impl LsTool {
    pub fn new(env: Arc<LocalExecutionEnv>) -> Self {
        Self { env }
    }
}

#[async_trait]
impl AgentTool for LsTool {
    fn name(&self) -> &str {
        "ls"
    }

    fn schema(&self) -> ToolSchema {
        ToolSchema {
            name: "ls".into(),
            description: format!(
                "List directory contents. Returns entries sorted alphabetically, with '/' suffix for directories. \
                Includes dotfiles. Output is truncated to {} entries or {}KB (whichever is hit first).",
                DEFAULT_LIMIT,
                DEFAULT_MAX_BYTES / 1024
            ),
            parameters: json!({
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Directory to list (default: current directory)"
                    },
                    "limit": {
                        "type": "number",
                        "description": "Maximum number of entries to return (default: 500)"
                    }
                }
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
        let path = args.get("path").and_then(|v| v.as_str()).unwrap_or(".");
        let effective_limit = args
            .get("limit")
            .and_then(|v| v.as_u64())
            .map(|n| n as usize)
            .unwrap_or(DEFAULT_LIMIT);

        if cancel.is_cancelled() {
            return Err(ToolError::Aborted);
        }

        let exists = self
            .env
            .exists(path)
            .await
            .map_err(|e| ToolError::Execution(e.to_string()))?;
        if !exists {
            return Err(ToolError::Execution(format!("Path not found: {}", path)));
        }

        let info = self
            .env
            .file_info(path)
            .await
            .map_err(|e| ToolError::Execution(e.to_string()))?;
        if info.kind != FileKind::Directory {
            return Err(ToolError::Execution(format!("Not a directory: {}", path)));
        }

        let entries = self
            .env
            .list_dir(path, Some(&cancel))
            .await
            .map_err(|e| ToolError::Execution(format!("Cannot read directory: {}", e)))?;

        let mut names: Vec<(String, FileKind)> =
            entries.into_iter().map(|e| (e.name, e.kind)).collect();
        names.sort_by_key(|a| a.0.to_lowercase());

        let entry_limit_reached = names.len() > effective_limit;
        let names = &names[..effective_limit.min(names.len())];

        let mut results: Vec<String> = Vec::new();
        for (name, kind) in names {
            let suffix = if *kind == FileKind::Directory {
                "/"
            } else {
                ""
            };
            results.push(format!("{}{}", name, suffix));
        }

        if results.is_empty() {
            return Ok(AgentToolResult {
                content: vec![Content::text("(empty directory)")],
                details: Value::Null,
                terminate: false,
            });
        }

        let raw_output = results.join("\n");
        let truncation = truncate_head(&raw_output, Some(usize::MAX), None);
        let mut output = truncation.content.clone();

        let mut notices: Vec<String> = Vec::new();
        if entry_limit_reached {
            notices.push(format!(
                "{} entries limit reached. Use limit={} for more",
                effective_limit,
                effective_limit * 2
            ));
        }
        if truncation.truncated {
            notices.push(format!("{} limit reached", format_size(DEFAULT_MAX_BYTES)));
        }
        if !notices.is_empty() {
            output.push_str(&format!("\n\n[{}]", notices.join(". ")));
        }

        Ok(AgentToolResult {
            content: vec![Content::text(output)],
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
    async fn ls_lists_files_and_dirs() {
        let td = TempDir::new().unwrap();
        let env = make_env(&td);
        let file = td.path().join("file.txt");
        let dir = td.path().join("subdir");
        env.write_file(file.to_str().unwrap(), b"content", None)
            .await
            .unwrap();
        env.create_dir(dir.to_str().unwrap(), false).await.unwrap();

        let tool = LsTool::new(Arc::clone(&env));
        let result = tool
            .execute(
                "id",
                json!({"path": td.path().to_str().unwrap()}),
                CancellationToken::new(),
                &no_cb(),
            )
            .await
            .unwrap();

        let text = match &result.content[0] {
            Content::Text { text: t, .. } => t.clone(),
            _ => panic!("expected text"),
        };
        assert!(text.contains("file.txt"));
        assert!(text.contains("subdir/"));
    }

    #[tokio::test]
    async fn ls_empty_dir() {
        let td = TempDir::new().unwrap();
        let env = make_env(&td);
        let empty = td.path().join("empty");
        env.create_dir(empty.to_str().unwrap(), false)
            .await
            .unwrap();

        let tool = LsTool::new(env);
        let result = tool
            .execute(
                "id",
                json!({"path": empty.to_str().unwrap()}),
                CancellationToken::new(),
                &no_cb(),
            )
            .await
            .unwrap();

        let text = match &result.content[0] {
            Content::Text { text: t, .. } => t.clone(),
            _ => panic!("expected text"),
        };
        assert_eq!(text, "(empty directory)");
    }

    #[tokio::test]
    async fn ls_not_a_dir_errors() {
        let td = TempDir::new().unwrap();
        let env = make_env(&td);
        let file = td.path().join("file.txt");
        env.write_file(file.to_str().unwrap(), b"content", None)
            .await
            .unwrap();

        let tool = LsTool::new(env);
        let result = tool
            .execute(
                "id",
                json!({"path": file.to_str().unwrap()}),
                CancellationToken::new(),
                &no_cb(),
            )
            .await;
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn schema_valid() {
        let td = TempDir::new().unwrap();
        let tool = LsTool::new(make_env(&td));
        let schema = tool.schema();
        assert_eq!(schema.name, "ls");
    }
}
