//! Write tool — port of core/tools/write.ts

use std::sync::Arc;

use async_trait::async_trait;
use pi_agent::{
    AgentTool, AgentToolResult, AgentToolUpdateCallback, FileSystem, LocalExecutionEnv, ToolError,
    ToolExecutionMode,
};
use pi_ai::{Content, ToolSchema};
use serde_json::{json, Value};
use tokio_util::sync::CancellationToken;

pub struct WriteTool {
    env: Arc<LocalExecutionEnv>,
}

impl WriteTool {
    pub fn new(env: Arc<LocalExecutionEnv>) -> Self {
        Self { env }
    }
}

#[async_trait]
impl AgentTool for WriteTool {
    fn name(&self) -> &str {
        "write"
    }

    fn schema(&self) -> ToolSchema {
        ToolSchema {
            name: "write".into(),
            description: "Write content to a file. Creates the file if it doesn't exist, overwrites if it does. Automatically creates parent directories.".into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Path to the file to write (relative or absolute)"
                    },
                    "content": {
                        "type": "string",
                        "description": "Content to write to the file"
                    }
                },
                "required": ["path", "content"]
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
        let content = args
            .get("content")
            .and_then(|v| v.as_str())
            .ok_or_else(|| ToolError::Execution("content argument is required".into()))?;

        if cancel.is_cancelled() {
            return Err(ToolError::Aborted);
        }

        self.env
            .write_file(path, content.as_bytes(), Some(&cancel))
            .await
            .map_err(|e| ToolError::Execution(e.to_string()))?;

        Ok(AgentToolResult {
            content: vec![Content::text(format!(
                "Successfully wrote {} bytes to {}",
                content.len(),
                path
            ))],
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
    async fn write_then_read_back() {
        let td = TempDir::new().unwrap();
        let env = make_env(&td);
        let path = td.path().join("out.txt");
        let path_str = path.to_str().unwrap();

        let tool = WriteTool::new(Arc::clone(&env));
        let result = tool
            .execute(
                "id",
                json!({"path": path_str, "content": "hello world"}),
                CancellationToken::new(),
                &no_cb(),
            )
            .await
            .unwrap();

        let text = match &result.content[0] {
            Content::Text { text: t, .. } => t.clone(),
            _ => panic!("expected text"),
        };
        assert!(text.contains("Successfully wrote"));

        let read_back = env.read_text_file(path_str, None).await.unwrap();
        assert_eq!(read_back, "hello world");
    }

    #[tokio::test]
    async fn write_creates_parent_dirs() {
        let td = TempDir::new().unwrap();
        let env = make_env(&td);
        let path = td.path().join("a/b/c/file.txt");
        let path_str = path.to_str().unwrap();

        let tool = WriteTool::new(Arc::clone(&env));
        tool.execute(
            "id",
            json!({"path": path_str, "content": "content"}),
            CancellationToken::new(),
            &no_cb(),
        )
        .await
        .unwrap();

        assert!(path.exists());
    }

    #[tokio::test]
    async fn schema_requires_path_and_content() {
        let td = TempDir::new().unwrap();
        let tool = WriteTool::new(make_env(&td));
        let schema = tool.schema();
        let required = schema
            .parameters
            .get("required")
            .unwrap()
            .as_array()
            .unwrap();
        let fields: Vec<_> = required.iter().filter_map(|v| v.as_str()).collect();
        assert!(fields.contains(&"path"));
        assert!(fields.contains(&"content"));
    }
}
