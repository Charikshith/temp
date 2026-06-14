//! Find tool — port of core/tools/find.ts (pure Rust impl using `ignore` crate)

use std::sync::Arc;

use async_trait::async_trait;
use pi_agent::{
    AgentTool, AgentToolResult, AgentToolUpdateCallback, FileSystem, LocalExecutionEnv, ToolError,
    ToolExecutionMode,
};
use pi_ai::{Content, ToolSchema};
use serde_json::{json, Value};
use tokio_util::sync::CancellationToken;

use super::truncate::{format_size, truncate_head, DEFAULT_MAX_BYTES};

const DEFAULT_LIMIT: usize = 1000;

pub struct FindTool {
    env: Arc<LocalExecutionEnv>,
}

impl FindTool {
    pub fn new(env: Arc<LocalExecutionEnv>) -> Self {
        Self { env }
    }
}

fn to_posix_path(p: &str) -> String {
    p.replace('\\', "/")
}

#[async_trait]
impl AgentTool for FindTool {
    fn name(&self) -> &str {
        "find"
    }

    fn schema(&self) -> ToolSchema {
        ToolSchema {
            name: "find".into(),
            description: format!(
                "Search for files by glob pattern. Returns matching file paths relative to the search directory. \
                Respects .gitignore. Output is truncated to {} results or {}KB (whichever is hit first).",
                DEFAULT_LIMIT,
                DEFAULT_MAX_BYTES / 1024
            ),
            parameters: json!({
                "type": "object",
                "properties": {
                    "pattern": {
                        "type": "string",
                        "description": "Glob pattern to match files, e.g. '*.ts', '**/*.json', or 'src/**/*.spec.ts'"
                    },
                    "path": {
                        "type": "string",
                        "description": "Directory to search in (default: current directory)"
                    },
                    "limit": {
                        "type": "number",
                        "description": "Maximum number of results (default: 1000)"
                    }
                },
                "required": ["pattern"]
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
        let pattern = args
            .get("pattern")
            .and_then(|v| v.as_str())
            .ok_or_else(|| ToolError::Execution("pattern argument is required".into()))?;
        let search_dir = args.get("path").and_then(|v| v.as_str()).unwrap_or(".");
        let effective_limit = args
            .get("limit")
            .and_then(|v| v.as_u64())
            .map(|n| n as usize)
            .unwrap_or(DEFAULT_LIMIT);

        if cancel.is_cancelled() {
            return Err(ToolError::Aborted);
        }

        let search_path = if std::path::Path::new(search_dir).is_absolute() {
            std::path::PathBuf::from(search_dir)
        } else {
            std::path::Path::new(self.env.cwd()).join(search_dir)
        };

        if !search_path.exists() {
            return Err(ToolError::Execution(format!(
                "Path not found: {}",
                search_path.display()
            )));
        }

        // Build a glob matcher for post-walk filtering.
        // We use globset directly so gitignore rules are applied by the walker first,
        // then the glob pattern is checked against matched files (not as an override
        // which would bypass gitignore).
        let effective_pattern =
            if pattern.contains('/') && !pattern.starts_with("**/") && !pattern.starts_with('/') {
                format!("**/{}", pattern)
            } else if !pattern.starts_with("**/") && !pattern.contains('/') {
                // Simple filename pattern: match anywhere in the tree
                format!("**/{}", pattern)
            } else {
                pattern.to_string()
            };

        let glob = globset::Glob::new(&effective_pattern)
            .map_err(|e| ToolError::Execution(format!("Invalid glob pattern: {}", e)))?;
        let glob_matcher = globset::GlobSetBuilder::new()
            .add(glob)
            .build()
            .map_err(|e| ToolError::Execution(format!("Failed to build glob: {}", e)))?;

        // Walk the directory respecting .gitignore (highest priority),
        // then apply the glob pattern ourselves.
        let mut walk_builder = ignore::WalkBuilder::new(&search_path);
        walk_builder.hidden(false); // include dotfiles/hidden
        walk_builder.require_git(false); // respect .gitignore even outside a git repo

        let mut results: Vec<String> = Vec::new();
        let mut result_limit_reached = false;

        for entry in walk_builder.build().flatten() {
            if cancel.is_cancelled() {
                return Err(ToolError::Aborted);
            }
            if results.len() >= effective_limit {
                result_limit_reached = true;
                break;
            }
            let path = entry.path();
            if path.is_file() {
                let relative = path
                    .strip_prefix(&search_path)
                    .map(|p| to_posix_path(&p.to_string_lossy()))
                    .unwrap_or_else(|_| to_posix_path(&path.to_string_lossy()));
                if !relative.is_empty() && glob_matcher.is_match(std::path::Path::new(&relative)) {
                    results.push(relative);
                }
            }
        }

        if results.is_empty() {
            return Ok(AgentToolResult {
                content: vec![Content::text("No files found matching pattern")],
                details: Value::Null,
                terminate: false,
            });
        }

        results.sort();

        let raw_output = results.join("\n");
        let truncation = truncate_head(&raw_output, Some(usize::MAX), None);
        let mut output = truncation.content.clone();

        let mut notices: Vec<String> = Vec::new();
        if result_limit_reached {
            notices.push(format!(
                "{} results limit reached. Use limit={} for more, or refine pattern",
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
    async fn find_glob_pattern() {
        let td = TempDir::new().unwrap();
        let env = make_env(&td);
        let rs_file = td.path().join("main.rs");
        let txt_file = td.path().join("readme.txt");
        env.write_file(rs_file.to_str().unwrap(), b"fn main() {}", None)
            .await
            .unwrap();
        env.write_file(txt_file.to_str().unwrap(), b"readme", None)
            .await
            .unwrap();

        let tool = FindTool::new(env);
        let result = tool
            .execute(
                "id",
                json!({"pattern": "*.rs", "path": td.path().to_str().unwrap()}),
                CancellationToken::new(),
                &no_cb(),
            )
            .await
            .unwrap();

        let text = match &result.content[0] {
            Content::Text { text: t, .. } => t.clone(),
            _ => panic!("expected text"),
        };
        assert!(text.contains("main.rs"), "Expected main.rs in: {:?}", text);
        assert!(
            !text.contains("readme.txt"),
            "Should not contain readme.txt in: {:?}",
            text
        );
    }

    #[tokio::test]
    async fn find_no_matches() {
        let td = TempDir::new().unwrap();
        let env = make_env(&td);
        env.write_file(
            td.path().join("test.txt").to_str().unwrap(),
            b"content",
            None,
        )
        .await
        .unwrap();

        let tool = FindTool::new(env);
        let result = tool
            .execute(
                "id",
                json!({"pattern": "*.xyz", "path": td.path().to_str().unwrap()}),
                CancellationToken::new(),
                &no_cb(),
            )
            .await
            .unwrap();

        let text = match &result.content[0] {
            Content::Text { text: t, .. } => t.clone(),
            _ => panic!("expected text"),
        };
        assert_eq!(text, "No files found matching pattern");
    }

    #[tokio::test]
    async fn find_respects_gitignore() {
        let td = TempDir::new().unwrap();
        let env = make_env(&td);
        // Create .gitignore
        env.write_file(
            td.path().join(".gitignore").to_str().unwrap(),
            b"ignored.txt\n",
            None,
        )
        .await
        .unwrap();
        env.write_file(
            td.path().join("ignored.txt").to_str().unwrap(),
            b"ignored",
            None,
        )
        .await
        .unwrap();
        env.write_file(
            td.path().join("included.txt").to_str().unwrap(),
            b"included",
            None,
        )
        .await
        .unwrap();

        let tool = FindTool::new(env);
        let result = tool
            .execute(
                "id",
                json!({"pattern": "*.txt", "path": td.path().to_str().unwrap()}),
                CancellationToken::new(),
                &no_cb(),
            )
            .await
            .unwrap();

        let text = match &result.content[0] {
            Content::Text { text: t, .. } => t.clone(),
            _ => panic!("expected text"),
        };
        assert!(
            text.contains("included.txt"),
            "Expected included.txt in: {:?}",
            text
        );
        assert!(
            !text.contains("ignored.txt"),
            "Should not contain ignored.txt in: {:?}",
            text
        );
    }

    #[tokio::test]
    async fn schema_valid() {
        let td = TempDir::new().unwrap();
        let tool = FindTool::new(make_env(&td));
        let schema = tool.schema();
        assert_eq!(schema.name, "find");
        let required = schema
            .parameters
            .get("required")
            .unwrap()
            .as_array()
            .unwrap();
        assert!(required.iter().any(|v| v.as_str() == Some("pattern")));
    }
}
