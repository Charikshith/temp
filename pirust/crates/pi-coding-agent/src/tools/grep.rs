//! Grep tool — port of core/tools/grep.ts (pure Rust impl, no ripgrep binary)

use std::sync::Arc;

use async_trait::async_trait;
use pi_agent::{
    AgentTool, AgentToolResult, AgentToolUpdateCallback, FileSystem, LocalExecutionEnv, ToolError,
    ToolExecutionMode,
};
use pi_ai::{Content, ToolSchema};
use regex::RegexBuilder;
use serde_json::{json, Value};
use tokio_util::sync::CancellationToken;

use super::truncate::{format_size, truncate_head, truncate_line, DEFAULT_MAX_BYTES};

const DEFAULT_LIMIT: usize = 100;

pub struct GrepTool {
    env: Arc<LocalExecutionEnv>,
}

impl GrepTool {
    pub fn new(env: Arc<LocalExecutionEnv>) -> Self {
        Self { env }
    }
}

/// Walk a directory respecting .gitignore, calling the callback for each file.
fn walk_files(
    dir: &std::path::Path,
    glob_pattern: Option<&str>,
    callback: &mut dyn FnMut(&std::path::Path),
) {
    let mut builder = ignore::WalkBuilder::new(dir);
    builder.hidden(false); // include dotfiles
    builder.require_git(false); // respect .gitignore even outside a git repo

    if let Some(glob) = glob_pattern {
        let mut override_builder = ignore::overrides::OverrideBuilder::new(dir);
        let _ = override_builder.add(glob);
        if let Ok(overrides) = override_builder.build() {
            builder.overrides(overrides);
        }
    }

    for entry in builder.build().flatten() {
        let path = entry.path();
        if path.is_file() {
            callback(path);
        }
    }
}

fn search_file(
    path: &std::path::Path,
    re: &regex::Regex,
    context_lines: usize,
    search_root: &std::path::Path,
    is_directory: bool,
) -> Vec<String> {
    let content = match std::fs::read_to_string(path) {
        Ok(c) => c,
        Err(_) => return vec![],
    };

    let relative_path = if is_directory {
        path.strip_prefix(search_root)
            .map(|p| p.to_string_lossy().replace('\\', "/"))
            .unwrap_or_else(|_| {
                path.file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_default()
            })
    } else {
        path.file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default()
    };

    let lines: Vec<&str> = content.lines().collect();
    let mut results: Vec<String> = Vec::new();

    for (i, line) in lines.iter().enumerate() {
        if re.is_match(line) {
            let line_num = i + 1;
            let start = if context_lines > 0 {
                i.saturating_sub(context_lines)
            } else {
                i
            };
            let end = if context_lines > 0 {
                (i + context_lines + 1).min(lines.len())
            } else {
                i + 1
            };

            for (j, ctx_line) in lines.iter().enumerate().take(end).skip(start) {
                let ln = j + 1;
                let raw_line = ctx_line.replace('\r', "");
                let (truncated_line, _) = truncate_line(&raw_line, None);
                if j == i {
                    results.push(format!("{}:{}: {}", relative_path, ln, truncated_line));
                } else {
                    results.push(format!("{}-{}- {}", relative_path, ln, truncated_line));
                }
            }
            let _ = line_num; // suppress unused warning
        }
    }

    results
}

#[async_trait]
impl AgentTool for GrepTool {
    fn name(&self) -> &str {
        "grep"
    }

    fn schema(&self) -> ToolSchema {
        ToolSchema {
            name: "grep".into(),
            description: format!(
                "Search file contents for a pattern. Returns matching lines with file paths and line numbers. \
                Respects .gitignore. Output is truncated to {} matches or {}KB (whichever is hit first). \
                Long lines are truncated to 500 chars.",
                DEFAULT_LIMIT,
                DEFAULT_MAX_BYTES / 1024
            ),
            parameters: json!({
                "type": "object",
                "properties": {
                    "pattern": {
                        "type": "string",
                        "description": "Search pattern (regex or literal string)"
                    },
                    "path": {
                        "type": "string",
                        "description": "Directory or file to search (default: current directory)"
                    },
                    "glob": {
                        "type": "string",
                        "description": "Filter files by glob pattern, e.g. '*.ts' or '**/*.spec.ts'"
                    },
                    "ignoreCase": {
                        "type": "boolean",
                        "description": "Case-insensitive search (default: false)"
                    },
                    "literal": {
                        "type": "boolean",
                        "description": "Treat pattern as literal string instead of regex (default: false)"
                    },
                    "context": {
                        "type": "number",
                        "description": "Number of lines to show before and after each match (default: 0)"
                    },
                    "limit": {
                        "type": "number",
                        "description": "Maximum number of matches to return (default: 100)"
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
        let glob_pattern = args.get("glob").and_then(|v| v.as_str());
        let ignore_case = args
            .get("ignoreCase")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let literal = args
            .get("literal")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let context_lines = args
            .get("context")
            .and_then(|v| v.as_u64())
            .map(|n| n as usize)
            .unwrap_or(0);
        let effective_limit = args
            .get("limit")
            .and_then(|v| v.as_u64())
            .map(|n| n as usize)
            .unwrap_or(DEFAULT_LIMIT);

        let pattern_str = if literal {
            regex::escape(pattern)
        } else {
            pattern.to_string()
        };

        let re = RegexBuilder::new(&pattern_str)
            .case_insensitive(ignore_case)
            .build()
            .map_err(|e| ToolError::Execution(format!("Invalid regex pattern: {}", e)))?;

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

        let is_directory = search_path.is_dir();
        let mut output_lines: Vec<String> = Vec::new();
        let mut match_count = 0;
        let mut match_limit_reached = false;

        if is_directory {
            let mut file_results: Vec<Vec<String>> = Vec::new();

            walk_files(&search_path, glob_pattern, &mut |path| {
                if cancel.is_cancelled() {
                    return;
                }
                let results = search_file(path, &re, context_lines, &search_path, true);
                if !results.is_empty() {
                    file_results.push(results);
                }
            });

            'outer: for results in file_results {
                for line in results {
                    if match_count >= effective_limit {
                        match_limit_reached = true;
                        break 'outer;
                    }
                    output_lines.push(line);
                    match_count += 1;
                }
            }
        } else {
            let results = search_file(
                &search_path,
                &re,
                context_lines,
                search_path.parent().unwrap_or(&search_path),
                false,
            );
            for line in results {
                if match_count >= effective_limit {
                    match_limit_reached = true;
                    break;
                }
                output_lines.push(line);
                match_count += 1;
            }
        }

        if match_count == 0 {
            return Ok(AgentToolResult {
                content: vec![Content::text("No matches found")],
                details: Value::Null,
                terminate: false,
            });
        }

        let raw_output = output_lines.join("\n");
        let truncation = truncate_head(&raw_output, Some(usize::MAX), None);
        let mut output = truncation.content.clone();

        let mut notices: Vec<String> = Vec::new();
        if match_limit_reached {
            notices.push(format!(
                "{} matches limit reached. Use limit={} for more, or refine pattern",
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
    async fn grep_finds_pattern() {
        let td = TempDir::new().unwrap();
        let env = make_env(&td);
        let file = td.path().join("test.txt");
        env.write_file(
            file.to_str().unwrap(),
            b"hello world\nfoo bar\nhello again",
            None,
        )
        .await
        .unwrap();

        let tool = GrepTool::new(Arc::clone(&env));
        let result = tool
            .execute(
                "id",
                json!({"pattern": "hello", "path": td.path().to_str().unwrap()}),
                CancellationToken::new(),
                &no_cb(),
            )
            .await
            .unwrap();

        let text = match &result.content[0] {
            Content::Text { text: t, .. } => t.clone(),
            _ => panic!("expected text"),
        };
        assert!(text.contains("hello world"));
        assert!(text.contains("hello again"));
        assert!(!text.contains("foo bar"));
    }

    #[tokio::test]
    async fn grep_no_matches() {
        let td = TempDir::new().unwrap();
        let env = make_env(&td);
        let file = td.path().join("test.txt");
        env.write_file(file.to_str().unwrap(), b"hello world", None)
            .await
            .unwrap();

        let tool = GrepTool::new(env);
        let result = tool
            .execute(
                "id",
                json!({"pattern": "xyz_nonexistent", "path": td.path().to_str().unwrap()}),
                CancellationToken::new(),
                &no_cb(),
            )
            .await
            .unwrap();

        let text = match &result.content[0] {
            Content::Text { text: t, .. } => t.clone(),
            _ => panic!("expected text"),
        };
        assert_eq!(text, "No matches found");
    }

    #[tokio::test]
    async fn grep_case_insensitive() {
        let td = TempDir::new().unwrap();
        let env = make_env(&td);
        let file = td.path().join("test.txt");
        env.write_file(file.to_str().unwrap(), b"HELLO WORLD", None)
            .await
            .unwrap();

        let tool = GrepTool::new(env);
        let result = tool
            .execute(
                "id",
                json!({"pattern": "hello", "path": td.path().to_str().unwrap(), "ignoreCase": true}),
                CancellationToken::new(),
                &no_cb(),
            )
            .await
            .unwrap();

        let text = match &result.content[0] {
            Content::Text { text: t, .. } => t.clone(),
            _ => panic!("expected text"),
        };
        assert!(text.contains("HELLO WORLD"));
    }

    #[tokio::test]
    async fn grep_invalid_regex_errors() {
        let td = TempDir::new().unwrap();
        let tool = GrepTool::new(make_env(&td));
        let result = tool
            .execute(
                "id",
                json!({"pattern": "[invalid"}),
                CancellationToken::new(),
                &no_cb(),
            )
            .await;
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn schema_valid() {
        let td = TempDir::new().unwrap();
        let tool = GrepTool::new(make_env(&td));
        let schema = tool.schema();
        assert_eq!(schema.name, "grep");
        let required = schema
            .parameters
            .get("required")
            .unwrap()
            .as_array()
            .unwrap();
        assert!(required.iter().any(|v| v.as_str() == Some("pattern")));
    }
}
