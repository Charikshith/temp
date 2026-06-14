//! Prompt template loading and formatting.
//!
//! Faithfully ports `packages/agent/src/harness/prompt-templates.ts`.
//! Templates are loaded from directories (direct `.md` children, non-recursively)
//! or explicit `.md` file paths.

use std::sync::Arc;

use crate::harness::agent_harness::PromptTemplate;
use crate::harness::env::{ExecutionEnv, FileErrorCode, FileInfo, FileKind};

// ---------------------------------------------------------------------------
// Diagnostics
// ---------------------------------------------------------------------------

/// Stable diagnostic code emitted during template loading.
/// Ports `PromptTemplateDiagnosticCode`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PromptTemplateDiagnosticCode {
    FileInfoFailed,
    ListFailed,
    ReadFailed,
    ParseFailed,
}

/// Warning produced while loading prompt templates.
/// Ports `PromptTemplateDiagnostic`.
#[derive(Debug, Clone, PartialEq)]
pub struct PromptTemplateDiagnostic {
    pub kind: &'static str,
    pub code: PromptTemplateDiagnosticCode,
    pub message: String,
    pub path: String,
}

impl PromptTemplateDiagnostic {
    fn warning(
        code: PromptTemplateDiagnosticCode,
        message: impl Into<String>,
        path: impl Into<String>,
    ) -> Self {
        PromptTemplateDiagnostic {
            kind: "warning",
            code,
            message: message.into(),
            path: path.into(),
        }
    }
}

// ---------------------------------------------------------------------------
// Path helpers (mirrors prompt-templates.ts)
// ---------------------------------------------------------------------------

fn basename_env_path(path: &str) -> String {
    let normalized = path.trim_end_matches('/');
    match normalized.rfind('/') {
        None => normalized.to_string(),
        Some(i) => normalized[i + 1..].to_string(),
    }
}

// ---------------------------------------------------------------------------
// Frontmatter parsing (same logic as skills.rs)
// ---------------------------------------------------------------------------

fn parse_frontmatter(content: &str) -> Result<(serde_yaml::Value, String), String> {
    let normalized = content.replace("\r\n", "\n").replace('\r', "\n");
    if !normalized.starts_with("---") {
        return Ok((serde_yaml::Value::Mapping(Default::default()), normalized));
    }
    let end_index = match normalized[3..].find("\n---") {
        Some(i) => i + 3,
        None => return Ok((serde_yaml::Value::Mapping(Default::default()), normalized)),
    };
    let yaml_string = &normalized[4..end_index];
    let body = normalized[end_index + 4..].trim().to_string();
    let value: serde_yaml::Value = serde_yaml::from_str(yaml_string).map_err(|e| e.to_string())?;
    let fm = match value {
        serde_yaml::Value::Null => serde_yaml::Value::Mapping(Default::default()),
        other => other,
    };
    Ok((fm, body))
}

// ---------------------------------------------------------------------------
// Symlink resolution (same logic as skills.rs)
// ---------------------------------------------------------------------------

async fn resolve_kind(
    env: &Arc<dyn ExecutionEnv>,
    info: &FileInfo,
    diagnostics: &mut Vec<PromptTemplateDiagnostic>,
) -> Option<FileKind> {
    if info.kind == FileKind::File || info.kind == FileKind::Directory {
        return Some(info.kind);
    }
    let canonical = env.canonical_path(&info.path).await;
    let canonical = match canonical {
        Ok(p) => p,
        Err(e) => {
            if e.code != FileErrorCode::NotFound {
                diagnostics.push(PromptTemplateDiagnostic::warning(
                    PromptTemplateDiagnosticCode::FileInfoFailed,
                    e.to_string(),
                    &info.path,
                ));
            }
            return None;
        }
    };
    let target = env.file_info(&canonical).await;
    match target {
        Ok(ti) => {
            if ti.kind == FileKind::File || ti.kind == FileKind::Directory {
                Some(ti.kind)
            } else {
                None
            }
        }
        Err(e) => {
            if e.code != FileErrorCode::NotFound {
                diagnostics.push(PromptTemplateDiagnostic::warning(
                    PromptTemplateDiagnosticCode::FileInfoFailed,
                    e.to_string(),
                    &info.path,
                ));
            }
            None
        }
    }
}

// ---------------------------------------------------------------------------
// Single-file loading
// ---------------------------------------------------------------------------

async fn load_template_from_file(
    env: &Arc<dyn ExecutionEnv>,
    file_path: &str,
) -> (Option<PromptTemplate>, Vec<PromptTemplateDiagnostic>) {
    let mut diagnostics = Vec::new();

    let raw = match env.read_text_file(file_path, None).await {
        Err(e) => {
            diagnostics.push(PromptTemplateDiagnostic::warning(
                PromptTemplateDiagnosticCode::ReadFailed,
                e.to_string(),
                file_path,
            ));
            return (None, diagnostics);
        }
        Ok(t) => t,
    };

    let (fm_value, body) = match parse_frontmatter(&raw) {
        Err(e) => {
            diagnostics.push(PromptTemplateDiagnostic::warning(
                PromptTemplateDiagnosticCode::ParseFailed,
                e,
                file_path,
            ));
            return (None, diagnostics);
        }
        Ok(pair) => pair,
    };

    // Description: from frontmatter or first non-empty line (truncated to 60 chars).
    // Ports prompt-templates.ts:150-156.
    let mut description = fm_value
        .get("description")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    if description.is_empty() {
        if let Some(first_line) = body.lines().find(|l| !l.trim().is_empty()) {
            if first_line.len() > 60 {
                description = format!("{}...", &first_line[..60]);
            } else {
                description = first_line.to_string();
            }
        }
    }

    let name_with_ext = basename_env_path(file_path);
    let name = name_with_ext
        .strip_suffix(".md")
        .or_else(|| name_with_ext.strip_suffix(".MD"))
        .unwrap_or(&name_with_ext)
        .to_string();

    let template = PromptTemplate {
        name,
        description: Some(description).filter(|d| !d.is_empty()),
        content: body,
    };
    (Some(template), diagnostics)
}

// ---------------------------------------------------------------------------
// Directory loading (non-recursive: direct `.md` children only)
// ---------------------------------------------------------------------------

async fn load_templates_from_dir(
    env: &Arc<dyn ExecutionEnv>,
    dir: &str,
) -> (Vec<PromptTemplate>, Vec<PromptTemplateDiagnostic>) {
    let mut templates = Vec::new();
    let mut diagnostics = Vec::new();

    let entries = match env.list_dir(dir, None).await {
        Err(e) => {
            diagnostics.push(PromptTemplateDiagnostic::warning(
                PromptTemplateDiagnosticCode::ListFailed,
                e.to_string(),
                dir,
            ));
            return (templates, diagnostics);
        }
        Ok(e) => e
            .into_iter()
            .map(|mut fi| {
                fi.path = fi.path.replace('\\', "/");
                fi
            })
            .collect::<Vec<_>>(),
    };

    let mut sorted = entries;
    sorted.sort_by(|a, b| a.name.cmp(&b.name));

    for entry in sorted {
        let mut tmp_diags = Vec::new();
        let kind = resolve_kind(env, &entry, &mut tmp_diags).await;
        diagnostics.extend(tmp_diags);
        if kind != Some(FileKind::File) {
            continue;
        }
        if !entry.name.ends_with(".md") && !entry.name.ends_with(".MD") {
            continue;
        }
        let (tmpl, diags) = load_template_from_file(env, &entry.path).await;
        if let Some(t) = tmpl {
            templates.push(t);
        }
        diagnostics.extend(diags);
    }

    (templates, diagnostics)
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// Load prompt templates from one or more paths (directories or explicit `.md` files).
/// Ports `loadPromptTemplates`.
pub async fn load_prompt_templates(
    env: Arc<dyn ExecutionEnv>,
    paths: &[String],
) -> (Vec<PromptTemplate>, Vec<PromptTemplateDiagnostic>) {
    let mut templates = Vec::new();
    let mut diagnostics = Vec::new();

    for path in paths {
        let info = match env.file_info(path).await {
            Err(e) => {
                if e.code != FileErrorCode::NotFound {
                    diagnostics.push(PromptTemplateDiagnostic::warning(
                        PromptTemplateDiagnosticCode::FileInfoFailed,
                        e.to_string(),
                        path.as_str(),
                    ));
                }
                continue;
            }
            Ok(fi) => fi,
        };

        let mut tmp_diags = Vec::new();
        let kind = resolve_kind(&env, &info, &mut tmp_diags).await;
        diagnostics.extend(tmp_diags);

        match kind {
            Some(FileKind::Directory) => {
                let (ts, ds) = load_templates_from_dir(&env, &info.path).await;
                templates.extend(ts);
                diagnostics.extend(ds);
            }
            Some(FileKind::File) if info.name.ends_with(".md") || info.name.ends_with(".MD") => {
                let (tmpl, diags) = load_template_from_file(&env, &info.path).await;
                if let Some(t) = tmpl {
                    templates.push(t);
                }
                diagnostics.extend(diags);
            }
            _ => {}
        }
    }

    (templates, diagnostics)
}

// ---------------------------------------------------------------------------
// Argument parsing + substitution
// ---------------------------------------------------------------------------

/// Parse a shell-style argument string (single and double quotes).
/// Ports `parseCommandArgs`.
pub fn parse_command_args(args_string: &str) -> Vec<String> {
    let mut args = Vec::new();
    let mut current = String::new();
    let mut in_quote: Option<char> = None;
    let chars: Vec<char> = args_string.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let ch = chars[i];
        if let Some(q) = in_quote {
            if ch == q {
                in_quote = None;
            } else {
                current.push(ch);
            }
        } else if ch == '"' || ch == '\'' {
            in_quote = Some(ch);
        } else if ch == ' ' || ch == '\t' {
            if !current.is_empty() {
                args.push(std::mem::take(&mut current));
            }
        } else {
            current.push(ch);
        }
        i += 1;
    }
    if !current.is_empty() {
        args.push(current);
    }
    args
}

/// Substitute template placeholders (`$1`, `$@`, `$ARGUMENTS`, `${@:N}`, `${@:N:L}`).
/// Ports `substituteArgs`.
///
/// Order matches pi (`prompt-templates.ts`): a SINGLE-PASS `$N` substitution
/// FIRST (each `$N` token replaced with the Nth arg; substituted text is NOT
/// re-scanned), then `${@:N}`/`${@:N:L}`, then `$ARGUMENTS`/`$@`.
pub fn substitute_args(content: &str, args: &[String]) -> String {
    let all_args = args.join(" ");

    // $N (positional) — single pass, FIRST.
    let mut result = regex_replace_positional(content, args);

    // ${@:N} and ${@:N:L}
    result = regex_replace_all_at_slice(&result, args);

    // $ARGUMENTS and $@ (literal string replacements) — LAST.
    result = result.replace("$ARGUMENTS", &all_args);
    result = result.replace("$@", &all_args);

    result
}

/// Replace `${@:N}` and `${@:N:L}` patterns.
fn regex_replace_all_at_slice(content: &str, args: &[String]) -> String {
    let mut out = String::new();
    let mut remaining = content;
    while let Some(start) = remaining.find("${@:") {
        out.push_str(&remaining[..start]);
        let after = &remaining[start + 4..]; // after "${@:"
                                             // Find closing `}`
        if let Some(end) = after.find('}') {
            let inner = &after[..end];
            let replacement = if let Some(colon) = inner.find(':') {
                let start_str = &inner[..colon];
                let length_str = &inner[colon + 1..];
                if let Ok(n) = start_str.parse::<usize>() {
                    let mut start_idx = n.saturating_sub(1);
                    if start_idx >= args.len() {
                        start_idx = args.len();
                    }
                    if let Ok(l) = length_str.parse::<usize>() {
                        args[start_idx..args.len().min(start_idx + l)].join(" ")
                    } else {
                        args[start_idx..].join(" ")
                    }
                } else {
                    String::new()
                }
            } else if let Ok(n) = inner.parse::<usize>() {
                let start_idx = n.saturating_sub(1).min(args.len());
                args[start_idx..].join(" ")
            } else {
                String::new()
            };
            out.push_str(&replacement);
            remaining = &after[end + 1..];
        } else {
            // No closing brace — emit literal and stop
            out.push_str("${@:");
            remaining = after;
            break;
        }
    }
    out.push_str(remaining);
    out
}

/// Replace `$N` (1-indexed positional) patterns.
fn regex_replace_positional(content: &str, args: &[String]) -> String {
    let mut out = String::new();
    let chars: Vec<char> = content.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        if chars[i] == '$' {
            let mut j = i + 1;
            while j < chars.len() && chars[j].is_ascii_digit() {
                j += 1;
            }
            if j > i + 1 {
                let num_str: String = chars[i + 1..j].iter().collect();
                if let Ok(n) = num_str.parse::<usize>() {
                    let value = if n == 0 || n > args.len() {
                        String::new()
                    } else {
                        args[n - 1].clone()
                    };
                    out.push_str(&value);
                    i = j;
                    continue;
                }
            }
            out.push('$');
            i += 1;
        } else {
            out.push(chars[i]);
            i += 1;
        }
    }
    out
}

/// Format a prompt template invocation with positional arguments.
/// Ports `formatPromptTemplateInvocation`.
pub fn format_prompt_template_invocation(template: &PromptTemplate, args: &[String]) -> String {
    substitute_args(&template.content, args)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::harness::env::LocalExecutionEnv;
    use std::fs;
    use tempfile::TempDir;

    fn local_env() -> Arc<dyn ExecutionEnv> {
        Arc::new(LocalExecutionEnv::new("/"))
    }

    fn to_fwd(path: &std::path::Path) -> String {
        path.to_string_lossy().replace('\\', "/")
    }

    // ── parse_command_args ───────────────────────────────────────────────────

    #[test]
    fn parse_command_args_simple() {
        assert_eq!(parse_command_args("foo bar baz"), vec!["foo", "bar", "baz"]);
    }

    #[test]
    fn parse_command_args_double_quotes() {
        assert_eq!(
            parse_command_args("\"hello world\" foo"),
            vec!["hello world", "foo"]
        );
    }

    #[test]
    fn parse_command_args_single_quotes() {
        assert_eq!(
            parse_command_args("'hello world' foo"),
            vec!["hello world", "foo"]
        );
    }

    // ── substitute_args ──────────────────────────────────────────────────────

    #[test]
    fn substitute_positional() {
        assert_eq!(
            substitute_args("Hello $1!", &["World".to_string()]),
            "Hello World!"
        );
    }

    #[test]
    fn substitute_positional_value_is_not_re_substituted() {
        // pi (prompt-templates.ts) substitutes `$N` FIRST in a single pass, so an
        // arg VALUE that itself contains a `$N` literal must NOT be re-substituted.
        // Template `"got: $1"` with args `["$2", "safe"]` → `"got: $2"` (literal),
        // NOT re-expanded to "got: safe".
        let args = vec!["$2".to_string(), "safe".to_string()];
        assert_eq!(substitute_args("got: $1", &args), "got: $2");
    }

    #[test]
    fn substitute_all_args() {
        let args = vec!["a".to_string(), "b".to_string()];
        assert_eq!(substitute_args("$@", &args), "a b");
        assert_eq!(substitute_args("$ARGUMENTS", &args), "a b");
    }

    #[test]
    fn substitute_slice() {
        let args = vec!["a".to_string(), "b".to_string(), "c".to_string()];
        assert_eq!(substitute_args("${@:2}", &args), "b c");
        assert_eq!(substitute_args("${@:2:1}", &args), "b");
    }

    #[test]
    fn substitute_missing_positional_is_empty() {
        assert_eq!(substitute_args("$3", &["a".to_string()]), "");
    }

    // ── format_prompt_template_invocation ───────────────────────────────────

    #[test]
    fn format_template_invocation_basic() {
        let t = PromptTemplate {
            name: "greet".to_string(),
            description: Some("Greets".to_string()),
            content: "Hello $1!".to_string(),
        };
        assert_eq!(
            format_prompt_template_invocation(&t, &["World".to_string()]),
            "Hello World!"
        );
    }

    // ── load_prompt_templates ────────────────────────────────────────────────

    #[tokio::test]
    async fn load_templates_from_directory() {
        let tmp = TempDir::new().unwrap();
        fs::write(
            tmp.path().join("greet.md"),
            "---\ndescription: Greets the user\n---\nHello $1!",
        )
        .unwrap();
        fs::write(tmp.path().join("farewell.md"), "Goodbye $1!").unwrap();

        let env = local_env();
        let paths = vec![to_fwd(tmp.path())];
        let (templates, diagnostics) = load_prompt_templates(env, &paths).await;
        assert_eq!(templates.len(), 2, "diagnostics: {:?}", diagnostics);
        // Sorted alphabetically
        assert_eq!(templates[0].name, "farewell");
        assert_eq!(templates[1].name, "greet");
        assert_eq!(
            templates[1].description,
            Some("Greets the user".to_string())
        );
    }

    #[tokio::test]
    async fn load_templates_description_from_first_line() {
        let tmp = TempDir::new().unwrap();
        fs::write(
            tmp.path().join("help.md"),
            "This is the first line.\nMore content.",
        )
        .unwrap();

        let env = local_env();
        let paths = vec![to_fwd(tmp.path())];
        let (templates, _) = load_prompt_templates(env, &paths).await;
        assert_eq!(templates.len(), 1);
        assert_eq!(
            templates[0].description,
            Some("This is the first line.".to_string())
        );
    }

    #[tokio::test]
    async fn load_templates_missing_path_skipped() {
        let env = local_env();
        let paths = vec!["/no/such/path/anywhere".to_string()];
        let (templates, diagnostics) = load_prompt_templates(env, &paths).await;
        assert!(templates.is_empty());
        assert!(diagnostics.is_empty());
    }
}
