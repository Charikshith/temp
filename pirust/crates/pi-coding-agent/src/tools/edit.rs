//! Edit tool — port of core/tools/edit.ts and edit-diff.ts

use std::sync::Arc;

use async_trait::async_trait;
use pi_agent::{
    AgentTool, AgentToolResult, AgentToolUpdateCallback, FileSystem, LocalExecutionEnv, ToolError,
    ToolExecutionMode,
};
use pi_ai::{Content, ToolSchema};
use serde_json::{json, Value};
use tokio_util::sync::CancellationToken;

pub struct EditTool {
    env: Arc<LocalExecutionEnv>,
}

impl EditTool {
    pub fn new(env: Arc<LocalExecutionEnv>) -> Self {
        Self { env }
    }
}

// --- Edit diff logic (port of edit-diff.ts) ---

fn detect_line_ending(content: &str) -> &'static str {
    let crlf_idx = content.find("\r\n");
    let lf_idx = content.find('\n');
    match (crlf_idx, lf_idx) {
        (Some(c), Some(l)) if c < l => "\r\n",
        _ => "\n",
    }
}

fn normalize_to_lf(text: &str) -> String {
    text.replace("\r\n", "\n").replace('\r', "\n")
}

fn restore_line_endings(text: &str, ending: &str) -> String {
    if ending == "\r\n" {
        text.replace('\n', "\r\n")
    } else {
        text.to_string()
    }
}

fn strip_bom(content: &str) -> (String, String) {
    if let Some(stripped) = content.strip_prefix('\u{FEFF}') {
        ("\u{FEFF}".to_string(), stripped.to_string())
    } else {
        (String::new(), content.to_string())
    }
}

/// Map a single character to its ASCII-normalized form for fuzzy matching.
/// Ports the smart-quote / dash / special-space mappings of edit-diff.ts
/// `normalizeForFuzzyMatch` (edit-diff.ts:42-54).
fn normalize_fuzzy_char(c: char) -> char {
    match c {
        // Smart single quotes → '
        // U+2018, U+2019, U+201A, U+201B
        '\u{2018}' | '\u{2019}' | '\u{201A}' | '\u{201B}' => '\'',
        // Smart double quotes → "
        // U+201C, U+201D, U+201E, U+201F
        '\u{201C}' | '\u{201D}' | '\u{201E}' | '\u{201F}' => '"',
        // Various dashes/hyphens → -
        // U+2010 hyphen, U+2011 non-breaking hyphen, U+2012 figure dash,
        // U+2013 en-dash, U+2014 em-dash, U+2015 horizontal bar, U+2212 minus
        '\u{2010}' | '\u{2011}' | '\u{2012}' | '\u{2013}' | '\u{2014}' | '\u{2015}'
        | '\u{2212}' => '-',
        // Special spaces → regular space
        // U+00A0 NBSP, U+2002-U+200A various spaces, U+202F narrow NBSP,
        // U+205F medium math space, U+3000 ideographic space
        '\u{00A0}' | '\u{2002}'..='\u{200A}' | '\u{202F}' | '\u{205F}' | '\u{3000}' => ' ',
        other => other,
    }
}

/// Normalize text for fuzzy matching. Strips trailing whitespace per line, and
/// maps Unicode smart quotes / dashes / special spaces to ASCII equivalents.
/// Ports edit-diff.ts `normalizeForFuzzyMatch` (edit-diff.ts:34-55).
///
/// NOTE(deviation): pi runs `NFKC` first; we omit it to avoid adding the
/// `unicode-normalization` dependency. The explicit char maps below cover the
/// smart-quote/dash/space differences models commonly introduce, which NFKC
/// would not have handled anyway (NFKC leaves curly quotes and en/em dashes
/// unchanged). Decomposable ligatures/compatibility forms are not normalized.
fn normalize_for_fuzzy_match(text: &str) -> String {
    let mapped: String = text.chars().map(normalize_fuzzy_char).collect();
    mapped
        .split('\n')
        .map(|line| line.trim_end())
        .collect::<Vec<_>>()
        .join("\n")
}

fn count_occurrences(content: &str, old_text: &str) -> usize {
    let fuzzy_content = normalize_for_fuzzy_match(content);
    let fuzzy_old = normalize_for_fuzzy_match(old_text);
    if fuzzy_old.is_empty() {
        return 0;
    }
    let mut count = 0;
    let mut start = 0;
    while let Some(idx) = fuzzy_content[start..].find(&fuzzy_old) {
        count += 1;
        start += idx + fuzzy_old.len();
        if start >= fuzzy_content.len() {
            break;
        }
    }
    count
}

fn fuzzy_find(content: &str, old_text: &str) -> Option<(usize, usize)> {
    // Try exact match first
    if let Some(idx) = content.find(old_text) {
        return Some((idx, old_text.len()));
    }
    // Try fuzzy match
    let fuzzy_content = normalize_for_fuzzy_match(content);
    let fuzzy_old = normalize_for_fuzzy_match(old_text);
    fuzzy_content
        .find(&fuzzy_old)
        .map(|idx| (idx, fuzzy_old.len()))
}

struct Edit {
    old_text: String,
    new_text: String,
}

/// Normalize the raw `args` object before parsing. Port of edit.ts
/// `prepareEditArguments` (edit.ts:94-118):
/// - Some models (e.g. Opus 4.6, GLM-5.1) send `edits` as a JSON-encoded string
///   instead of an array; parse it into an array when it decodes to one.
/// - Legacy callers may send top-level `oldText`/`newText` (a single edit); fold
///   that into the `edits` array.
fn prepare_edit_arguments(mut args: Value) -> Value {
    let obj = match args.as_object_mut() {
        Some(o) => o,
        None => return args,
    };

    // Coerce a JSON-string `edits` into an array.
    if let Some(Value::String(s)) = obj.get("edits") {
        if let Ok(parsed) = serde_json::from_str::<Value>(s) {
            if parsed.is_array() {
                obj.insert("edits".to_string(), parsed);
            }
        }
    }

    // Fold legacy top-level oldText/newText into the edits array.
    let legacy_old = obj.get("oldText").and_then(|v| v.as_str());
    let legacy_new = obj.get("newText").and_then(|v| v.as_str());
    if let (Some(old_text), Some(new_text)) = (legacy_old, legacy_new) {
        let legacy_edit = json!({ "oldText": old_text, "newText": new_text });
        let mut edits = match obj.get("edits") {
            Some(Value::Array(arr)) => arr.clone(),
            _ => Vec::new(),
        };
        edits.push(legacy_edit);
        obj.insert("edits".to_string(), Value::Array(edits));
        obj.remove("oldText");
        obj.remove("newText");
    }

    args
}

fn apply_edits(normalized_content: &str, edits: &[Edit], path: &str) -> Result<String, String> {
    let total = edits.len();

    for (i, edit) in edits.iter().enumerate() {
        if edit.old_text.is_empty() {
            return Err(if total == 1 {
                format!("oldText must not be empty in {}.", path)
            } else {
                format!("edits[{}].oldText must not be empty in {}.", i, path)
            });
        }
    }

    let needs_fuzzy = edits
        .iter()
        .any(|edit| normalized_content.find(&edit.old_text).is_none());

    let base_content = if needs_fuzzy {
        normalize_for_fuzzy_match(normalized_content)
    } else {
        normalized_content.to_string()
    };

    struct MatchedEdit {
        edit_index: usize,
        match_index: usize,
        match_length: usize,
        new_text: String,
    }

    let mut matched: Vec<MatchedEdit> = Vec::new();
    for (i, edit) in edits.iter().enumerate() {
        let normalized_old = normalize_to_lf(&edit.old_text);
        let normalized_new = normalize_to_lf(&edit.new_text);

        match fuzzy_find(&base_content, &normalized_old) {
            None => {
                return Err(if total == 1 {
                    format!("Could not find the exact text in {}. The old text must match exactly including all whitespace and newlines.", path)
                } else {
                    format!("Could not find edits[{}] in {}. The oldText must match exactly including all whitespace and newlines.", i, path)
                });
            }
            Some((idx, len)) => {
                let occurrences = count_occurrences(&base_content, &normalized_old);
                if occurrences > 1 {
                    return Err(if total == 1 {
                        format!("Found {} occurrences of the text in {}. The text must be unique. Please provide more context to make it unique.", occurrences, path)
                    } else {
                        format!("Found {} occurrences of edits[{}] in {}. Each oldText must be unique. Please provide more context to make it unique.", occurrences, i, path)
                    });
                }
                matched.push(MatchedEdit {
                    edit_index: i,
                    match_index: idx,
                    match_length: len,
                    new_text: normalized_new,
                });
            }
        }
    }

    // Sort by position and check for overlaps
    matched.sort_by_key(|m| m.match_index);
    for j in 1..matched.len() {
        let prev = &matched[j - 1];
        let curr = &matched[j];
        if prev.match_index + prev.match_length > curr.match_index {
            return Err(format!(
                "edits[{}] and edits[{}] overlap in {}. Merge them into one edit or target disjoint regions.",
                prev.edit_index, curr.edit_index, path
            ));
        }
    }

    // Apply in reverse order
    let mut new_content = base_content.clone();
    for m in matched.iter().rev() {
        new_content = format!(
            "{}{}{}",
            &new_content[..m.match_index],
            m.new_text,
            &new_content[m.match_index + m.match_length..]
        );
    }

    if base_content == new_content {
        return Err(if total == 1 {
            format!(
                "No changes made to {}. The replacement produced identical content.",
                path
            )
        } else {
            format!(
                "No changes made to {}. The replacements produced identical content.",
                path
            )
        });
    }

    Ok(new_content)
}

#[async_trait]
impl AgentTool for EditTool {
    fn name(&self) -> &str {
        "edit"
    }

    fn schema(&self) -> ToolSchema {
        ToolSchema {
            name: "edit".into(),
            description: "Edit a single file using exact text replacement. Every edits[].oldText must match a unique, non-overlapping region of the original file.".into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Path to the file to edit (relative or absolute)"
                    },
                    "edits": {
                        "type": "array",
                        "description": "One or more targeted replacements. Each edit is matched against the original file, not incrementally.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "oldText": {
                                    "type": "string",
                                    "description": "Exact text for one targeted replacement. It must be unique in the original file."
                                },
                                "newText": {
                                    "type": "string",
                                    "description": "Replacement text for this targeted edit."
                                }
                            },
                            "required": ["oldText", "newText"],
                            "additionalProperties": false
                        }
                    }
                },
                "required": ["path", "edits"]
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
        let args = prepare_edit_arguments(args);

        let path = args
            .get("path")
            .and_then(|v| v.as_str())
            .ok_or_else(|| ToolError::Execution("path argument is required".into()))?;

        let edits_val = args
            .get("edits")
            .and_then(|v| v.as_array())
            .ok_or_else(|| ToolError::Execution("edits argument must be an array".into()))?;

        if edits_val.is_empty() {
            return Err(ToolError::Execution(
                "Edit tool input is invalid. edits must contain at least one replacement.".into(),
            ));
        }

        let mut edits: Vec<Edit> = Vec::new();
        for edit_val in edits_val {
            let old_text = edit_val
                .get("oldText")
                .and_then(|v| v.as_str())
                .ok_or_else(|| ToolError::Execution("each edit must have oldText".into()))?;
            let new_text = edit_val
                .get("newText")
                .and_then(|v| v.as_str())
                .ok_or_else(|| ToolError::Execution("each edit must have newText".into()))?;
            edits.push(Edit {
                old_text: old_text.to_string(),
                new_text: new_text.to_string(),
            });
        }

        if cancel.is_cancelled() {
            return Err(ToolError::Aborted);
        }

        let raw_content = self
            .env
            .read_text_file(path, Some(&cancel))
            .await
            .map_err(|e| ToolError::Execution(format!("Could not edit file: {}. {}", path, e)))?;

        if cancel.is_cancelled() {
            return Err(ToolError::Aborted);
        }

        let (bom, content) = strip_bom(&raw_content);
        let original_ending = detect_line_ending(&content);
        let normalized = normalize_to_lf(&content);

        let new_content = apply_edits(&normalized, &edits, path).map_err(ToolError::Execution)?;

        let final_content = format!(
            "{}{}",
            bom,
            restore_line_endings(&new_content, original_ending)
        );

        self.env
            .write_file(path, final_content.as_bytes(), Some(&cancel))
            .await
            .map_err(|e| ToolError::Execution(e.to_string()))?;

        Ok(AgentToolResult {
            content: vec![Content::text(format!(
                "Successfully replaced {} block(s) in {}.",
                edits.len(),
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
    async fn edit_replaces_text() {
        let td = TempDir::new().unwrap();
        let env = make_env(&td);
        let path = td.path().join("file.txt");
        let path_str = path.to_str().unwrap();
        env.write_file(path_str, b"hello world\nfoo bar", None)
            .await
            .unwrap();

        let tool = EditTool::new(Arc::clone(&env));
        let result = tool
            .execute(
                "id",
                json!({
                    "path": path_str,
                    "edits": [{"oldText": "hello world", "newText": "goodbye world"}]
                }),
                CancellationToken::new(),
                &no_cb(),
            )
            .await
            .unwrap();

        let text = match &result.content[0] {
            Content::Text { text: t, .. } => t.clone(),
            _ => panic!("expected text"),
        };
        assert!(text.contains("Successfully replaced"));

        let content = env.read_text_file(path_str, None).await.unwrap();
        assert!(content.contains("goodbye world"));
        assert!(!content.contains("hello world"));
    }

    #[tokio::test]
    async fn edit_errors_on_not_found() {
        let td = TempDir::new().unwrap();
        let env = make_env(&td);
        let path = td.path().join("file.txt");
        let path_str = path.to_str().unwrap();
        env.write_file(path_str, b"foo bar", None).await.unwrap();

        let tool = EditTool::new(Arc::clone(&env));
        let result = tool
            .execute(
                "id",
                json!({
                    "path": path_str,
                    "edits": [{"oldText": "nonexistent text", "newText": "replacement"}]
                }),
                CancellationToken::new(),
                &no_cb(),
            )
            .await;
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn edit_multiple_blocks() {
        let td = TempDir::new().unwrap();
        let env = make_env(&td);
        let path = td.path().join("file.txt");
        let path_str = path.to_str().unwrap();
        env.write_file(path_str, b"aaa\nbbb\nccc", None)
            .await
            .unwrap();

        let tool = EditTool::new(Arc::clone(&env));
        tool.execute(
            "id",
            json!({
                "path": path_str,
                "edits": [
                    {"oldText": "aaa", "newText": "AAA"},
                    {"oldText": "ccc", "newText": "CCC"}
                ]
            }),
            CancellationToken::new(),
            &no_cb(),
        )
        .await
        .unwrap();

        let content = env.read_text_file(path_str, None).await.unwrap();
        assert!(content.contains("AAA"));
        assert!(content.contains("bbb"));
        assert!(content.contains("CCC"));
    }

    #[tokio::test]
    async fn edit_accepts_edits_as_json_string() {
        // Some models (e.g. Opus 4.6, GLM-5.1) send `edits` as a JSON-encoded
        // string instead of an array. Port of edit.ts prepareEditArguments.
        let td = TempDir::new().unwrap();
        let env = make_env(&td);
        let path = td.path().join("file.txt");
        let path_str = path.to_str().unwrap();
        env.write_file(path_str, b"alpha beta", None).await.unwrap();

        let tool = EditTool::new(Arc::clone(&env));
        let result = tool
            .execute(
                "id",
                json!({
                    "path": path_str,
                    "edits": "[{\"oldText\":\"alpha\",\"newText\":\"omega\"}]"
                }),
                CancellationToken::new(),
                &no_cb(),
            )
            .await
            .unwrap();

        let text = match &result.content[0] {
            Content::Text { text: t, .. } => t.clone(),
            _ => panic!("expected text"),
        };
        assert!(text.contains("Successfully replaced"));

        let content = env.read_text_file(path_str, None).await.unwrap();
        assert!(content.contains("omega beta"), "got: {content:?}");
    }

    #[tokio::test]
    async fn edit_fuzzy_matches_smart_quote() {
        // File has an ASCII apostrophe; oldText uses a Unicode "smart" right
        // single quote (U+2019). Port of edit-diff.ts normalizeForFuzzyMatch.
        let td = TempDir::new().unwrap();
        let env = make_env(&td);
        let path = td.path().join("file.txt");
        let path_str = path.to_str().unwrap();
        env.write_file(path_str, b"it's a test", None)
            .await
            .unwrap();

        let tool = EditTool::new(Arc::clone(&env));
        let result = tool
            .execute(
                "id",
                json!({
                    "path": path_str,
                    // U+2019 RIGHT SINGLE QUOTATION MARK in the oldText
                    "edits": [{"oldText": "it\u{2019}s a test", "newText": "done"}]
                }),
                CancellationToken::new(),
                &no_cb(),
            )
            .await
            .unwrap();

        let text = match &result.content[0] {
            Content::Text { text: t, .. } => t.clone(),
            _ => panic!("expected text"),
        };
        assert!(text.contains("Successfully replaced"), "got: {text:?}");

        let content = env.read_text_file(path_str, None).await.unwrap();
        assert!(content.contains("done"), "got: {content:?}");
    }

    #[tokio::test]
    async fn edit_fuzzy_matches_unicode_dash_and_space() {
        // File has an ASCII hyphen and regular space; oldText uses an en-dash
        // (U+2013) and a non-breaking space (U+00A0).
        let td = TempDir::new().unwrap();
        let env = make_env(&td);
        let path = td.path().join("file.txt");
        let path_str = path.to_str().unwrap();
        env.write_file(path_str, b"a - b c", None).await.unwrap();

        let tool = EditTool::new(Arc::clone(&env));
        tool.execute(
            "id",
            json!({
                "path": path_str,
                // U+2013 EN DASH and U+00A0 NBSP in the oldText
                "edits": [{"oldText": "a \u{2013} b\u{00A0}c", "newText": "z"}]
            }),
            CancellationToken::new(),
            &no_cb(),
        )
        .await
        .unwrap();

        let content = env.read_text_file(path_str, None).await.unwrap();
        assert_eq!(content, "z", "got: {content:?}");
    }

    #[tokio::test]
    async fn schema_valid() {
        let td = TempDir::new().unwrap();
        let tool = EditTool::new(make_env(&td));
        let schema = tool.schema();
        assert_eq!(schema.name, "edit");
        let required = schema
            .parameters
            .get("required")
            .unwrap()
            .as_array()
            .unwrap();
        let fields: Vec<_> = required.iter().filter_map(|v| v.as_str()).collect();
        assert!(fields.contains(&"path"));
        assert!(fields.contains(&"edits"));
    }
}
