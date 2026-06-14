//! Compaction utilities: file-operation extraction + conversation serialization.
//!
//! Faithful port of `harness/compaction/utils.ts`: the `FileOperations`
//! accumulator, `extract_file_ops_from_message`, `compute_file_lists`,
//! `format_file_operations`, and `serialize_conversation`.

use std::collections::BTreeSet;

use pi_ai::{Content, Message};

use crate::messages::AgentMessage;

/// File paths touched by a session branch or compaction range.
///
/// Ports the TS `FileOperations` interface. `BTreeSet` keeps the sets sorted so
/// `compute_file_lists` (which sorts) is deterministic without an extra sort.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FileOperations {
    /// Files read but not necessarily modified.
    pub read: BTreeSet<String>,
    /// Files written by full-file write operations.
    pub written: BTreeSet<String>,
    /// Files modified by edit operations.
    pub edited: BTreeSet<String>,
}

/// Create an empty file-operation accumulator. Ports `createFileOps`.
pub fn create_file_ops() -> FileOperations {
    FileOperations::default()
}

/// Add file operations from assistant tool calls to an accumulator.
/// Faithful port of `extractFileOpsFromMessage` (utils.ts:24–51).
///
/// Only `assistant` messages contribute; each `toolCall` whose arguments carry a
/// string `path` is recorded under read/write/edit by tool name.
pub fn extract_file_ops_from_message(message: &AgentMessage, file_ops: &mut FileOperations) {
    let assistant = match message {
        AgentMessage::Assistant(a) => a,
        _ => return,
    };
    for block in &assistant.content {
        let tool_call = match block {
            Content::ToolCall(tc) => tc,
            _ => continue,
        };
        let path = match tool_call.arguments.get("path").and_then(|v| v.as_str()) {
            Some(p) => p.to_string(),
            None => continue,
        };
        match tool_call.name.as_str() {
            "read" => {
                file_ops.read.insert(path);
            }
            "write" => {
                file_ops.written.insert(path);
            }
            "edit" => {
                file_ops.edited.insert(path);
            }
            _ => {}
        }
    }
}

/// Compute sorted read-only and modified file lists from accumulated operations.
/// Faithful port of `computeFileLists` (utils.ts:53–59): a file appearing in
/// edited/written is "modified"; reads are filtered to those NOT modified.
pub fn compute_file_lists(file_ops: &FileOperations) -> (Vec<String>, Vec<String>) {
    let mut modified: BTreeSet<String> = BTreeSet::new();
    modified.extend(file_ops.edited.iter().cloned());
    modified.extend(file_ops.written.iter().cloned());

    let read_files: Vec<String> = file_ops
        .read
        .iter()
        .filter(|f| !modified.contains(*f))
        .cloned()
        .collect();
    let modified_files: Vec<String> = modified.into_iter().collect();
    (read_files, modified_files)
}

/// Format file lists as summary metadata tags. Faithful port of
/// `formatFileOperations` (utils.ts:62–72).
pub fn format_file_operations(read_files: &[String], modified_files: &[String]) -> String {
    let mut sections: Vec<String> = Vec::new();
    if !read_files.is_empty() {
        sections.push(format!(
            "<read-files>\n{}\n</read-files>",
            read_files.join("\n")
        ));
    }
    if !modified_files.is_empty() {
        sections.push(format!(
            "<modified-files>\n{}\n</modified-files>",
            modified_files.join("\n")
        ));
    }
    if sections.is_empty() {
        return String::new();
    }
    format!("\n\n{}", sections.join("\n\n"))
}

const TOOL_RESULT_MAX_CHARS: usize = 2000;

/// Serialize a value to JSON, mirroring TS `safeJsonStringify`.
fn safe_json_stringify(value: &serde_json::Value) -> String {
    serde_json::to_string(value).unwrap_or_else(|_| "[unserializable]".to_string())
}

/// Truncate text to `max_chars`, appending a notice. Ports `truncateForSummary`.
///
/// Note: pi slices by JS code units; we slice by byte length at a char boundary to
/// avoid panics. The reported "more characters" count uses character count.
fn truncate_for_summary(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.to_string();
    }
    let kept: String = text.chars().take(max_chars).collect();
    let truncated_chars = text.chars().count() - max_chars;
    format!("{kept}\n\n[... {truncated_chars} more characters truncated]")
}

/// Serialize LLM messages to plain text for summarization prompts.
/// Faithful port of `serializeConversation` (utils.ts:91–144).
pub fn serialize_conversation(messages: &[Message]) -> String {
    let mut parts: Vec<String> = Vec::new();

    for msg in messages {
        match msg {
            Message::User(u) => {
                let content = text_content(&u.content);
                if !content.is_empty() {
                    parts.push(format!("[User]: {content}"));
                }
            }
            Message::Assistant(a) => {
                let mut text_parts: Vec<String> = Vec::new();
                let mut thinking_parts: Vec<String> = Vec::new();
                let mut tool_calls: Vec<String> = Vec::new();
                for block in &a.content {
                    match block {
                        Content::Text { text, .. } => text_parts.push(text.clone()),
                        Content::Thinking { thinking, .. } => thinking_parts.push(thinking.clone()),
                        Content::ToolCall(tc) => {
                            let args_str = match tc.arguments.as_object() {
                                Some(map) => map
                                    .iter()
                                    .map(|(k, v)| format!("{k}={}", safe_json_stringify(v)))
                                    .collect::<Vec<_>>()
                                    .join(", "),
                                None => String::new(),
                            };
                            tool_calls.push(format!("{}({})", tc.name, args_str));
                        }
                        Content::Image { .. } => {}
                    }
                }
                if !thinking_parts.is_empty() {
                    parts.push(format!(
                        "[Assistant thinking]: {}",
                        thinking_parts.join("\n")
                    ));
                }
                if !text_parts.is_empty() {
                    parts.push(format!("[Assistant]: {}", text_parts.join("\n")));
                }
                if !tool_calls.is_empty() {
                    parts.push(format!("[Assistant tool calls]: {}", tool_calls.join("; ")));
                }
            }
            Message::ToolResult(t) => {
                let content = text_content(&t.content);
                if !content.is_empty() {
                    parts.push(format!(
                        "[Tool result]: {}",
                        truncate_for_summary(&content, TOOL_RESULT_MAX_CHARS)
                    ));
                }
            }
        }
    }

    parts.join("\n\n")
}

/// Concatenate the text blocks of a content list (matching TS `.filter(text).join("")`).
fn text_content(content: &[Content]) -> String {
    content
        .iter()
        .filter_map(|c| match c {
            Content::Text { text, .. } => Some(text.as_str()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("")
}

#[cfg(test)]
mod tests {
    use super::*;
    use pi_ai::{AssistantMessage, ToolCall, ToolResultMessage, UserMessage};
    use serde_json::json;

    fn assistant_tool_call(name: &str, path: &str) -> AgentMessage {
        AgentMessage::Assistant(AssistantMessage {
            content: vec![Content::ToolCall(ToolCall {
                id: "c1".into(),
                name: name.into(),
                arguments: json!({ "path": path }),
                thought_signature: None,
            })],
            model: None,
            provider: None,
            usage: pi_ai::Usage::default(),
            stop_reason: None,
            timestamp: None,
        })
    }

    #[test]
    fn extract_records_read_write_edit_by_tool_name() {
        let mut ops = create_file_ops();
        extract_file_ops_from_message(&assistant_tool_call("read", "a.txt"), &mut ops);
        extract_file_ops_from_message(&assistant_tool_call("write", "b.txt"), &mut ops);
        extract_file_ops_from_message(&assistant_tool_call("edit", "c.txt"), &mut ops);
        assert!(ops.read.contains("a.txt"));
        assert!(ops.written.contains("b.txt"));
        assert!(ops.edited.contains("c.txt"));
    }

    #[test]
    fn extract_ignores_non_assistant_and_pathless_calls() {
        let mut ops = create_file_ops();
        extract_file_ops_from_message(&AgentMessage::user_text("hi"), &mut ops);
        // assistant tool call without a path argument
        let no_path = AgentMessage::Assistant(AssistantMessage {
            content: vec![Content::ToolCall(ToolCall {
                id: "c2".into(),
                name: "read".into(),
                arguments: json!({ "notpath": "x" }),
                thought_signature: None,
            })],
            model: None,
            provider: None,
            usage: pi_ai::Usage::default(),
            stop_reason: None,
            timestamp: None,
        });
        extract_file_ops_from_message(&no_path, &mut ops);
        assert!(ops.read.is_empty());
    }

    #[test]
    fn compute_file_lists_separates_read_only_from_modified() {
        let mut ops = create_file_ops();
        ops.read.insert("read_only.txt".into());
        ops.read.insert("also_edited.txt".into());
        ops.edited.insert("also_edited.txt".into());
        ops.written.insert("written.txt".into());
        let (read_files, modified_files) = compute_file_lists(&ops);
        // also_edited.txt is modified, so it is excluded from read-only.
        assert_eq!(read_files, vec!["read_only.txt".to_string()]);
        assert_eq!(
            modified_files,
            vec!["also_edited.txt".to_string(), "written.txt".to_string()]
        );
    }

    #[test]
    fn format_file_operations_emits_only_nonempty_sections() {
        assert_eq!(format_file_operations(&[], &[]), "");
        let out = format_file_operations(&["r.txt".into()], &["m.txt".into()]);
        assert_eq!(
            out,
            "\n\n<read-files>\nr.txt\n</read-files>\n\n<modified-files>\nm.txt\n</modified-files>"
        );
    }

    #[test]
    fn serialize_conversation_renders_roles() {
        let messages = vec![
            Message::User(UserMessage {
                content: vec![Content::text("hello")],
                timestamp: None,
            }),
            Message::Assistant(AssistantMessage {
                content: vec![
                    Content::text("answer"),
                    Content::ToolCall(ToolCall {
                        id: "c1".into(),
                        name: "read".into(),
                        arguments: json!({ "path": "a.txt" }),
                        thought_signature: None,
                    }),
                ],
                model: None,
                provider: None,
                usage: pi_ai::Usage::default(),
                stop_reason: None,
                timestamp: None,
            }),
            Message::ToolResult(ToolResultMessage {
                tool_call_id: "c1".into(),
                tool_name: "read".into(),
                content: vec![Content::text("file body")],
                is_error: false,
                timestamp: None,
            }),
        ];
        let text = serialize_conversation(&messages);
        assert!(text.contains("[User]: hello"));
        assert!(text.contains("[Assistant]: answer"));
        assert!(text.contains("[Assistant tool calls]: read(path=\"a.txt\")"));
        assert!(text.contains("[Tool result]: file body"));
    }

    #[test]
    fn truncate_for_summary_appends_notice() {
        let text = "a".repeat(2100);
        let out = truncate_for_summary(&text, TOOL_RESULT_MAX_CHARS);
        assert!(out.contains("[... 100 more characters truncated]"));
    }
}
