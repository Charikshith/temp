//! Harness message conversion: the rich `convert_to_llm` ported from
//! `harness/messages.ts:120–164`.
//!
//! Unlike the standalone loop's LLM-only filter, this renders pi's custom message
//! variants into LLM-visible user messages:
//!   - `bashExecution` → a user message with [`bash_execution_to_text`] (dropped
//!     entirely when `exclude_from_context` is set)
//!   - `custom` → a user message carrying its content (string promoted to a text block)
//!   - `branchSummary` → a user message wrapped in `BRANCH_SUMMARY_PREFIX/SUFFIX`
//!   - `compactionSummary` → a user message wrapped in `COMPACTION_SUMMARY_PREFIX/SUFFIX`
//!   - `user`/`assistant`/`toolResult` → passed through unchanged
//!
//! Re-exports the prefix/suffix constants and `bash_execution_to_text` from
//! [`crate::messages`] so harness consumers have a single import surface.

use pi_ai::{Content, Message, UserMessage};

use crate::messages::{
    bash_execution_to_text, AgentMessage, BRANCH_SUMMARY_PREFIX, BRANCH_SUMMARY_SUFFIX,
    COMPACTION_SUMMARY_PREFIX, COMPACTION_SUMMARY_SUFFIX,
};

/// Epoch-millis timestamp (`i64`) → the `Option<String>` timestamp carried by an
/// LLM message. The custom messages store millis; LLM messages store an ISO string
/// or nothing. pi assigns the numeric timestamp directly to the LLM message's
/// `timestamp` field (a `number` there); in Rust the LLM `timestamp` is a `String`,
/// so we stringify the millis to preserve the value without inventing a date format.
fn millis_timestamp(millis: i64) -> Option<String> {
    Some(millis.to_string())
}

/// Convert agent messages to LLM-ready messages, rendering custom variants.
/// Faithful port of `convertToLlm` (messages.ts:120–164).
pub fn convert_to_llm(messages: &[AgentMessage]) -> Vec<Message> {
    messages
        .iter()
        .filter_map(|m| match m {
            AgentMessage::BashExecution(b) => {
                if b.exclude_from_context.unwrap_or(false) {
                    return None;
                }
                Some(Message::User(UserMessage {
                    content: vec![Content::text(bash_execution_to_text(b))],
                    timestamp: millis_timestamp(b.timestamp),
                }))
            }
            AgentMessage::Custom(c) => Some(Message::User(UserMessage {
                content: c.content.to_blocks(),
                timestamp: millis_timestamp(c.timestamp),
            })),
            AgentMessage::BranchSummary(s) => Some(Message::User(UserMessage {
                content: vec![Content::text(format!(
                    "{BRANCH_SUMMARY_PREFIX}{}{BRANCH_SUMMARY_SUFFIX}",
                    s.summary
                ))],
                timestamp: millis_timestamp(s.timestamp),
            })),
            AgentMessage::CompactionSummary(s) => Some(Message::User(UserMessage {
                content: vec![Content::text(format!(
                    "{COMPACTION_SUMMARY_PREFIX}{}{COMPACTION_SUMMARY_SUFFIX}",
                    s.summary
                ))],
                timestamp: millis_timestamp(s.timestamp),
            })),
            AgentMessage::User(_) | AgentMessage::Assistant(_) | AgentMessage::ToolResult(_) => {
                m.as_llm()
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::messages::{
        create_branch_summary_message, create_compaction_summary_message, BashExecutionMessage,
        CompactionSummaryMessage, CustomMessage, MessageContent,
    };
    use pi_ai::AssistantMessage;

    fn text_of(m: &Message) -> String {
        match m {
            Message::User(u) => match &u.content[0] {
                Content::Text { text, .. } => text.clone(),
                _ => String::new(),
            },
            _ => String::new(),
        }
    }

    #[test]
    fn branch_summary_wraps_in_prefix_suffix_as_user() {
        let msg = AgentMessage::BranchSummary(create_branch_summary_message(
            "explored A",
            "abc12345",
            "2024-01-01T00:00:00.000Z",
        ));
        let out = convert_to_llm(&[msg]);
        assert_eq!(out.len(), 1);
        assert!(matches!(out[0], Message::User(_)));
        assert_eq!(
            text_of(&out[0]),
            format!("{BRANCH_SUMMARY_PREFIX}explored A{BRANCH_SUMMARY_SUFFIX}")
        );
    }

    #[test]
    fn compaction_summary_wraps_in_prefix_suffix_as_user() {
        let msg = AgentMessage::CompactionSummary(create_compaction_summary_message(
            "earlier work",
            999,
            "2024-01-01T00:00:00.000Z",
        ));
        let out = convert_to_llm(&[msg]);
        assert_eq!(
            text_of(&out[0]),
            format!("{COMPACTION_SUMMARY_PREFIX}earlier work{COMPACTION_SUMMARY_SUFFIX}")
        );
    }

    #[test]
    fn bash_execution_excluded_from_context_is_dropped() {
        let kept = AgentMessage::BashExecution(BashExecutionMessage {
            command: "ls".into(),
            output: "a".into(),
            exit_code: Some(0),
            cancelled: false,
            truncated: false,
            full_output_path: None,
            timestamp: 1,
            exclude_from_context: None,
        });
        let dropped = AgentMessage::BashExecution(BashExecutionMessage {
            command: "secret".into(),
            output: "hidden".into(),
            exit_code: Some(0),
            cancelled: false,
            truncated: false,
            full_output_path: None,
            timestamp: 2,
            exclude_from_context: Some(true),
        });
        let out = convert_to_llm(&[kept, dropped]);
        assert_eq!(out.len(), 1, "the excluded bash execution is dropped");
        assert!(text_of(&out[0]).starts_with("Ran `ls`"));
    }

    #[test]
    fn custom_string_content_becomes_user_text_block() {
        let msg = AgentMessage::Custom(CustomMessage {
            custom_type: "note".into(),
            content: MessageContent::Text("hello".into()),
            display: true,
            details: None,
            timestamp: 3,
        });
        let out = convert_to_llm(&[msg]);
        assert_eq!(text_of(&out[0]), "hello");
    }

    #[test]
    fn mixed_list_passes_through_llm_roles_and_renders_custom_in_order() {
        let messages = vec![
            AgentMessage::user_text("u1"),
            AgentMessage::Assistant(AssistantMessage::text("a1")),
            AgentMessage::CompactionSummary(CompactionSummaryMessage {
                summary: "s".into(),
                tokens_before: 10,
                timestamp: 0,
            }),
            AgentMessage::ToolResult(pi_ai::ToolResultMessage {
                tool_call_id: "c1".into(),
                tool_name: "t".into(),
                content: vec![Content::text("r")],
                is_error: false,
                timestamp: None,
            }),
        ];
        let out = convert_to_llm(&messages);
        assert_eq!(out.len(), 4);
        assert!(matches!(out[0], Message::User(_)));
        assert!(matches!(out[1], Message::Assistant(_)));
        // the compaction summary became a user message wrapped in the prefix
        assert!(matches!(out[2], Message::User(_)));
        assert!(text_of(&out[2]).starts_with(COMPACTION_SUMMARY_PREFIX));
        assert!(matches!(out[3], Message::ToolResult(_)));
    }
}
