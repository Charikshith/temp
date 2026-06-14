//! Branch summarization: collect a diverged branch's entries and summarize them
//! before navigating away. Faithful port of
//! `harness/compaction/branch-summarization.ts`.
//!
//! Slim-Rust deviation (same as `compaction.rs`): summarization runs through the
//! streaming `LlmProvider` (`stream` + `collect_result`) rather than pi's
//! `completeSimple`; `apiKey`/`headers`/`signal` are dropped (no auth plumbing in
//! the Rust provider).

use std::sync::Arc;

use pi_ai::{
    collect_result, Content, Context, LlmProvider, Message, Model, StopReason, StreamOptions,
    StreamRequest, UserMessage,
};

use crate::harness::messages::convert_to_llm;
use crate::harness::session::{EntryKind, Session, SessionEntry, SessionError, SessionStorage};
use crate::messages::{
    create_branch_summary_message, create_compaction_summary_message, create_custom_message,
    AgentMessage, MessageContent,
};

use super::compaction::{estimate_tokens, SUMMARIZATION_SYSTEM_PROMPT};
use super::utils::{
    compute_file_lists, create_file_ops, extract_file_ops_from_message, format_file_operations,
    serialize_conversation, FileOperations,
};

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// A branch-summary failure. Ports the TS `BranchSummaryError` (code + message).
#[derive(Debug, thiserror::Error)]
pub enum BranchSummaryError {
    #[error("branch summary aborted: {0}")]
    Aborted(String),
    #[error("branch summary failed: {0}")]
    SummarizationFailed(String),
    #[error("invalid session: {0}")]
    InvalidSession(String),
}

// ---------------------------------------------------------------------------
// Result + details types
// ---------------------------------------------------------------------------

/// File-operation details stored on generated branch-summary entries.
/// Ports `BranchSummaryDetails`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BranchSummaryDetails {
    pub read_files: Vec<String>,
    pub modified_files: Vec<String>,
}

/// Generated branch summary + the files it touched. Ports `BranchSummaryResult`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BranchSummaryResult {
    pub summary: String,
    pub read_files: Vec<String>,
    pub modified_files: Vec<String>,
}

/// Prepared branch content for summarization. Ports `BranchPreparation`.
#[derive(Debug, Clone, PartialEq)]
pub struct BranchPreparation {
    pub messages: Vec<AgentMessage>,
    pub file_ops: FileOperations,
    pub total_tokens: u64,
}

/// Entries selected for branch summarization. Ports `CollectEntriesResult`.
#[derive(Debug, Clone, PartialEq)]
pub struct CollectEntriesResult {
    /// Entries to summarize in chronological order.
    pub entries: Vec<SessionEntry>,
    /// Deepest common ancestor between the previous leaf and target entry.
    pub common_ancestor_id: Option<String>,
}

/// Options for generating a branch summary. Ports `GenerateBranchSummaryOptions`
/// (minus the dropped `apiKey`/`headers`/`signal`).
#[derive(Debug, Clone, Default)]
pub struct GenerateBranchSummaryOptions {
    pub custom_instructions: Option<String>,
    /// Replace the default prompt with custom instructions instead of appending.
    pub replace_instructions: bool,
    /// Tokens reserved for prompt and model output. Defaults to 16384 when `None`.
    pub reserve_tokens: Option<u64>,
}

// ---------------------------------------------------------------------------
// collect_entries_for_branch_summary
// ---------------------------------------------------------------------------

/// Collect entries that should be summarized before navigating to a different
/// session tree entry. Faithful port of `collectEntriesForBranchSummary`
/// (branch-summarization.ts:69–98).
///
/// Walks the old branch from `old_leaf_id` up to the deepest common ancestor with
/// the `target_id` path, returning those diverged entries in chronological order.
pub async fn collect_entries_for_branch_summary<S: SessionStorage>(
    session: &Session<S>,
    old_leaf_id: Option<&str>,
    target_id: &str,
) -> Result<CollectEntriesResult, SessionError> {
    let old_leaf_id = match old_leaf_id {
        Some(id) => id,
        None => {
            return Ok(CollectEntriesResult {
                entries: Vec::new(),
                common_ancestor_id: None,
            })
        }
    };

    let old_path: std::collections::HashSet<String> = session
        .get_branch(Some(old_leaf_id))
        .await?
        .into_iter()
        .map(|e| e.base.id)
        .collect();
    let target_path = session.get_branch(Some(target_id)).await?;

    let mut common_ancestor_id: Option<String> = None;
    for entry in target_path.iter().rev() {
        if old_path.contains(&entry.base.id) {
            common_ancestor_id = Some(entry.base.id.clone());
            break;
        }
    }

    let mut entries: Vec<SessionEntry> = Vec::new();
    let mut current: Option<String> = Some(old_leaf_id.to_string());
    while let Some(id) = current {
        if Some(&id) == common_ancestor_id.as_ref() {
            break;
        }
        let entry = session
            .get_entry(&id)
            .await?
            .ok_or_else(|| SessionError::InvalidSession(format!("Entry {id} not found")))?;
        current = entry.base.parent_id.clone();
        entries.push(entry);
    }
    entries.reverse();

    Ok(CollectEntriesResult {
        entries,
        common_ancestor_id,
    })
}

// ---------------------------------------------------------------------------
// Entry → message (branch-summarization variant)
// ---------------------------------------------------------------------------

/// Synthesize the message a tree entry contributes to a branch summary.
/// Faithful port of the local `getMessageFromEntry` (branch-summarization.ts:99–122):
/// like compaction's, but a `message` entry with role `toolResult` is dropped.
fn message_from_entry(entry: &SessionEntry) -> Option<AgentMessage> {
    match &entry.kind {
        EntryKind::Message { message } => {
            if matches!(message, AgentMessage::ToolResult(_)) {
                return None;
            }
            Some(message.clone())
        }
        EntryKind::CustomMessage {
            custom_type,
            content,
            display,
            details,
        } => {
            let content: MessageContent =
                serde_json::from_value(content.clone()).unwrap_or(MessageContent::Blocks(vec![]));
            Some(AgentMessage::Custom(create_custom_message(
                custom_type.clone(),
                content,
                *display,
                details.clone(),
                &entry.base.timestamp,
            )))
        }
        EntryKind::BranchSummary {
            from_id, summary, ..
        } => Some(AgentMessage::BranchSummary(create_branch_summary_message(
            summary.clone(),
            from_id.clone(),
            &entry.base.timestamp,
        ))),
        EntryKind::Compaction {
            summary,
            tokens_before,
            ..
        } => Some(AgentMessage::CompactionSummary(
            create_compaction_summary_message(
                summary.clone(),
                *tokens_before,
                &entry.base.timestamp,
            ),
        )),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// prepare_branch_entries
// ---------------------------------------------------------------------------

/// Prepare branch entries for summarization within an optional token budget.
/// Faithful port of `prepareBranchEntries` (branch-summarization.ts:125–164).
///
/// Seeds file ops from prior non-hook branch-summary entries, then walks entries
/// newest-first accumulating messages until the token budget would be exceeded.
pub fn prepare_branch_entries(entries: &[SessionEntry], token_budget: u64) -> BranchPreparation {
    let mut messages: Vec<AgentMessage> = Vec::new();
    let mut file_ops = create_file_ops();
    let mut total_tokens: u64 = 0;

    // Seed file ops from prior (non-hook) branch-summary details.
    for entry in entries {
        if let EntryKind::BranchSummary {
            details, from_hook, ..
        } = &entry.kind
        {
            if from_hook.unwrap_or(false) {
                continue;
            }
            if let Some(details) = details {
                if let Some(read) = details.get("readFiles").and_then(|v| v.as_array()) {
                    for f in read.iter().filter_map(|v| v.as_str()) {
                        file_ops.read.insert(f.to_string());
                    }
                }
                if let Some(modified) = details.get("modifiedFiles").and_then(|v| v.as_array()) {
                    for f in modified.iter().filter_map(|v| v.as_str()) {
                        file_ops.edited.insert(f.to_string());
                    }
                }
            }
        }
    }

    for entry in entries.iter().rev() {
        let message = match message_from_entry(entry) {
            Some(m) => m,
            None => continue,
        };
        extract_file_ops_from_message(&message, &mut file_ops);

        let tokens = estimate_tokens(&message);
        if token_budget > 0 && total_tokens + tokens > token_budget {
            // A summary entry near the budget edge is still included if we are
            // under 90% of the budget (mirrors the TS special case).
            if matches!(
                entry.kind,
                EntryKind::Compaction { .. } | EntryKind::BranchSummary { .. }
            ) && (total_tokens as f64) < token_budget as f64 * 0.9
            {
                messages.insert(0, message);
                total_tokens += tokens;
            }
            break;
        }

        messages.insert(0, message);
        total_tokens += tokens;
    }

    BranchPreparation {
        messages,
        file_ops,
        total_tokens,
    }
}

// ---------------------------------------------------------------------------
// generate_branch_summary
// ---------------------------------------------------------------------------

const BRANCH_SUMMARY_PREAMBLE: &str = "The user explored a different conversation branch before returning here.\nSummary of that exploration:\n\n";

const BRANCH_SUMMARY_PROMPT: &str = "Create a structured summary of this conversation branch for context when returning later.\n\nUse this EXACT format:\n\n## Goal\n[What was the user trying to accomplish in this branch?]\n\n## Constraints & Preferences\n- [Any constraints, preferences, or requirements mentioned]\n- [Or \"(none)\" if none were mentioned]\n\n## Progress\n### Done\n- [x] [Completed tasks/changes]\n\n### In Progress\n- [ ] [Work that was started but not finished]\n\n### Blocked\n- [Issues preventing progress, if any]\n\n## Key Decisions\n- **[Decision]**: [Brief rationale]\n\n## Next Steps\n1. [What should happen next to continue this work]\n\nKeep each section concise. Preserve exact file paths, function names, and error messages.";

/// Generate a summary for abandoned branch entries.
/// Faithful port of `generateBranchSummary` (branch-summarization.ts:201–263).
pub async fn generate_branch_summary(
    provider: &Arc<dyn LlmProvider>,
    entries: &[SessionEntry],
    model: &Model,
    options: &GenerateBranchSummaryOptions,
) -> Result<BranchSummaryResult, BranchSummaryError> {
    let reserve_tokens = options.reserve_tokens.unwrap_or(16384);
    let context_window = if model.context_window > 0 {
        model.context_window as u64
    } else {
        128000
    };
    let token_budget = context_window.saturating_sub(reserve_tokens);

    let preparation = prepare_branch_entries(entries, token_budget);

    if preparation.messages.is_empty() {
        return Ok(BranchSummaryResult {
            summary: "No content to summarize".to_string(),
            read_files: Vec::new(),
            modified_files: Vec::new(),
        });
    }

    let llm_messages = convert_to_llm(&preparation.messages);
    let conversation_text = serialize_conversation(&llm_messages);
    let instructions = match (&options.custom_instructions, options.replace_instructions) {
        (Some(ci), true) => ci.clone(),
        (Some(ci), false) => format!("{BRANCH_SUMMARY_PROMPT}\n\nAdditional focus: {ci}"),
        (None, _) => BRANCH_SUMMARY_PROMPT.to_string(),
    };
    let prompt_text =
        format!("<conversation>\n{conversation_text}\n</conversation>\n\n{instructions}");

    let request = StreamRequest {
        model: model.clone(),
        context: Context {
            system: Some(SUMMARIZATION_SYSTEM_PROMPT.to_string()),
            messages: vec![Message::User(UserMessage {
                content: vec![Content::text(prompt_text)],
                timestamp: None,
            })],
            tools: Vec::new(),
        },
        options: StreamOptions {
            max_tokens: 2048,
            ..StreamOptions::default()
        },
    };

    let response = match collect_result(provider.stream(request).await).await {
        Ok(message) => {
            if message.stop_reason == Some(StopReason::Aborted) {
                return Err(BranchSummaryError::Aborted(
                    "Branch summary aborted".to_string(),
                ));
            }
            if message.stop_reason == Some(StopReason::Error) {
                return Err(BranchSummaryError::SummarizationFailed(
                    "Branch summary failed: Unknown error".to_string(),
                ));
            }
            message
        }
        Err(e) => {
            return Err(BranchSummaryError::SummarizationFailed(format!(
                "Branch summary failed: {e}"
            )))
        }
    };

    let mut summary = response
        .content
        .iter()
        .filter_map(|c| match c {
            Content::Text { text, .. } => Some(text.as_str()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("\n");
    summary = format!("{BRANCH_SUMMARY_PREAMBLE}{summary}");
    let (read_files, modified_files) = compute_file_lists(&preparation.file_ops);
    summary.push_str(&format_file_operations(&read_files, &modified_files));

    let summary = if summary.is_empty() {
        "No summary generated".to_string()
    } else {
        summary
    };

    Ok(BranchSummaryResult {
        summary,
        read_files,
        modified_files,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::harness::session::MemorySessionStorage;
    use pi_ai::{AssistantMessage, FauxProvider, ToolCall};
    use serde_json::json;

    fn model() -> Model {
        Model {
            id: "faux-1".into(),
            provider: "faux".into(),
            context_window: 8192,
            max_tokens: 4096,
            supports_thinking: false,
            supports_images: false,
        }
    }

    fn session() -> Session<MemorySessionStorage> {
        Session::new(MemorySessionStorage::new(None, None).unwrap())
    }

    // ── collect_entries_for_branch_summary ─────────────────────────────────────

    #[tokio::test]
    async fn collect_returns_empty_when_no_old_leaf() {
        let s = session();
        let a = s
            .append_message(AgentMessage::user_text("a"))
            .await
            .unwrap();
        let res = collect_entries_for_branch_summary(&s, None, &a)
            .await
            .unwrap();
        assert!(res.entries.is_empty());
        assert!(res.common_ancestor_id.is_none());
    }

    #[tokio::test]
    async fn collect_finds_diverged_entries_and_common_ancestor() {
        // Tree: root(a) → b → c  (old leaf = c). Then fork from a → d (target = d).
        // The diverged entries on the old branch are [b, c]; common ancestor = a.
        let s = session();
        let a = s
            .append_message(AgentMessage::user_text("a"))
            .await
            .unwrap();
        let b = s
            .append_message(AgentMessage::user_text("b"))
            .await
            .unwrap();
        let c = s
            .append_message(AgentMessage::user_text("c"))
            .await
            .unwrap();
        // Fork: move leaf back to a, then append d on the new branch.
        s.move_to(Some(a.clone()), None).await.unwrap();
        let d = s
            .append_message(AgentMessage::user_text("d"))
            .await
            .unwrap();

        let res = collect_entries_for_branch_summary(&s, Some(&c), &d)
            .await
            .unwrap();
        let ids: Vec<String> = res.entries.iter().map(|e| e.base.id.clone()).collect();
        assert_eq!(ids, vec![b.clone(), c.clone()], "diverged entries b, c");
        assert_eq!(res.common_ancestor_id, Some(a));
    }

    // ── generate_branch_summary ────────────────────────────────────────────────

    #[tokio::test]
    async fn generate_returns_no_content_for_empty_entries() {
        let faux = FauxProvider::new();
        let provider: Arc<dyn LlmProvider> = Arc::new(faux);
        let out = generate_branch_summary(&provider, &[], &model(), &Default::default())
            .await
            .unwrap();
        assert_eq!(out.summary, "No content to summarize");
    }

    #[tokio::test]
    async fn generate_returns_faux_summary_with_preamble_and_file_ops() {
        // One entry: an assistant message that read a.txt. The summary is wrapped in
        // the preamble and carries the <read-files> footer.
        let read_call = AgentMessage::Assistant(AssistantMessage {
            content: vec![Content::ToolCall(ToolCall {
                id: "c".into(),
                name: "read".into(),
                arguments: json!({ "path": "a.txt" }),
                thought_signature: None,
            })],
            model: None,
            provider: None,
            usage: pi_ai::Usage::default(),
            stop_reason: None,
            timestamp: None,
        });
        let entry = SessionEntry {
            base: crate::harness::session::EntryBase {
                id: "e0".into(),
                parent_id: None,
                timestamp: "2024-01-01T00:00:00.000Z".into(),
            },
            kind: EntryKind::Message { message: read_call },
        };

        let faux = FauxProvider::new();
        faux.push_text("## Goal\nExplored a refactor.");
        let provider: Arc<dyn LlmProvider> = Arc::new(faux);

        let out = generate_branch_summary(&provider, &[entry], &model(), &Default::default())
            .await
            .unwrap();
        assert!(
            out.summary.starts_with(BRANCH_SUMMARY_PREAMBLE),
            "summary={}",
            out.summary
        );
        assert!(out.summary.contains("## Goal\nExplored a refactor."));
        assert_eq!(out.read_files, vec!["a.txt".to_string()]);
        assert!(out.summary.contains("<read-files>\na.txt\n</read-files>"));
    }

    #[tokio::test]
    async fn generate_replaces_prompt_with_custom_instructions() {
        let entry = SessionEntry {
            base: crate::harness::session::EntryBase {
                id: "e0".into(),
                parent_id: None,
                timestamp: "2024-01-01T00:00:00.000Z".into(),
            },
            kind: EntryKind::Message {
                message: AgentMessage::user_text("hi"),
            },
        };
        let faux = FauxProvider::new();
        faux.push_text("custom summary");
        let provider: Arc<dyn LlmProvider> = Arc::new(faux);
        let opts = GenerateBranchSummaryOptions {
            custom_instructions: Some("Just say done".into()),
            replace_instructions: true,
            reserve_tokens: None,
        };
        let out = generate_branch_summary(&provider, &[entry], &model(), &opts)
            .await
            .unwrap();
        assert!(out.summary.contains("custom summary"));
    }
}
