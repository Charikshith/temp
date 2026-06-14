//! Token-aware compaction: settings, token estimation, the cut-point algorithm,
//! `prepare_compaction`, and `compact`.
//!
//! Faithful port of `harness/compaction/compaction.ts`. Two slim-Rust deviations
//! from the TS source, both forced by the Phase-8 provider surface:
//!   - The Rust `LlmProvider` is a streaming trait (`stream` + `collect_result`),
//!     not pi's `completeSimple`. Summarization builds a one-shot user request and
//!     collects the final assistant message. There is no `apiKey`/`headers` plumbing
//!     in the Rust provider, so those parameters are dropped.
//!   - `StreamOptions` carries `max_tokens`/`thinking_level`/`temperature` only;
//!     the computed `max_tokens` (and `thinking_level` when the model supports
//!     thinking) are threaded through; everything else is inert.

use std::sync::Arc;

use pi_ai::{
    collect_result, Content, Context, LlmProvider, Message, Model, StopReason, StreamOptions,
    StreamRequest, ThinkingLevel, Usage, UserMessage,
};

use crate::harness::messages::convert_to_llm;
use crate::harness::session::{build_session_context, EntryKind, SessionEntry};
use crate::messages::{
    create_branch_summary_message, create_compaction_summary_message, create_custom_message,
    AgentMessage, MessageContent,
};

use super::utils::{
    compute_file_lists, create_file_ops, extract_file_ops_from_message, format_file_operations,
    serialize_conversation, FileOperations,
};

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// A compaction failure. Ports the TS `CompactionError` (code + message).
#[derive(Debug, thiserror::Error)]
pub enum CompactionError {
    #[error("compaction aborted: {0}")]
    Aborted(String),
    #[error("summarization failed: {0}")]
    SummarizationFailed(String),
    #[error("invalid session: {0}")]
    InvalidSession(String),
}

// ---------------------------------------------------------------------------
// Settings + result
// ---------------------------------------------------------------------------

/// Compaction thresholds and retention settings. Ports `CompactionSettings`.
#[derive(Debug, Clone, PartialEq)]
pub struct CompactionSettings {
    /// Enable automatic compaction decisions.
    pub enabled: bool,
    /// Tokens reserved for summary prompt and output.
    pub reserve_tokens: u64,
    /// Approximate recent-context tokens to keep after compaction.
    pub keep_recent_tokens: u64,
}

/// Default compaction settings used by the harness. Ports `DEFAULT_COMPACTION_SETTINGS`.
pub const DEFAULT_COMPACTION_SETTINGS: CompactionSettings = CompactionSettings {
    enabled: true,
    reserve_tokens: 16384,
    keep_recent_tokens: 20000,
};

/// File-operation details stored on generated compaction entries. Ports `CompactionDetails`.
#[derive(Debug, Clone, PartialEq)]
pub struct CompactionDetails {
    pub read_files: Vec<String>,
    pub modified_files: Vec<String>,
}

impl CompactionDetails {
    /// Serialize to the JSON `details` blob persisted on a compaction entry.
    pub fn to_value(&self) -> serde_json::Value {
        serde_json::json!({
            "readFiles": self.read_files,
            "modifiedFiles": self.modified_files,
        })
    }
}

/// Generated compaction data ready to be persisted as a compaction entry.
/// Ports `CompactionResult`.
#[derive(Debug, Clone, PartialEq)]
pub struct CompactionResult {
    /// Summary text that replaces compacted history in future context.
    pub summary: String,
    /// Entry id where retained history starts.
    pub first_kept_entry_id: String,
    /// Estimated context tokens before compaction.
    pub tokens_before: u64,
    /// File-operation details stored with the compaction entry.
    pub details: Option<CompactionDetails>,
}

// ---------------------------------------------------------------------------
// Token estimation
// ---------------------------------------------------------------------------

/// Calculate total context tokens from provider usage. Ports `calculateContextTokens`.
///
/// pi reads `usage.totalTokens` first; the Rust `Usage` has no `total` field, so
/// we always sum the four components (the TS fallback).
pub fn calculate_context_tokens(usage: &Usage) -> u64 {
    usage.input + usage.output + usage.cache_read + usage.cache_write
}

const ESTIMATED_IMAGE_CHARS: usize = 4800;

fn safe_json_len(value: &serde_json::Value) -> usize {
    serde_json::to_string(value)
        .unwrap_or_else(|_| "[unserializable]".to_string())
        .len()
}

/// Estimate the character count of a content list (text + image heuristic).
/// Ports `estimateTextAndImageContentChars` for the block-list case.
fn estimate_content_chars(content: &[Content]) -> usize {
    let mut chars = 0usize;
    for block in content {
        match block {
            Content::Text { text, .. } => chars += text.len(),
            Content::Image { .. } => chars += ESTIMATED_IMAGE_CHARS,
            _ => {}
        }
    }
    chars
}

/// Estimate the character count of a [`MessageContent`] (string | blocks).
fn estimate_message_content_chars(content: &MessageContent) -> usize {
    match content {
        MessageContent::Text(s) => s.len(),
        MessageContent::Blocks(b) => estimate_content_chars(b),
    }
}

/// Estimate token count for one message using a conservative character heuristic
/// (chars / 4, rounded up). Faithful port of `estimateTokens` (compaction.ts:220–260).
pub fn estimate_tokens(message: &AgentMessage) -> u64 {
    let chars: usize = match message {
        AgentMessage::User(u) => estimate_content_chars(&u.content),
        AgentMessage::Assistant(a) => {
            let mut c = 0usize;
            for block in &a.content {
                match block {
                    Content::Text { text, .. } => c += text.len(),
                    Content::Thinking { thinking, .. } => c += thinking.len(),
                    Content::ToolCall(tc) => c += tc.name.len() + safe_json_len(&tc.arguments),
                    Content::Image { .. } => {}
                }
            }
            c
        }
        AgentMessage::ToolResult(t) => estimate_content_chars(&t.content),
        AgentMessage::Custom(c) => estimate_message_content_chars(&c.content),
        AgentMessage::BashExecution(b) => b.command.len() + b.output.len(),
        AgentMessage::BranchSummary(s) => s.summary.len(),
        AgentMessage::CompactionSummary(s) => s.summary.len(),
    };
    chars.div_ceil(4) as u64
}

/// Estimated context-token usage for a message list. Ports `ContextUsageEstimate`.
#[derive(Debug, Clone, PartialEq)]
pub struct ContextUsageEstimate {
    pub tokens: u64,
    pub usage_tokens: u64,
    pub trailing_tokens: u64,
    pub last_usage_index: Option<usize>,
}

/// Usage from the last successful assistant message + its index.
fn last_assistant_usage_info(messages: &[AgentMessage]) -> Option<(Usage, usize)> {
    for (i, message) in messages.iter().enumerate().rev() {
        if let AgentMessage::Assistant(a) = message {
            let aborted_or_error = matches!(
                a.stop_reason,
                Some(StopReason::Aborted) | Some(StopReason::Error)
            );
            // A default Usage (all zero) is treated as "no usage" to match pi, where
            // `assistantMsg.usage` being present is the gate; a faux turn carries a
            // zero usage which pi would still accept, but the cut-point logic relies
            // on per-message estimation when there is no real usage, so a zero usage
            // is indistinguishable from absent and is skipped here.
            if !aborted_or_error && a.usage != Usage::default() {
                return Some((a.usage.clone(), i));
            }
        }
    }
    None
}

/// Estimate context tokens for messages using provider usage when available.
/// Faithful port of `estimateContextTokens` (compaction.ts:165–193).
pub fn estimate_context_tokens(messages: &[AgentMessage]) -> ContextUsageEstimate {
    match last_assistant_usage_info(messages) {
        None => {
            let estimated: u64 = messages.iter().map(estimate_tokens).sum();
            ContextUsageEstimate {
                tokens: estimated,
                usage_tokens: 0,
                trailing_tokens: estimated,
                last_usage_index: None,
            }
        }
        Some((usage, index)) => {
            let usage_tokens = calculate_context_tokens(&usage);
            let trailing_tokens: u64 = messages[index + 1..].iter().map(estimate_tokens).sum();
            ContextUsageEstimate {
                tokens: usage_tokens + trailing_tokens,
                usage_tokens,
                trailing_tokens,
                last_usage_index: Some(index),
            }
        }
    }
}

/// Return whether context usage exceeds the configured compaction threshold.
/// Ports `shouldCompact`.
pub fn should_compact(
    context_tokens: u64,
    context_window: u64,
    settings: &CompactionSettings,
) -> bool {
    if !settings.enabled {
        return false;
    }
    context_tokens > context_window.saturating_sub(settings.reserve_tokens)
}

// ---------------------------------------------------------------------------
// Entry → message helpers
// ---------------------------------------------------------------------------

/// Synthesize the [`AgentMessage`] a tree entry contributes, mirroring the TS
/// `getMessageFromEntry` (compaction.ts:60–80). Used during compaction history
/// collection; the variant that excludes `compaction` entries wraps this.
fn message_from_entry(entry: &SessionEntry) -> Option<AgentMessage> {
    match &entry.kind {
        EntryKind::Message { message } => Some(message.clone()),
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

/// Like [`message_from_entry`] but returns `None` for compaction entries.
/// Ports `getMessageFromEntryForCompaction`.
fn message_from_entry_for_compaction(entry: &SessionEntry) -> Option<AgentMessage> {
    if matches!(entry.kind, EntryKind::Compaction { .. }) {
        return None;
    }
    message_from_entry(entry)
}

/// The role string an entry's message would carry (mirrors `entry.message.role`).
fn entry_message_role(entry: &SessionEntry) -> Option<&'static str> {
    match &entry.kind {
        EntryKind::Message { message } => Some(match message {
            AgentMessage::User(_) => "user",
            AgentMessage::Assistant(_) => "assistant",
            AgentMessage::ToolResult(_) => "toolResult",
            AgentMessage::BashExecution(_) => "bashExecution",
            AgentMessage::Custom(_) => "custom",
            AgentMessage::BranchSummary(_) => "branchSummary",
            AgentMessage::CompactionSummary(_) => "compactionSummary",
        }),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Cut-point algorithm
// ---------------------------------------------------------------------------

/// Indices in `[start, end)` that are valid compaction cut points.
/// Faithful port of `findValidCutPoints` (compaction.ts:261–299).
fn find_valid_cut_points(
    entries: &[SessionEntry],
    start_index: usize,
    end_index: usize,
) -> Vec<usize> {
    let mut cut_points: Vec<usize> = Vec::new();
    for (i, entry) in entries.iter().enumerate().take(end_index).skip(start_index) {
        // A message entry is a valid cut point for every role EXCEPT toolResult.
        if let Some(
            "bashExecution" | "custom" | "branchSummary" | "compactionSummary" | "user"
            | "assistant",
        ) = entry_message_role(entry)
        {
            cut_points.push(i);
        }
        if matches!(
            entry.kind,
            EntryKind::BranchSummary { .. } | EntryKind::CustomMessage { .. }
        ) {
            cut_points.push(i);
        }
    }
    cut_points
}

/// Find the user-visible message that starts the turn containing an entry.
/// Faithful port of `findTurnStartIndex` (compaction.ts:302–316). Returns `None`
/// (TS `-1`) when no turn start is found.
fn find_turn_start_index(
    entries: &[SessionEntry],
    entry_index: usize,
    start_index: usize,
) -> Option<usize> {
    let mut i = entry_index as isize;
    while i >= start_index as isize {
        let entry = &entries[i as usize];
        if matches!(
            entry.kind,
            EntryKind::BranchSummary { .. } | EntryKind::CustomMessage { .. }
        ) {
            return Some(i as usize);
        }
        if let Some(role) = entry_message_role(entry) {
            if role == "user" || role == "bashExecution" {
                return Some(i as usize);
            }
        }
        i -= 1;
    }
    None
}

/// Cut point selected for compaction. Ports `CutPointResult`.
#[derive(Debug, Clone, PartialEq)]
pub struct CutPointResult {
    pub first_kept_entry_index: usize,
    /// `None` when the cut does not split a turn (TS `-1`).
    pub turn_start_index: Option<usize>,
    pub is_split_turn: bool,
}

/// Find the compaction cut point that keeps approximately the requested
/// recent-token budget. Faithful port of `findCutPoint` (compaction.ts:329–377).
pub fn find_cut_point(
    entries: &[SessionEntry],
    start_index: usize,
    end_index: usize,
    keep_recent_tokens: u64,
) -> CutPointResult {
    let cut_points = find_valid_cut_points(entries, start_index, end_index);

    if cut_points.is_empty() {
        return CutPointResult {
            first_kept_entry_index: start_index,
            turn_start_index: None,
            is_split_turn: false,
        };
    }

    let mut accumulated_tokens: u64 = 0;
    let mut cut_index = cut_points[0];

    let mut i = end_index as isize - 1;
    while i >= start_index as isize {
        let entry = &entries[i as usize];
        if let EntryKind::Message { message } = &entry.kind {
            accumulated_tokens += estimate_tokens(message);
            if accumulated_tokens >= keep_recent_tokens {
                for &c in &cut_points {
                    if c >= i as usize {
                        cut_index = c;
                        break;
                    }
                }
                break;
            }
        }
        i -= 1;
    }

    // Walk back over non-message, non-compaction entries (TS while loop).
    while cut_index > start_index {
        let prev_entry = &entries[cut_index - 1];
        if matches!(prev_entry.kind, EntryKind::Compaction { .. }) {
            break;
        }
        if matches!(prev_entry.kind, EntryKind::Message { .. }) {
            break;
        }
        cut_index -= 1;
    }

    let cut_entry = &entries[cut_index];
    let is_user_message = entry_message_role(cut_entry) == Some("user");
    let turn_start_index = if is_user_message {
        None
    } else {
        find_turn_start_index(entries, cut_index, start_index)
    };

    CutPointResult {
        first_kept_entry_index: cut_index,
        turn_start_index,
        is_split_turn: !is_user_message && turn_start_index.is_some(),
    }
}

// ---------------------------------------------------------------------------
// File-operation extraction
// ---------------------------------------------------------------------------

/// Extract file ops from compacted history, seeding from a previous compaction
/// entry's details. Faithful port of `extractFileOperations` (compaction.ts:36–59).
fn extract_file_operations(
    messages: &[AgentMessage],
    entries: &[SessionEntry],
    prev_compaction_index: Option<usize>,
) -> FileOperations {
    let mut file_ops = create_file_ops();
    if let Some(idx) = prev_compaction_index {
        if let EntryKind::Compaction {
            details, from_hook, ..
        } = &entries[idx].kind
        {
            let from_hook = from_hook.unwrap_or(false);
            if !from_hook {
                if let Some(details) = details {
                    if let Some(read) = details.get("readFiles").and_then(|v| v.as_array()) {
                        for f in read.iter().filter_map(|v| v.as_str()) {
                            file_ops.read.insert(f.to_string());
                        }
                    }
                    if let Some(modified) = details.get("modifiedFiles").and_then(|v| v.as_array())
                    {
                        for f in modified.iter().filter_map(|v| v.as_str()) {
                            file_ops.edited.insert(f.to_string());
                        }
                    }
                }
            }
        }
    }
    for msg in messages {
        extract_file_ops_from_message(msg, &mut file_ops);
    }
    file_ops
}

// ---------------------------------------------------------------------------
// prepare_compaction
// ---------------------------------------------------------------------------

/// Prepared inputs for a compaction run. Ports `CompactionPreparation`.
#[derive(Debug, Clone, PartialEq)]
pub struct CompactionPreparation {
    pub first_kept_entry_id: String,
    pub messages_to_summarize: Vec<AgentMessage>,
    pub turn_prefix_messages: Vec<AgentMessage>,
    pub is_split_turn: bool,
    pub tokens_before: u64,
    pub previous_summary: Option<String>,
    pub file_ops: FileOperations,
    pub settings: CompactionSettings,
}

/// Prepare session entries for compaction, or `None` when compaction is not
/// applicable. Faithful port of `prepareCompaction` (compaction.ts:542–607).
pub fn prepare_compaction(
    path_entries: &[SessionEntry],
    settings: &CompactionSettings,
) -> Result<Option<CompactionPreparation>, CompactionError> {
    if path_entries.is_empty()
        || matches!(
            path_entries[path_entries.len() - 1].kind,
            EntryKind::Compaction { .. }
        )
    {
        return Ok(None);
    }

    // Find the latest previous compaction entry.
    let prev_compaction_index = path_entries
        .iter()
        .rposition(|e| matches!(e.kind, EntryKind::Compaction { .. }));

    let mut previous_summary: Option<String> = None;
    let mut boundary_start = 0usize;
    if let Some(idx) = prev_compaction_index {
        if let EntryKind::Compaction {
            summary,
            first_kept_entry_id,
            ..
        } = &path_entries[idx].kind
        {
            previous_summary = Some(summary.clone());
            let first_kept_index = path_entries
                .iter()
                .position(|e| &e.base.id == first_kept_entry_id);
            boundary_start = first_kept_index.unwrap_or(idx + 1);
        }
    }
    let boundary_end = path_entries.len();

    let tokens_before =
        estimate_context_tokens(&build_session_context(path_entries).messages).tokens;

    let cut_point = find_cut_point(
        path_entries,
        boundary_start,
        boundary_end,
        settings.keep_recent_tokens,
    );
    let first_kept_entry = &path_entries[cut_point.first_kept_entry_index];
    if first_kept_entry.base.id.is_empty() {
        return Err(CompactionError::InvalidSession(
            "First kept entry has no UUID - session may need migration".to_string(),
        ));
    }
    let first_kept_entry_id = first_kept_entry.base.id.clone();

    let history_end = if cut_point.is_split_turn {
        cut_point
            .turn_start_index
            .unwrap_or(cut_point.first_kept_entry_index)
    } else {
        cut_point.first_kept_entry_index
    };
    let mut messages_to_summarize: Vec<AgentMessage> = Vec::new();
    for entry in path_entries.iter().take(history_end).skip(boundary_start) {
        if let Some(msg) = message_from_entry_for_compaction(entry) {
            messages_to_summarize.push(msg);
        }
    }
    let mut turn_prefix_messages: Vec<AgentMessage> = Vec::new();
    if cut_point.is_split_turn {
        if let Some(turn_start) = cut_point.turn_start_index {
            for entry in path_entries
                .iter()
                .take(cut_point.first_kept_entry_index)
                .skip(turn_start)
            {
                if let Some(msg) = message_from_entry_for_compaction(entry) {
                    turn_prefix_messages.push(msg);
                }
            }
        }
    }
    let mut file_ops =
        extract_file_operations(&messages_to_summarize, path_entries, prev_compaction_index);
    if cut_point.is_split_turn {
        for msg in &turn_prefix_messages {
            extract_file_ops_from_message(msg, &mut file_ops);
        }
    }

    Ok(Some(CompactionPreparation {
        first_kept_entry_id,
        messages_to_summarize,
        turn_prefix_messages,
        is_split_turn: cut_point.is_split_turn,
        tokens_before,
        previous_summary,
        file_ops,
        settings: settings.clone(),
    }))
}

// ---------------------------------------------------------------------------
// Summarization prompts
// ---------------------------------------------------------------------------

pub const SUMMARIZATION_SYSTEM_PROMPT: &str = "You are a context summarization assistant. Your task is to read a conversation between a user and an AI coding assistant, then produce a structured summary following the exact format specified.\n\nDo NOT continue the conversation. Do NOT respond to any questions in the conversation. ONLY output the structured summary.";

const SUMMARIZATION_PROMPT: &str = "The messages above are a conversation to summarize. Create a structured context checkpoint summary that another LLM will use to continue the work.\n\nUse this EXACT format:\n\n## Goal\n[What is the user trying to accomplish? Can be multiple items if the session covers different tasks.]\n\n## Constraints & Preferences\n- [Any constraints, preferences, or requirements mentioned by user]\n- [Or \"(none)\" if none were mentioned]\n\n## Progress\n### Done\n- [x] [Completed tasks/changes]\n\n### In Progress\n- [ ] [Current work]\n\n### Blocked\n- [Issues preventing progress, if any]\n\n## Key Decisions\n- **[Decision]**: [Brief rationale]\n\n## Next Steps\n1. [Ordered list of what should happen next]\n\n## Critical Context\n- [Any data, examples, or references needed to continue]\n- [Or \"(none)\" if not applicable]\n\nKeep each section concise. Preserve exact file paths, function names, and error messages.";

const UPDATE_SUMMARIZATION_PROMPT: &str = "The messages above are NEW conversation messages to incorporate into the existing summary provided in <previous-summary> tags.\n\nUpdate the existing structured summary with new information. RULES:\n- PRESERVE all existing information from the previous summary\n- ADD new progress, decisions, and context from the new messages\n- UPDATE the Progress section: move items from \"In Progress\" to \"Done\" when completed\n- UPDATE \"Next Steps\" based on what was accomplished\n- PRESERVE exact file paths, function names, and error messages\n- If something is no longer relevant, you may remove it\n\nUse this EXACT format:\n\n## Goal\n[Preserve existing goals, add new ones if the task expanded]\n\n## Constraints & Preferences\n- [Preserve existing, add new ones discovered]\n\n## Progress\n### Done\n- [x] [Include previously done items AND newly completed items]\n\n### In Progress\n- [ ] [Current work - update based on progress]\n\n### Blocked\n- [Current blockers - remove if resolved]\n\n## Key Decisions\n- **[Decision]**: [Brief rationale] (preserve all previous, add new)\n\n## Next Steps\n1. [Update based on current state]\n\n## Critical Context\n- [Preserve important context, add new if needed]\n\nKeep each section concise. Preserve exact file paths, function names, and error messages.";

const TURN_PREFIX_SUMMARIZATION_PROMPT: &str = "This is the PREFIX of a turn that was too large to keep. The SUFFIX (recent work) is retained.\n\nSummarize the prefix to provide context for the retained suffix:\n\n## Original Request\n[What did the user ask for in this turn?]\n\n## Early Progress\n- [Key decisions and work done in the prefix]\n\n## Context for Suffix\n- [Information needed to understand the retained recent work]\n\nBe concise. Focus on what's needed to understand the kept suffix.";

// ---------------------------------------------------------------------------
// Summarization via the streaming provider
// ---------------------------------------------------------------------------

/// `min(floor(factor * reserve_tokens), model.max_tokens or +inf)`.
/// Ports the `maxTokens` computation in `generateSummary`/`generateTurnPrefixSummary`.
fn compute_max_tokens(reserve_tokens: u64, factor: f64, model: &Model) -> u32 {
    let floor = (factor * reserve_tokens as f64).floor() as u64;
    let capped = if model.max_tokens > 0 {
        floor.min(model.max_tokens as u64)
    } else {
        floor
    };
    capped.min(u32::MAX as u64) as u32
}

/// Run a one-shot summarization request through the streaming provider and return
/// the joined text of the final assistant message.
///
/// Replaces pi's `completeSimple`: builds a single user message + the
/// summarization system prompt and drives the provider stream to completion.
async fn complete_summary(
    provider: &Arc<dyn LlmProvider>,
    model: &Model,
    prompt_text: String,
    max_tokens: u32,
    thinking_level: Option<ThinkingLevel>,
    aborted_message: &str,
    failed_prefix: &str,
) -> Result<String, CompactionError> {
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
            max_tokens,
            thinking_level: if model.supports_thinking {
                thinking_level.unwrap_or(ThinkingLevel::Off)
            } else {
                ThinkingLevel::Off
            },
            temperature: None,
        },
    };

    let stream = provider.stream(request).await;
    match collect_result(stream).await {
        Ok(message) => {
            if message.stop_reason == Some(StopReason::Aborted) {
                return Err(CompactionError::Aborted(aborted_message.to_string()));
            }
            if message.stop_reason == Some(StopReason::Error) {
                return Err(CompactionError::SummarizationFailed(format!(
                    "{failed_prefix}: Unknown error"
                )));
            }
            Ok(join_text(&message.content))
        }
        Err(e) => Err(CompactionError::SummarizationFailed(format!(
            "{failed_prefix}: {e}"
        ))),
    }
}

/// Join the text blocks of a content list with newlines (matching pi's
/// `.filter(text).map(text).join("\n")`).
fn join_text(content: &[Content]) -> String {
    content
        .iter()
        .filter_map(|c| match c {
            Content::Text { text, .. } => Some(text.as_str()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// Build the history summarization prompt text. Ports the prompt assembly in
/// `generateSummary` (compaction.ts:475–481).
fn build_summary_prompt(
    messages: &[AgentMessage],
    custom_instructions: Option<&str>,
    previous_summary: Option<&str>,
) -> String {
    let mut base_prompt = if previous_summary.is_some() {
        UPDATE_SUMMARIZATION_PROMPT.to_string()
    } else {
        SUMMARIZATION_PROMPT.to_string()
    };
    if let Some(instr) = custom_instructions {
        base_prompt = format!("{base_prompt}\n\nAdditional focus: {instr}");
    }
    let llm_messages = convert_to_llm(messages);
    let conversation_text = serialize_conversation(&llm_messages);
    let mut prompt_text = format!("<conversation>\n{conversation_text}\n</conversation>\n\n");
    if let Some(prev) = previous_summary {
        prompt_text.push_str(&format!(
            "<previous-summary>\n{prev}\n</previous-summary>\n\n"
        ));
    }
    prompt_text.push_str(&base_prompt);
    prompt_text
}

/// Generate or update a conversation summary for compaction.
/// Faithful port of `generateSummary` (compaction.ts:456–519).
#[allow(clippy::too_many_arguments)]
pub async fn generate_summary(
    provider: &Arc<dyn LlmProvider>,
    current_messages: &[AgentMessage],
    model: &Model,
    reserve_tokens: u64,
    custom_instructions: Option<&str>,
    previous_summary: Option<&str>,
    thinking_level: Option<ThinkingLevel>,
) -> Result<String, CompactionError> {
    let max_tokens = compute_max_tokens(reserve_tokens, 0.8, model);
    let prompt_text = build_summary_prompt(current_messages, custom_instructions, previous_summary);
    complete_summary(
        provider,
        model,
        prompt_text,
        max_tokens,
        thinking_level,
        "Summarization aborted",
        "Summarization failed",
    )
    .await
}

/// Summarize a split-turn prefix. Ports `generateTurnPrefixSummary` (compaction.ts:707–756).
async fn generate_turn_prefix_summary(
    provider: &Arc<dyn LlmProvider>,
    messages: &[AgentMessage],
    model: &Model,
    reserve_tokens: u64,
    thinking_level: Option<ThinkingLevel>,
) -> Result<String, CompactionError> {
    let max_tokens = compute_max_tokens(reserve_tokens, 0.5, model);
    let llm_messages = convert_to_llm(messages);
    let conversation_text = serialize_conversation(&llm_messages);
    let prompt_text = format!(
        "<conversation>\n{conversation_text}\n</conversation>\n\n{TURN_PREFIX_SUMMARIZATION_PROMPT}"
    );
    complete_summary(
        provider,
        model,
        prompt_text,
        max_tokens,
        thinking_level,
        "Turn prefix summarization aborted",
        "Turn prefix summarization failed",
    )
    .await
}

// ---------------------------------------------------------------------------
// compact
// ---------------------------------------------------------------------------

/// Generate compaction summary data from prepared session history.
/// Faithful port of `compact` (compaction.ts:627–706).
pub async fn compact(
    provider: &Arc<dyn LlmProvider>,
    preparation: &CompactionPreparation,
    model: &Model,
    custom_instructions: Option<&str>,
    thinking_level: Option<ThinkingLevel>,
) -> Result<CompactionResult, CompactionError> {
    if preparation.first_kept_entry_id.is_empty() {
        return Err(CompactionError::InvalidSession(
            "First kept entry has no UUID - session may need migration".to_string(),
        ));
    }

    let mut summary: String;

    if preparation.is_split_turn && !preparation.turn_prefix_messages.is_empty() {
        // pi runs both summaries concurrently; we await sequentially (the faux
        // provider is FIFO, so ordering here matters — history first, then prefix).
        let history_result = if !preparation.messages_to_summarize.is_empty() {
            generate_summary(
                provider,
                &preparation.messages_to_summarize,
                model,
                preparation.settings.reserve_tokens,
                custom_instructions,
                preparation.previous_summary.as_deref(),
                thinking_level,
            )
            .await?
        } else {
            "No prior history.".to_string()
        };
        let turn_prefix_result = generate_turn_prefix_summary(
            provider,
            &preparation.turn_prefix_messages,
            model,
            preparation.settings.reserve_tokens,
            thinking_level,
        )
        .await?;
        summary = format!(
            "{history_result}\n\n---\n\n**Turn Context (split turn):**\n\n{turn_prefix_result}"
        );
    } else {
        summary = generate_summary(
            provider,
            &preparation.messages_to_summarize,
            model,
            preparation.settings.reserve_tokens,
            custom_instructions,
            preparation.previous_summary.as_deref(),
            thinking_level,
        )
        .await?;
    }

    let (read_files, modified_files) = compute_file_lists(&preparation.file_ops);
    summary.push_str(&format_file_operations(&read_files, &modified_files));

    Ok(CompactionResult {
        summary,
        first_kept_entry_id: preparation.first_kept_entry_id.clone(),
        tokens_before: preparation.tokens_before,
        details: Some(CompactionDetails {
            read_files,
            modified_files,
        }),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::harness::session::{EntryBase, EntryKind, SessionEntry};
    use async_trait::async_trait;
    use pi_ai::{AssistantMessage, EventStream, FauxProvider, StreamRequest, ToolCall};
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

    fn entry(id: &str, parent: Option<&str>, kind: EntryKind) -> SessionEntry {
        SessionEntry {
            base: EntryBase {
                id: id.to_string(),
                parent_id: parent.map(str::to_string),
                timestamp: "2024-01-01T00:00:00.000Z".to_string(),
            },
            kind,
        }
    }

    fn user_entry(id: &str, parent: Option<&str>, text: &str) -> SessionEntry {
        entry(
            id,
            parent,
            EntryKind::Message {
                message: AgentMessage::user_text(text),
            },
        )
    }

    fn assistant_entry(id: &str, parent: Option<&str>, text: &str) -> SessionEntry {
        entry(
            id,
            parent,
            EntryKind::Message {
                message: AgentMessage::Assistant(AssistantMessage::text(text)),
            },
        )
    }

    // ── token estimation ─────────────────────────────────────────────────────

    #[test]
    fn estimate_tokens_user_is_chars_over_four_ceil() {
        // 9 chars / 4 = 2.25 → ceil 3
        let msg = AgentMessage::user_text("123456789");
        assert_eq!(estimate_tokens(&msg), 3);
    }

    #[test]
    fn estimate_tokens_assistant_counts_tool_call_name_plus_args() {
        let msg = AgentMessage::Assistant(AssistantMessage {
            content: vec![Content::ToolCall(ToolCall {
                id: "c".into(),
                name: "read".into(),               // 4 chars
                arguments: json!({ "path": "a" }), // {"path":"a"} = 12 chars
                thought_signature: None,
            })],
            model: None,
            provider: None,
            usage: Usage::default(),
            stop_reason: None,
            timestamp: None,
        });
        // 4 + 12 = 16 chars / 4 = 4
        assert_eq!(estimate_tokens(&msg), 4);
    }

    #[test]
    fn estimate_context_tokens_uses_last_assistant_usage_plus_trailing() {
        let assistant = AgentMessage::Assistant(AssistantMessage {
            content: vec![Content::text("hi")],
            model: None,
            provider: None,
            usage: Usage {
                input: 1000,
                output: 200,
                cache_read: 0,
                cache_write: 0,
            },
            stop_reason: Some(StopReason::EndTurn),
            timestamp: None,
        });
        // trailing user message after the assistant usage
        let trailing = AgentMessage::user_text("12345678"); // 8/4 = 2 tokens
        let est = estimate_context_tokens(&[assistant, trailing]);
        assert_eq!(est.usage_tokens, 1200);
        assert_eq!(est.trailing_tokens, 2);
        assert_eq!(est.tokens, 1202);
        assert_eq!(est.last_usage_index, Some(0));
    }

    #[test]
    fn estimate_context_tokens_without_usage_sums_estimates() {
        let est = estimate_context_tokens(&[
            AgentMessage::user_text("12345678"), // 2
            AgentMessage::user_text("1234"),     // 1
        ]);
        assert_eq!(est.tokens, 3);
        assert_eq!(est.last_usage_index, None);
    }

    // ── cut-point logic ────────────────────────────────────────────────────────

    #[test]
    fn find_cut_point_keeps_recent_token_budget() {
        // Build a transcript of user messages each ~25 tokens (100 chars).
        // With keep_recent_tokens = 50, the cut should keep roughly the last 2-3.
        let big = "x".repeat(100); // 25 tokens each
        let mut entries = Vec::new();
        let mut parent: Option<String> = None;
        for i in 0..6 {
            let id = format!("e{i}");
            entries.push(user_entry(&id, parent.as_deref(), &big));
            parent = Some(id);
        }
        let cut = find_cut_point(&entries, 0, entries.len(), 50);
        // Accumulating from the end: e5(25), e4(50) >= 50 → stop at i=4; the first
        // cut point >= 4 is index 4. All entries are user messages → not a split turn.
        assert_eq!(cut.first_kept_entry_index, 4);
        assert!(!cut.is_split_turn);
        assert_eq!(cut.turn_start_index, None);
    }

    #[test]
    fn find_cut_point_no_valid_points_returns_start() {
        // A single tool-result message is NOT a valid cut point.
        let entries = vec![entry(
            "e0",
            None,
            EntryKind::Message {
                message: AgentMessage::ToolResult(pi_ai::ToolResultMessage {
                    tool_call_id: "c".into(),
                    tool_name: "t".into(),
                    content: vec![Content::text("r")],
                    is_error: false,
                    timestamp: None,
                }),
            },
        )];
        let cut = find_cut_point(&entries, 0, entries.len(), 10);
        assert_eq!(cut.first_kept_entry_index, 0);
        assert!(!cut.is_split_turn);
    }

    #[test]
    fn find_cut_point_detects_split_turn() {
        // user, assistant, assistant — cut lands on an assistant (not user) so the
        // turn-start lookup finds the leading user → split turn.
        let entries = vec![
            user_entry("e0", None, &"u".repeat(40)), // 10 tokens
            assistant_entry("e1", Some("e0"), &"a".repeat(200)), // 50 tokens
            assistant_entry("e2", Some("e1"), &"b".repeat(200)), // 50 tokens
        ];
        // keep_recent = 60: from end e2(50), e1(50)>=60 → stop at i=1; first cut >=1 is 1.
        let cut = find_cut_point(&entries, 0, entries.len(), 60);
        assert_eq!(cut.first_kept_entry_index, 1);
        assert!(cut.is_split_turn, "cut on an assistant splits the turn");
        assert_eq!(cut.turn_start_index, Some(0));
    }

    // ── prepare_compaction ─────────────────────────────────────────────────────

    #[test]
    fn prepare_compaction_on_short_branch_returns_none_when_last_is_compaction() {
        let entries = vec![entry(
            "c0",
            None,
            EntryKind::Compaction {
                summary: "s".into(),
                first_kept_entry_id: "x".into(),
                tokens_before: 1,
                details: None,
                from_hook: None,
            },
        )];
        let prep = prepare_compaction(&entries, &DEFAULT_COMPACTION_SETTINGS).unwrap();
        assert!(prep.is_none());
    }

    #[test]
    fn prepare_compaction_on_empty_returns_none() {
        let prep = prepare_compaction(&[], &DEFAULT_COMPACTION_SETTINGS).unwrap();
        assert!(prep.is_none());
    }

    #[test]
    fn prepare_compaction_picks_cut_point_and_collects_history() {
        let big = "z".repeat(100); // 25 tokens each
        let mut entries = Vec::new();
        let mut parent: Option<String> = None;
        for i in 0..6 {
            let id = format!("e{i}");
            entries.push(user_entry(&id, parent.as_deref(), &big));
            parent = Some(id);
        }
        let settings = CompactionSettings {
            enabled: true,
            reserve_tokens: 100,
            keep_recent_tokens: 50,
        };
        let prep = prepare_compaction(&entries, &settings)
            .unwrap()
            .expect("preparation present");
        // Cut at e4 → history e0..e3 summarized (4 messages).
        assert_eq!(prep.first_kept_entry_id, "e4");
        assert_eq!(prep.messages_to_summarize.len(), 4);
        assert!(!prep.is_split_turn);
    }

    // ── compact (faux summary round-trip) ──────────────────────────────────────

    #[tokio::test]
    async fn compact_returns_faux_summary_with_prepared_ids() {
        let big = "z".repeat(100);
        let mut entries = Vec::new();
        let mut parent: Option<String> = None;
        for i in 0..6 {
            let id = format!("e{i}");
            entries.push(user_entry(&id, parent.as_deref(), &big));
            parent = Some(id);
        }
        let settings = CompactionSettings {
            enabled: true,
            reserve_tokens: 100,
            keep_recent_tokens: 50,
        };
        let prep = prepare_compaction(&entries, &settings).unwrap().unwrap();

        let faux = FauxProvider::new();
        faux.push_text("## Goal\nThe compacted summary.");
        let provider: Arc<dyn LlmProvider> = Arc::new(faux);

        let result = compact(&provider, &prep, &model(), None, None)
            .await
            .unwrap();
        assert!(result
            .summary
            .starts_with("## Goal\nThe compacted summary."));
        assert_eq!(result.first_kept_entry_id, "e4");
        assert_eq!(result.tokens_before, prep.tokens_before);
    }

    #[tokio::test]
    async fn compact_appends_file_operations_to_summary() {
        // An assistant tool call (read a.txt) in the summarized history surfaces in
        // the summary's <read-files> footer.
        let read_call = AgentMessage::Assistant(AssistantMessage {
            content: vec![Content::ToolCall(ToolCall {
                id: "c".into(),
                name: "read".into(),
                arguments: json!({ "path": "a.txt" }),
                thought_signature: None,
            })],
            model: None,
            provider: None,
            usage: Usage::default(),
            stop_reason: None,
            timestamp: None,
        });
        let big = "z".repeat(100);
        let entries = vec![
            entry("e0", None, EntryKind::Message { message: read_call }),
            user_entry("e1", Some("e0"), &big),
            user_entry("e2", Some("e1"), &big),
            user_entry("e3", Some("e2"), &big),
        ];
        let settings = CompactionSettings {
            enabled: true,
            reserve_tokens: 100,
            keep_recent_tokens: 30,
        };
        let prep = prepare_compaction(&entries, &settings).unwrap().unwrap();
        let faux = FauxProvider::new();
        faux.push_text("summary body");
        let provider: Arc<dyn LlmProvider> = Arc::new(faux);
        let result = compact(&provider, &prep, &model(), None, None)
            .await
            .unwrap();
        assert!(
            result
                .summary
                .contains("<read-files>\na.txt\n</read-files>"),
            "summary={}",
            result.summary
        );
    }

    /// A provider that records the system prompt + user prompt it received.
    struct CapturingProvider {
        inner: FauxProvider,
        captured: std::sync::Arc<std::sync::Mutex<Vec<String>>>,
    }

    #[async_trait]
    impl LlmProvider for CapturingProvider {
        async fn stream(&self, request: StreamRequest) -> EventStream {
            let user_text: String = request
                .context
                .messages
                .iter()
                .filter_map(|m| match m {
                    Message::User(u) => Some(
                        u.content
                            .iter()
                            .filter_map(|c| match c {
                                Content::Text { text, .. } => Some(text.clone()),
                                _ => None,
                            })
                            .collect::<String>(),
                    ),
                    _ => None,
                })
                .collect();
            self.captured.lock().unwrap().push(user_text);
            self.inner.stream(request).await
        }
    }

    #[tokio::test]
    async fn generate_summary_uses_update_prompt_when_previous_summary_present() {
        let captured = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let inner = FauxProvider::new();
        inner.push_text("updated summary");
        let provider: Arc<dyn LlmProvider> = Arc::new(CapturingProvider {
            inner,
            captured: std::sync::Arc::clone(&captured),
        });
        let messages = vec![AgentMessage::user_text("new work")];
        let out = generate_summary(
            &provider,
            &messages,
            &model(),
            16384,
            None,
            Some("previous summary text"),
            None,
        )
        .await
        .unwrap();
        assert_eq!(out, "updated summary");
        let prompt = &captured.lock().unwrap()[0];
        assert!(
            prompt.contains("<previous-summary>\nprevious summary text\n</previous-summary>"),
            "prompt={prompt}"
        );
        assert!(prompt.contains("NEW conversation messages"));
    }
}
