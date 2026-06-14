//! `AgentHarness::navigate_tree()` — durable session-tree navigation with optional
//! branch summarization.
//!
//! Faithful port of `agent-harness.ts:764–862`: busy-guard (phase=BranchSummary),
//! collect the diverged entries, fire `session_before_tree` (may cancel / supply a
//! summary / override instructions), optionally `generate_branch_summary`, compute
//! the new leaf (a user/custom_message target rewinds to its parent and returns its
//! editor text), `move_to`, then fire `session_tree`.
//!
//! Slim-Rust deviation: the same auth drop as `compact()` — summarization runs
//! through the injected provider, so `getApiKeyAndHeaders`/`auth` are absent.

use pi_ai::Content;
use serde_json::Value;

use crate::harness::compaction::{
    collect_entries_for_branch_summary, generate_branch_summary, BranchSummaryError,
    GenerateBranchSummaryOptions,
};
use crate::harness::session::{BranchSummary, EntryKind, SessionEntry, SessionStorage};
use crate::messages::AgentMessage;

use super::types::{
    AgentHarnessOwnEvent, HarnessEventResult, NavigateTreeOptions, NavigateTreeResult,
    SessionBeforeTreeResult, TreePreparation,
};
use super::{
    session_error, AgentHarness, AgentHarnessError, AgentHarnessErrorCode, AgentHarnessPhase,
};

/// Join the text blocks of a content list (mirrors the TS editor-text extraction).
fn join_text_blocks(content: &[Content]) -> String {
    content
        .iter()
        .filter_map(|c| match c {
            Content::Text { text, .. } => Some(text.as_str()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("")
}

/// Extract editor text from a `custom_message` entry's `content` JSON value
/// (`string | (TextContent | ImageContent)[]`).
fn editor_text_from_custom_content(content: &Value) -> String {
    match content {
        Value::String(s) => s.clone(),
        Value::Array(blocks) => blocks
            .iter()
            .filter_map(|b| {
                if b.get("type").and_then(|t| t.as_str()) == Some("text") {
                    b.get("text").and_then(|t| t.as_str())
                } else {
                    None
                }
            })
            .collect::<Vec<_>>()
            .join(""),
        _ => String::new(),
    }
}

impl<S: SessionStorage + 'static> AgentHarness<S> {
    /// Navigate the session tree to `target_id`, optionally summarizing the branch
    /// being left. Ports `navigateTree`.
    pub async fn navigate_tree(
        &self,
        target_id: &str,
        options: NavigateTreeOptions,
    ) -> Result<NavigateTreeResult, AgentHarnessError> {
        {
            let mut state = self.shared.state.lock().await;
            if state.phase != AgentHarnessPhase::Idle {
                return Err(AgentHarnessError::new(
                    AgentHarnessErrorCode::Busy,
                    "navigateTree() requires idle harness",
                ));
            }
            state.phase = AgentHarnessPhase::BranchSummary;
        }

        let result = self.navigate_tree_inner(target_id, options).await;
        self.shared.state.lock().await.phase = AgentHarnessPhase::Idle;
        result
    }

    async fn navigate_tree_inner(
        &self,
        target_id: &str,
        options: NavigateTreeOptions,
    ) -> Result<NavigateTreeResult, AgentHarnessError> {
        let session = &self.shared.session;

        let old_leaf_id = session.get_leaf_id().await.map_err(session_error)?;
        if old_leaf_id.as_deref() == Some(target_id) {
            return Ok(NavigateTreeResult {
                cancelled: false,
                ..Default::default()
            });
        }

        let target_entry = session
            .get_entry(target_id)
            .await
            .map_err(session_error)?
            .ok_or_else(|| {
                AgentHarnessError::new(
                    AgentHarnessErrorCode::InvalidArgument,
                    format!("Entry {target_id} not found"),
                )
            })?;

        let collected =
            collect_entries_for_branch_summary(session, old_leaf_id.as_deref(), target_id)
                .await
                .map_err(session_error)?;
        let entries = collected.entries;

        let preparation = TreePreparation {
            target_id: target_id.to_string(),
            old_leaf_id: old_leaf_id.clone(),
            common_ancestor_id: collected.common_ancestor_id,
            entries_to_summarize: entries.clone(),
            user_wants_summary: options.summarize,
            custom_instructions: options.custom_instructions.clone(),
            replace_instructions: options.replace_instructions,
            label: options.label.clone(),
        };

        // session_before_tree hook: may cancel / provide a summary / override instr.
        let hook_result = self
            .shared
            .emit_hook(AgentHarnessOwnEvent::SessionBeforeTree {
                preparation: preparation.clone(),
            })
            .await?;
        let hook: SessionBeforeTreeResult = match hook_result {
            Some(HarnessEventResult::SessionBeforeTree(r)) => r,
            _ => SessionBeforeTreeResult::default(),
        };
        if hook.cancel.unwrap_or(false) {
            return Ok(NavigateTreeResult {
                cancelled: true,
                ..Default::default()
            });
        }

        let hook_provided_summary = hook.summary.is_some();
        let mut summary_text: Option<String> = hook.summary.as_ref().map(|s| s.summary.clone());
        let mut summary_details: Option<Value> =
            hook.summary.as_ref().and_then(|s| s.details.clone());

        // Generate a summary if none was provided AND the caller wants one.
        if summary_text.is_none() && options.summarize && !entries.is_empty() {
            let model = { self.shared.state.lock().await.model.clone() };
            let gen_options = GenerateBranchSummaryOptions {
                custom_instructions: hook
                    .custom_instructions
                    .clone()
                    .or_else(|| options.custom_instructions.clone()),
                replace_instructions: hook
                    .replace_instructions
                    .or(options.replace_instructions)
                    .unwrap_or(false),
                reserve_tokens: None,
            };
            match generate_branch_summary(&self.provider, &entries, &model, &gen_options).await {
                Ok(branch_summary) => {
                    summary_text = Some(branch_summary.summary);
                    summary_details = Some(serde_json::json!({
                        "readFiles": branch_summary.read_files,
                        "modifiedFiles": branch_summary.modified_files,
                    }));
                }
                Err(BranchSummaryError::Aborted(_)) => {
                    return Ok(NavigateTreeResult {
                        cancelled: true,
                        ..Default::default()
                    });
                }
                Err(e) => {
                    return Err(AgentHarnessError::with_source(
                        AgentHarnessErrorCode::BranchSummary,
                        e.to_string(),
                        Box::new(e),
                    ));
                }
            }
        }

        // Compute the new leaf. A user/custom_message target rewinds to its parent
        // and returns its editor text (pi's "edit a previous message" path).
        let (new_leaf_id, editor_text) = compute_new_leaf(target_id, &target_entry);

        let summary = summary_text.clone().map(|summary| BranchSummary {
            summary,
            details: summary_details.clone(),
            from_hook: Some(hook_provided_summary),
        });
        let summary_id = session
            .move_to(new_leaf_id, summary)
            .await
            .map_err(session_error)?;

        let mut summary_entry: Option<SessionEntry> = None;
        if let Some(id) = summary_id {
            if let Some(entry) = session.get_entry(&id).await.map_err(session_error)? {
                if matches!(entry.kind, EntryKind::BranchSummary { .. }) {
                    summary_entry = Some(entry);
                }
            }
        }

        let new_leaf_after = session.get_leaf_id().await.map_err(session_error)?;
        self.emit_own(AgentHarnessOwnEvent::SessionTree {
            new_leaf_id: new_leaf_after,
            old_leaf_id,
            summary_entry: summary_entry.clone(),
            from_hook: hook_provided_summary,
        })
        .await?;

        Ok(NavigateTreeResult {
            cancelled: false,
            editor_text,
            summary_entry,
        })
    }
}

/// Compute the move target and optional editor text for a navigation target.
/// Mirrors agent-harness.ts:815–838.
fn compute_new_leaf(
    target_id: &str,
    target_entry: &SessionEntry,
) -> (Option<String>, Option<String>) {
    match &target_entry.kind {
        EntryKind::Message {
            message: AgentMessage::User(u),
        } => (
            target_entry.base.parent_id.clone(),
            Some(join_text_blocks(&u.content)),
        ),
        EntryKind::CustomMessage { content, .. } => (
            target_entry.base.parent_id.clone(),
            Some(editor_text_from_custom_content(content)),
        ),
        _ => (Some(target_id.to_string()), None),
    }
}
