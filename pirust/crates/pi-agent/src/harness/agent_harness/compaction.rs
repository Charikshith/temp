//! `AgentHarness::compact()` — the durable compaction entry point.
//!
//! Faithful port of `agent-harness.ts:708–762`: busy-guard (phase=Compaction),
//! read the branch, `prepare_compaction`, fire `session_before_compact` (which may
//! cancel or supply a summary), `compact` via the provider unless the hook supplied
//! one, `append_compaction`, then fire `session_compact`.
//!
//! Slim-Rust deviation: the TS method resolves `apiKey`/`headers` via
//! `getApiKeyAndHeaders` and errors `auth` when absent. The Rust harness has no auth
//! plumbing (the provider is an injected `Arc<dyn LlmProvider>`), so that check is
//! dropped; everything else mirrors the TS control flow.

use crate::harness::compaction::{
    compact, prepare_compaction, CompactionDetails, CompactionResult, DEFAULT_COMPACTION_SETTINGS,
};
use crate::harness::session::{EntryKind, SessionStorage};

use super::types::{
    compaction_error, AgentHarnessOwnEvent, HarnessEventResult, SessionBeforeCompactResult,
};
use super::{
    session_error, AgentHarness, AgentHarnessError, AgentHarnessErrorCode, AgentHarnessPhase,
};

impl<S: SessionStorage + 'static> AgentHarness<S> {
    /// Compact the current branch's history into a summary entry.
    ///
    /// Returns the generated [`CompactionResult`]. Errors `busy` when not idle,
    /// `compaction` when there is nothing to compact or the hook cancels, and
    /// `compaction`/`session` for downstream failures. Ports `compact`.
    pub async fn compact(
        &self,
        custom_instructions: Option<&str>,
    ) -> Result<CompactionResult, AgentHarnessError> {
        // Busy-guard: must be idle, then flip to Compaction for the duration.
        {
            let mut state = self.shared.state.lock().await;
            if state.phase != AgentHarnessPhase::Idle {
                return Err(AgentHarnessError::new(
                    AgentHarnessErrorCode::Busy,
                    "compact() requires idle harness",
                ));
            }
            state.phase = AgentHarnessPhase::Compaction;
        }

        let result = self.compact_inner(custom_instructions).await;

        // Always return to idle (TS `finally`).
        self.shared.state.lock().await.phase = AgentHarnessPhase::Idle;
        result
    }

    async fn compact_inner(
        &self,
        custom_instructions: Option<&str>,
    ) -> Result<CompactionResult, AgentHarnessError> {
        let (model, thinking_level) = {
            let state = self.shared.state.lock().await;
            (state.model.clone(), state.thinking_level)
        };

        let branch_entries = self
            .shared
            .session
            .get_branch(None)
            .await
            .map_err(session_error)?;

        let preparation = prepare_compaction(&branch_entries, &DEFAULT_COMPACTION_SETTINGS)
            .map_err(compaction_error)?
            .ok_or_else(|| {
                AgentHarnessError::new(AgentHarnessErrorCode::Compaction, "Nothing to compact")
            })?;

        // session_before_compact hook: may cancel or provide a summary verbatim.
        let hook_result = self
            .shared
            .emit_hook(AgentHarnessOwnEvent::SessionBeforeCompact {
                preparation: preparation.clone(),
                branch_entries: branch_entries.clone(),
                custom_instructions: custom_instructions.map(str::to_string),
            })
            .await?;
        let hook: SessionBeforeCompactResult = match hook_result {
            Some(HarnessEventResult::SessionBeforeCompact(r)) => r,
            _ => SessionBeforeCompactResult::default(),
        };
        if hook.cancel.unwrap_or(false) {
            return Err(AgentHarnessError::new(
                AgentHarnessErrorCode::Compaction,
                "Compaction cancelled",
            ));
        }

        let provided = hook.compaction.clone();
        let result = match &provided {
            Some(r) => r.clone(),
            None => compact(
                &self.provider,
                &preparation,
                &model,
                custom_instructions,
                Some(thinking_level),
            )
            .await
            .map_err(compaction_error)?,
        };

        let details_value = result.details.as_ref().map(CompactionDetails::to_value);
        let entry_id = self
            .shared
            .session
            .append_compaction(
                result.summary.clone(),
                result.first_kept_entry_id.clone(),
                result.tokens_before,
                details_value,
                Some(provided.is_some()),
            )
            .await
            .map_err(session_error)?;

        if let Some(entry) = self
            .shared
            .session
            .get_entry(&entry_id)
            .await
            .map_err(session_error)?
        {
            if matches!(entry.kind, EntryKind::Compaction { .. }) {
                self.emit_own(AgentHarnessOwnEvent::SessionCompact {
                    compaction_entry: entry,
                    from_hook: provided.is_some(),
                })
                .await?;
            }
        }

        Ok(result)
    }
}
