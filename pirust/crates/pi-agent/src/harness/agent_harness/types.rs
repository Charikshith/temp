//! AgentHarness types: errors, phase, pending writes, stream options, resources,
//! and the harness event + hook-result types.
//!
//! Faithfully ports `harness/types.ts` (the AgentHarness-facing surface) and the
//! event/result types from `agent-harness.ts`.
//!
//! Slim-Rust notes:
//!   - The Rust `pi-ai` port has no `Transport`/header/metadata plumbing in
//!     `StreamOptions` (it carries `max_tokens`/`thinking_level`/`temperature`).
//!     `AgentHarnessStreamOptions` keeps the *shape* of pi's curated provider
//!     options as placeholders for the real-provider era; under the faux provider
//!     they are inert except for `before_provider_request` hook patching.
//!   - `Skill`/`PromptTemplate` are minimal placeholder structs (Phase 9).

use std::collections::BTreeMap;

use pi_ai::{Content, Model, ThinkingLevel};
use serde_json::Value;
use thiserror::Error;

use crate::harness::compaction::{CompactionError, CompactionPreparation, CompactionResult};
use crate::harness::session::{SessionEntry, SessionError};
use crate::types::{AgentEvent, AgentMessage};

// ---------------------------------------------------------------------------
// Error
// ---------------------------------------------------------------------------

/// Stable top-level classification for an [`AgentHarnessError`].
///
/// Ports `AgentHarnessErrorCode` from `types.ts`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AgentHarnessErrorCode {
    Busy,
    InvalidState,
    InvalidArgument,
    Session,
    Hook,
    Auth,
    Compaction,
    BranchSummary,
    Unknown,
}

/// Public AgentHarness failure with a stable top-level classification.
///
/// Ports the `AgentHarnessError` class from `types.ts`.
#[derive(Debug, Error)]
#[error("{code:?}: {message}")]
pub struct AgentHarnessError {
    pub code: AgentHarnessErrorCode,
    pub message: String,
    #[source]
    pub source: Option<Box<dyn std::error::Error + Send + Sync>>,
}

impl AgentHarnessError {
    pub fn new(code: AgentHarnessErrorCode, message: impl Into<String>) -> Self {
        AgentHarnessError {
            code,
            message: message.into(),
            source: None,
        }
    }

    pub fn with_source(
        code: AgentHarnessErrorCode,
        message: impl Into<String>,
        source: Box<dyn std::error::Error + Send + Sync>,
    ) -> Self {
        AgentHarnessError {
            code,
            message: message.into(),
            source: Some(source),
        }
    }
}

/// Map an arbitrary error into an [`AgentHarnessError`].
///
/// Ports `normalizeHarnessError`: `SessionError`/`CompactionError`/`BranchSummaryError`
/// map to their dedicated codes; everything else falls back to `fallback_code`.
/// (Compaction/BranchSummary errors do not exist yet in the Rust port — Phase 8 —
/// so only the `SessionError` arm and the fallback are wired here.)
pub fn normalize_harness_error(
    error: AgentHarnessError,
    _fallback_code: AgentHarnessErrorCode,
) -> AgentHarnessError {
    // An AgentHarnessError keeps its own code (matches the TS `instanceof` short-circuit).
    error
}

/// Wrap a [`SessionError`] as an [`AgentHarnessError`] with the `session` code,
/// mirroring `normalizeHarnessError`'s SessionError arm.
pub fn session_error(error: SessionError) -> AgentHarnessError {
    AgentHarnessError::with_source(
        AgentHarnessErrorCode::Session,
        error.to_string(),
        Box::new(error),
    )
}

/// Wrap a [`CompactionError`] as an [`AgentHarnessError`] with the `compaction`
/// code, mirroring `normalizeHarnessError`'s CompactionError arm.
pub fn compaction_error(error: CompactionError) -> AgentHarnessError {
    AgentHarnessError::with_source(
        AgentHarnessErrorCode::Compaction,
        error.to_string(),
        Box::new(error),
    )
}

// ---------------------------------------------------------------------------
// Phase
// ---------------------------------------------------------------------------

/// Lifecycle phase of an [`crate::harness::agent_harness::AgentHarness`].
///
/// Ports `AgentHarnessPhase`. `Compaction`/`BranchSummary` are reachable only via
/// the Phase 8 methods; `Idle`/`Turn` cover Phase 7.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AgentHarnessPhase {
    #[default]
    Idle,
    Turn,
    Compaction,
    BranchSummary,
    Retry,
}

// ---------------------------------------------------------------------------
// Pending session writes
// ---------------------------------------------------------------------------

/// A durable session mutation deferred while a run is active, flushed at turn
/// boundaries. Mirrors pi's `PendingSessionWrite` (a `SessionTreeEntry` minus its
/// `id`/`parentId`/`timestamp`).
#[derive(Debug, Clone, PartialEq)]
pub enum PendingSessionWrite {
    Message {
        message: AgentMessage,
    },
    ModelChange {
        provider: String,
        model_id: String,
    },
    ThinkingLevelChange {
        thinking_level: String,
    },
    ActiveToolsChange {
        active_tool_names: Vec<String>,
    },
    Custom {
        custom_type: String,
        data: Option<Value>,
    },
    CustomMessage {
        custom_type: String,
        content: Value,
        display: bool,
        details: Option<Value>,
    },
    Label {
        target_id: String,
        label: Option<String>,
    },
    SessionInfo {
        name: Option<String>,
    },
    Leaf {
        target_id: Option<String>,
    },
}

// ---------------------------------------------------------------------------
// Stream options (+ patch)
// ---------------------------------------------------------------------------

/// Curated provider request options owned by the harness and snapshotted per turn.
///
/// Ports `AgentHarnessStreamOptions`. Under the faux provider only `headers`/
/// `metadata` round-trip through the `before_provider_request` hook; the numeric
/// transport knobs are placeholders for the real-provider era.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct AgentHarnessStreamOptions {
    /// Preferred transport name (placeholder; pi's `Transport`).
    pub transport: Option<String>,
    pub timeout_ms: Option<u64>,
    pub max_retries: Option<u32>,
    pub max_retry_delay_ms: Option<u64>,
    pub cache_retention: Option<String>,
    pub headers: Option<BTreeMap<String, String>>,
    pub metadata: Option<BTreeMap<String, Value>>,
}

/// One field of a [`AgentHarnessStreamOptionsPatch`].
///
/// `Keep` leaves the base value untouched (TS: key absent from the patch object);
/// `Set(v)` overwrites; `Clear` removes (TS: explicit `undefined`).
#[derive(Debug, Clone, Default, PartialEq)]
pub enum PatchField<T> {
    /// Field absent from the patch — leave the base value as-is.
    #[default]
    Keep,
    /// Replace the base value.
    Set(T),
    /// Clear the base value (set to `None`).
    Clear,
}

/// A map-valued patch entry: `Set` overwrites a key, `Delete` removes it.
#[derive(Debug, Clone, PartialEq)]
pub enum MapPatchOp<T> {
    Set(T),
    Delete,
}

/// Per-request stream option patch returned by `before_provider_request`.
///
/// Ports `AgentHarnessStreamOptionsPatch`. Header/metadata patches use the
/// `Keep`/`Clear`/per-key map semantics from the TS `applyStreamOptionsPatch`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct AgentHarnessStreamOptionsPatch {
    pub transport: PatchField<String>,
    pub timeout_ms: PatchField<u64>,
    pub max_retries: PatchField<u32>,
    pub max_retry_delay_ms: PatchField<u64>,
    pub cache_retention: PatchField<String>,
    /// `Keep` = leave headers untouched; `Set(None)` = clear all headers;
    /// `Set(Some(map))` = per-key add (`Set`) / delete (`Delete`).
    pub headers: PatchField<Option<BTreeMap<String, MapPatchOp<String>>>>,
    pub metadata: PatchField<Option<BTreeMap<String, MapPatchOp<Value>>>>,
}

fn apply_field<T: Clone>(base: &mut Option<T>, patch: &PatchField<T>) {
    match patch {
        PatchField::Keep => {}
        PatchField::Set(v) => *base = Some(v.clone()),
        PatchField::Clear => *base = None,
    }
}

fn apply_map<T: Clone>(
    base: &mut Option<BTreeMap<String, T>>,
    patch: &PatchField<Option<BTreeMap<String, MapPatchOp<T>>>>,
) {
    match patch {
        PatchField::Keep => {}
        PatchField::Clear => *base = None,
        PatchField::Set(None) => *base = None,
        PatchField::Set(Some(ops)) => {
            let mut map = base.take().unwrap_or_default();
            for (key, op) in ops {
                match op {
                    MapPatchOp::Set(v) => {
                        map.insert(key.clone(), v.clone());
                    }
                    MapPatchOp::Delete => {
                        map.remove(key);
                    }
                }
            }
            // TS: an emptied map collapses to `undefined`.
            *base = if map.is_empty() { None } else { Some(map) };
        }
    }
}

impl AgentHarnessStreamOptions {
    /// Apply a patch, returning a new options value.
    ///
    /// Ports `applyStreamOptionsPatch`: scalar fields are set/cleared, header and
    /// metadata maps add/delete per key (an empty map collapses to `None`).
    pub fn apply_patch(&self, patch: &AgentHarnessStreamOptionsPatch) -> Self {
        let mut result = self.clone();
        apply_field(&mut result.transport, &patch.transport);
        apply_field(&mut result.timeout_ms, &patch.timeout_ms);
        apply_field(&mut result.max_retries, &patch.max_retries);
        apply_field(&mut result.max_retry_delay_ms, &patch.max_retry_delay_ms);
        apply_field(&mut result.cache_retention, &patch.cache_retention);
        apply_map(&mut result.headers, &patch.headers);
        apply_map(&mut result.metadata, &patch.metadata);
        result
    }
}

/// Merge multiple optional header maps left-to-right (later wins). Returns `None`
/// when no input map was present. Ports `mergeHeaders`.
pub fn merge_headers(
    maps: &[Option<BTreeMap<String, String>>],
) -> Option<BTreeMap<String, String>> {
    let mut merged = BTreeMap::new();
    let mut has = false;
    for entry in maps.iter().flatten() {
        for (k, v) in entry {
            merged.insert(k.clone(), v.clone());
        }
        has = true;
    }
    if has {
        Some(merged)
    } else {
        None
    }
}

// ---------------------------------------------------------------------------
// Resources (Phase 9 placeholders)
// ---------------------------------------------------------------------------

/// Skill loaded from a `SKILL.md` file or provided by an application.
/// Minimal placeholder; the full surface arrives in Phase 9.
#[derive(Debug, Clone, PartialEq)]
pub struct Skill {
    pub name: String,
    pub description: String,
    pub content: String,
    pub file_path: String,
    pub disable_model_invocation: bool,
}

/// Prompt template formatted into a prompt for explicit invocation.
/// Minimal placeholder; the full surface arrives in Phase 9.
#[derive(Debug, Clone, PartialEq)]
pub struct PromptTemplate {
    pub name: String,
    pub description: Option<String>,
    pub content: String,
}

/// Resources made available to explicit invocation methods and system-prompt callbacks.
///
/// Ports `AgentHarnessResources`. Skills/templates are Phase 9; kept as slim vectors.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct AgentHarnessResources {
    pub skills: Vec<Skill>,
    pub prompt_templates: Vec<PromptTemplate>,
}

// ---------------------------------------------------------------------------
// Harness "own" events
// ---------------------------------------------------------------------------

/// Source of a model/tools update event.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UpdateSource {
    Set,
    Restore,
}

/// Events the harness emits itself (in addition to forwarded loop [`AgentEvent`]s).
///
/// Ports `AgentHarnessOwnEvent`. The Phase 8 session_* compaction/tree events are
/// omitted (deferred). The hookable events carry their own typed result via
/// [`HarnessEventResult`].
#[derive(Debug, Clone, PartialEq)]
pub enum AgentHarnessOwnEvent {
    QueueUpdate {
        steer: Vec<AgentMessage>,
        follow_up: Vec<AgentMessage>,
        next_turn: Vec<AgentMessage>,
    },
    SavePoint {
        had_pending_mutations: bool,
    },
    Abort {
        cleared_steer: Vec<AgentMessage>,
        cleared_follow_up: Vec<AgentMessage>,
    },
    Settled {
        next_turn_count: usize,
    },
    BeforeAgentStart {
        prompt: String,
        images: Vec<Content>,
        system_prompt: String,
        resources: AgentHarnessResources,
    },
    Context {
        messages: Vec<AgentMessage>,
    },
    BeforeProviderRequest {
        model: Model,
        session_id: String,
        stream_options: AgentHarnessStreamOptions,
    },
    BeforeProviderPayload {
        model: Model,
        payload: Value,
    },
    AfterProviderResponse {
        status: u16,
        headers: BTreeMap<String, String>,
    },
    ToolCall {
        tool_call_id: String,
        tool_name: String,
        input: Value,
    },
    ToolResult {
        tool_call_id: String,
        tool_name: String,
        input: Value,
        content: Vec<Content>,
        details: Value,
        is_error: bool,
    },
    /// Fired before a compaction summary is generated. A hook may cancel or supply
    /// a ready-made summary. Ports `SessionBeforeCompactEvent`.
    SessionBeforeCompact {
        preparation: CompactionPreparation,
        branch_entries: Vec<SessionEntry>,
        custom_instructions: Option<String>,
    },
    /// Fired after a compaction entry is appended. Ports `SessionCompactEvent`.
    SessionCompact {
        compaction_entry: SessionEntry,
        from_hook: bool,
    },
    /// Fired before tree navigation summarizes the abandoned branch. A hook may
    /// cancel or supply a summary. Ports `SessionBeforeTreeEvent`.
    SessionBeforeTree {
        preparation: TreePreparation,
    },
    /// Fired after tree navigation moves the leaf. Ports `SessionTreeEvent`.
    SessionTree {
        new_leaf_id: Option<String>,
        old_leaf_id: Option<String>,
        summary_entry: Option<SessionEntry>,
        from_hook: bool,
    },
    ModelUpdate {
        model: Model,
        previous_model: Option<Model>,
        source: UpdateSource,
    },
    ThinkingLevelUpdate {
        level: ThinkingLevel,
        previous_level: ThinkingLevel,
    },
    ToolsUpdate {
        tool_names: Vec<String>,
        previous_tool_names: Vec<String>,
        active_tool_names: Vec<String>,
        previous_active_tool_names: Vec<String>,
        source: UpdateSource,
    },
    ResourcesUpdate {
        resources: AgentHarnessResources,
        previous_resources: AgentHarnessResources,
    },
}

/// A unified event seen by `subscribe` listeners: either a forwarded loop event or
/// a harness "own" event. Ports `AgentHarnessEvent = AgentEvent | AgentHarnessOwnEvent`.
#[derive(Debug, Clone, PartialEq)]
pub enum AgentHarnessEvent {
    Agent(AgentEvent),
    Own(AgentHarnessOwnEvent),
}

// ---------------------------------------------------------------------------
// Hook result types
// ---------------------------------------------------------------------------

/// Result a `before_agent_start` hook may return. Ports `BeforeAgentStartResult`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct BeforeAgentStartResult {
    pub messages: Option<Vec<AgentMessage>>,
    pub system_prompt: Option<String>,
}

/// Result a `context` hook may return. Ports `ContextResult`.
#[derive(Debug, Clone, PartialEq)]
pub struct ContextResult {
    pub messages: Vec<AgentMessage>,
}

/// Result a `before_provider_request` hook may return. Ports `BeforeProviderRequestResult`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct BeforeProviderRequestResult {
    pub stream_options: Option<AgentHarnessStreamOptionsPatch>,
}

/// Result a `before_provider_payload` hook may return. Ports `BeforeProviderPayloadResult`.
#[derive(Debug, Clone, PartialEq)]
pub struct BeforeProviderPayloadResult {
    pub payload: Value,
}

/// Result a `tool_call` hook may return. Ports `ToolCallResult`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ToolCallResult {
    pub block: Option<bool>,
    pub reason: Option<String>,
}

/// Patch a `tool_result` hook may return. Ports `ToolResultPatch`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ToolResultPatch {
    pub content: Option<Vec<Content>>,
    pub details: Option<Value>,
    pub is_error: Option<bool>,
    pub terminate: Option<bool>,
}

/// Result a `session_before_compact` hook may return. Ports `SessionBeforeCompactResult`.
///
/// `cancel` aborts the compaction; `compaction` supplies a ready-made summary that
/// is used verbatim instead of calling the provider.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SessionBeforeCompactResult {
    pub cancel: Option<bool>,
    pub compaction: Option<CompactionResult>,
}

/// A summary payload (text + optional details) a tree hook may provide.
/// Ports the `{ summary, details? }` shape of `SessionBeforeTreeResult.summary`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct BranchSummaryProvided {
    pub summary: String,
    pub details: Option<Value>,
}

/// Result a `session_before_tree` hook may return. Ports `SessionBeforeTreeResult`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SessionBeforeTreeResult {
    pub cancel: Option<bool>,
    pub summary: Option<BranchSummaryProvided>,
    pub custom_instructions: Option<String>,
    pub replace_instructions: Option<bool>,
    pub label: Option<String>,
}

/// Prepared inputs for tree navigation, passed to the `session_before_tree` hook.
/// Ports `TreePreparation`.
#[derive(Debug, Clone, PartialEq)]
pub struct TreePreparation {
    pub target_id: String,
    pub old_leaf_id: Option<String>,
    pub common_ancestor_id: Option<String>,
    pub entries_to_summarize: Vec<SessionEntry>,
    pub user_wants_summary: bool,
    pub custom_instructions: Option<String>,
    pub replace_instructions: Option<bool>,
    pub label: Option<String>,
}

/// Result of [`crate::harness::agent_harness::AgentHarness::navigate_tree`].
/// Ports `NavigateTreeResult`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct NavigateTreeResult {
    pub cancelled: bool,
    pub editor_text: Option<String>,
    pub summary_entry: Option<SessionEntry>,
}

/// Options for [`crate::harness::agent_harness::AgentHarness::navigate_tree`].
/// Ports the `navigateTree` options object.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct NavigateTreeOptions {
    pub summarize: bool,
    pub custom_instructions: Option<String>,
    pub replace_instructions: Option<bool>,
    pub label: Option<String>,
}

/// The dynamic result a typed hook (`on`) returns. The harness reads only the
/// variant matching the event type; a hook for a non-result event returns `Unit`.
///
/// Ports `AgentHarnessEventResultMap` as a single enum (Rust lacks TS's mapped types).
#[derive(Debug, Clone, PartialEq)]
pub enum HarnessEventResult {
    BeforeAgentStart(BeforeAgentStartResult),
    Context(ContextResult),
    BeforeProviderRequest(BeforeProviderRequestResult),
    BeforeProviderPayload(BeforeProviderPayloadResult),
    ToolCall(ToolCallResult),
    ToolResult(ToolResultPatch),
    SessionBeforeCompact(SessionBeforeCompactResult),
    SessionBeforeTree(SessionBeforeTreeResult),
    /// Hookable event with no meaningful return (e.g. `after_provider_response`).
    Unit,
}

// The harness loop config now uses the rich `crate::harness::messages::convert_to_llm`
// (Task 8a.2), which renders the custom message variants. There is no longer a
// harness-local LLM-only converter here.

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phase_default_is_idle() {
        assert_eq!(AgentHarnessPhase::default(), AgentHarnessPhase::Idle);
    }

    #[test]
    fn normalize_keeps_harness_error_code() {
        let err = AgentHarnessError::new(AgentHarnessErrorCode::Busy, "busy");
        let out = normalize_harness_error(err, AgentHarnessErrorCode::Unknown);
        assert_eq!(out.code, AgentHarnessErrorCode::Busy);
    }

    #[test]
    fn session_error_maps_to_session_code() {
        let err = session_error(SessionError::NotFound("x".into()));
        assert_eq!(err.code, AgentHarnessErrorCode::Session);
    }

    #[test]
    fn apply_patch_sets_and_clears_scalars() {
        let base = AgentHarnessStreamOptions {
            timeout_ms: Some(1000),
            max_retries: Some(3),
            ..Default::default()
        };
        let patch = AgentHarnessStreamOptionsPatch {
            timeout_ms: PatchField::Set(2000),
            max_retries: PatchField::Clear,
            ..Default::default()
        };
        let out = base.apply_patch(&patch);
        assert_eq!(out.timeout_ms, Some(2000));
        assert_eq!(out.max_retries, None);
    }

    #[test]
    fn apply_patch_adds_and_deletes_headers() {
        let mut headers = BTreeMap::new();
        headers.insert("keep".to_string(), "1".to_string());
        headers.insert("drop".to_string(), "2".to_string());
        let base = AgentHarnessStreamOptions {
            headers: Some(headers),
            ..Default::default()
        };

        let mut ops = BTreeMap::new();
        ops.insert("add".to_string(), MapPatchOp::Set("3".to_string()));
        ops.insert("drop".to_string(), MapPatchOp::Delete);
        let patch = AgentHarnessStreamOptionsPatch {
            headers: PatchField::Set(Some(ops)),
            ..Default::default()
        };

        let out = base.apply_patch(&patch);
        let h = out.headers.expect("headers present");
        assert_eq!(h.get("keep"), Some(&"1".to_string()));
        assert_eq!(h.get("add"), Some(&"3".to_string()));
        assert!(!h.contains_key("drop"), "drop should be deleted");
    }

    #[test]
    fn apply_patch_clears_all_headers_with_set_none() {
        let mut headers = BTreeMap::new();
        headers.insert("a".to_string(), "1".to_string());
        let base = AgentHarnessStreamOptions {
            headers: Some(headers),
            ..Default::default()
        };
        let patch = AgentHarnessStreamOptionsPatch {
            headers: PatchField::Set(None),
            ..Default::default()
        };
        let out = base.apply_patch(&patch);
        assert!(out.headers.is_none());
    }

    #[test]
    fn apply_patch_keep_leaves_headers_untouched() {
        let mut headers = BTreeMap::new();
        headers.insert("a".to_string(), "1".to_string());
        let base = AgentHarnessStreamOptions {
            headers: Some(headers),
            ..Default::default()
        };
        let out = base.apply_patch(&AgentHarnessStreamOptionsPatch::default());
        assert_eq!(out.headers.unwrap().get("a"), Some(&"1".to_string()));
    }

    #[test]
    fn emptying_a_header_map_collapses_to_none() {
        let mut headers = BTreeMap::new();
        headers.insert("only".to_string(), "1".to_string());
        let base = AgentHarnessStreamOptions {
            headers: Some(headers),
            ..Default::default()
        };
        let mut ops = BTreeMap::new();
        ops.insert("only".to_string(), MapPatchOp::Delete);
        let patch = AgentHarnessStreamOptionsPatch {
            headers: PatchField::Set(Some(ops)),
            ..Default::default()
        };
        let out = base.apply_patch(&patch);
        assert!(out.headers.is_none(), "emptied map collapses to None");
    }

    #[test]
    fn merge_headers_later_wins() {
        let mut a = BTreeMap::new();
        a.insert("x".to_string(), "1".to_string());
        a.insert("y".to_string(), "1".to_string());
        let mut b = BTreeMap::new();
        b.insert("y".to_string(), "2".to_string());
        let merged = merge_headers(&[Some(a), Some(b)]).unwrap();
        assert_eq!(merged.get("x"), Some(&"1".to_string()));
        assert_eq!(merged.get("y"), Some(&"2".to_string()));
    }

    #[test]
    fn merge_headers_all_none_returns_none() {
        assert!(merge_headers(&[None, None]).is_none());
    }
}
