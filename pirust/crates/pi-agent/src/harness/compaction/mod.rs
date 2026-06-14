//! Context-management modules ported from `harness/compaction/`:
//!   - [`utils`]: file-operation extraction + conversation serialization
//!   - [`compaction`]: token-aware compaction (settings, estimation, cut point,
//!     `prepare_compaction`, `compact`)
//!   - [`branch_summarization`]: diverged-branch collection + summary generation

pub mod branch_summarization;
#[allow(clippy::module_inception)]
pub mod compaction;
pub mod utils;

pub use compaction::{
    calculate_context_tokens, compact, estimate_context_tokens, estimate_tokens, find_cut_point,
    generate_summary, prepare_compaction, should_compact, CompactionDetails, CompactionError,
    CompactionPreparation, CompactionResult, CompactionSettings, ContextUsageEstimate,
    CutPointResult, DEFAULT_COMPACTION_SETTINGS, SUMMARIZATION_SYSTEM_PROMPT,
};

pub use branch_summarization::{
    collect_entries_for_branch_summary, generate_branch_summary, BranchPreparation,
    BranchSummaryDetails, BranchSummaryError, BranchSummaryResult, CollectEntriesResult,
    GenerateBranchSummaryOptions,
};

pub use utils::{
    compute_file_lists, create_file_ops, extract_file_ops_from_message, format_file_operations,
    serialize_conversation, FileOperations,
};
