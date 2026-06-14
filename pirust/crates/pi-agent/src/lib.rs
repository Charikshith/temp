//! pi-agent: faithful Rust port of pi-agent-core (loop + durable harness).
//! Phase 9: skill loading, prompt templates, and system-prompt helpers.

pub mod accumulator;
pub mod agent;
pub mod agent_loop;
pub mod harness;
pub mod messages;
pub mod proxy;
pub mod tool;
pub mod types;

pub use messages::{
    bash_execution_to_text, create_branch_summary_message, create_compaction_summary_message,
    create_custom_message, AgentMessage, BashExecutionMessage, BranchSummaryMessage,
    CompactionSummaryMessage, CustomMessage, MessageContent, BRANCH_SUMMARY_PREFIX,
    BRANCH_SUMMARY_SUFFIX, COMPACTION_SUMMARY_PREFIX, COMPACTION_SUMMARY_SUFFIX,
};

pub use harness::{
    convert_to_llm, ExecOptions, ExecOutput, ExecutionEnv, ExecutionError, ExecutionErrorCode,
    FileError, FileErrorCode, FileInfo, FileKind, FileSystem, LocalExecutionEnv, Shell,
};

pub use harness::compaction::{
    collect_entries_for_branch_summary, compact, compute_file_lists, estimate_context_tokens,
    estimate_tokens, find_cut_point, generate_branch_summary, generate_summary, prepare_compaction,
    should_compact, BranchPreparation, BranchSummaryDetails, BranchSummaryError,
    BranchSummaryResult, CollectEntriesResult, CompactionDetails, CompactionError,
    CompactionPreparation, CompactionResult, CompactionSettings, ContextUsageEstimate,
    CutPointResult, FileOperations, GenerateBranchSummaryOptions, DEFAULT_COMPACTION_SETTINGS,
};

pub use harness::session::{
    build_session_context, BranchSummary, EntryBase, EntryKind, ForkPosition,
    JsonlSessionCreateOptions, JsonlSessionListOptions, JsonlSessionMetadata, JsonlSessionRepo,
    JsonlSessionStorage, MemorySessionCreateOptions, MemorySessionRepo, MemorySessionStorage,
    ModelRef, Session, SessionContext, SessionEntry, SessionError, SessionForkOptions,
    SessionMetadata, SessionRepo, SessionStorage,
};

pub use agent::{Agent, AgentOptions, AgentState, Command, PendingMessageQueue};
pub use agent_loop::{agent_loop, run_agent_loop, AgentRun};
pub use tool::AgentTool;
pub use types::{
    AfterToolCall, AfterToolCallContext, AfterToolCallResult, AgentContext, AgentEvent,
    AgentLoopConfig, AgentLoopTurnUpdate, AgentToolCall, AgentToolResult, AgentToolUpdateCallback,
    BeforeToolCall, BeforeToolCallContext, BeforeToolCallResult, ConvertToLlm, MessageQueueFn,
    PrepareNextTurnFn, QueueMode, ToolError, ToolExecutionMode, TransformContext,
};

pub use harness::agent_harness::{
    compaction_error, AbortResult, AgentHarness, AgentHarnessError, AgentHarnessErrorCode,
    AgentHarnessEvent, AgentHarnessOptions, AgentHarnessOwnEvent, AgentHarnessPhase,
    AgentHarnessResources, AgentHarnessStreamOptions, AgentHarnessStreamOptionsPatch,
    BeforeAgentStartResult, BeforeProviderPayloadResult, BeforeProviderRequestResult,
    BranchSummaryProvided, ContextResult, HarnessEventResult, HookFn, HookType, MapPatchOp,
    NavigateTreeOptions, NavigateTreeResult, PatchField, PendingSessionWrite, PromptTemplate,
    SessionBeforeCompactResult, SessionBeforeTreeResult, Skill, SubscriberFn, SystemPrompt,
    ToolCallResult, ToolResultPatch, TreePreparation, UpdateSource,
};

pub use harness::skills::{
    format_skill_invocation, load_skills, SkillDiagnostic, SkillDiagnosticCode,
};

pub use harness::prompt_templates::{
    format_prompt_template_invocation, load_prompt_templates, parse_command_args, substitute_args,
    PromptTemplateDiagnostic, PromptTemplateDiagnosticCode,
};

pub use harness::system_prompt::format_skills_for_system_prompt;

pub use proxy::{
    process_proxy_event, ProxyErrorReason, ProxyEvent, ProxyProvider, ProxyReconstructor,
    ProxyStopReason,
};
