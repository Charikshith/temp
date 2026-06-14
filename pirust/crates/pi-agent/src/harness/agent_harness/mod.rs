//! The durable AgentHarness: wires the loop + session + execution env + hooks.
//!
//! Faithfully ports `harness/agent-harness.ts` and the AgentHarness surface of
//! `harness/types.ts`. Phase 7 implements the core (types, state, durable
//! setters, turn execution, event→session persistence, queues, abort, hooks,
//! provider request-hook wrapper). `compact()`/`navigate_tree()` are deferred to
//! Phase 8; `skill()`/`prompt_from_template()` to Phase 9.

mod types;

pub use types::{
    compaction_error, merge_headers, normalize_harness_error, session_error, AgentHarnessError,
    AgentHarnessErrorCode, AgentHarnessEvent, AgentHarnessOwnEvent, AgentHarnessPhase,
    AgentHarnessResources, AgentHarnessStreamOptions, AgentHarnessStreamOptionsPatch,
    BeforeAgentStartResult, BeforeProviderPayloadResult, BeforeProviderRequestResult,
    BranchSummaryProvided, ContextResult, HarnessEventResult, MapPatchOp, NavigateTreeOptions,
    NavigateTreeResult, PatchField, PendingSessionWrite, PromptTemplate,
    SessionBeforeCompactResult, SessionBeforeTreeResult, Skill, ToolCallResult, ToolResultPatch,
    TreePreparation, UpdateSource,
};

use std::collections::BTreeMap;
use std::sync::Arc;

use futures::future::BoxFuture;
use pi_ai::{LlmProvider, Model, ThinkingLevel};
use tokio::sync::Mutex;

use crate::harness::session::{Session, SessionStorage};
use crate::tool::AgentTool;
use crate::types::{AgentMessage, QueueMode};

// ---------------------------------------------------------------------------
// Hook / subscriber storage
// ---------------------------------------------------------------------------

/// A subscriber receives every harness event. Ports `subscribe`.
pub type SubscriberFn = Arc<
    dyn Fn(AgentHarnessEvent) -> BoxFuture<'static, Result<(), AgentHarnessError>> + Send + Sync,
>;

/// A typed hook receives one "own" event and may return a typed result. Ports `on`.
pub type HookFn = Arc<
    dyn Fn(
            AgentHarnessOwnEvent,
        ) -> BoxFuture<'static, Result<Option<HarnessEventResult>, AgentHarnessError>>
        + Send
        + Sync,
>;

/// The event-type discriminator used to key typed hooks (`on(type, ...)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HookType {
    BeforeAgentStart,
    Context,
    BeforeProviderRequest,
    BeforeProviderPayload,
    AfterProviderResponse,
    ToolCall,
    ToolResult,
    SessionBeforeCompact,
    SessionCompact,
    SessionBeforeTree,
    SessionTree,
    ModelUpdate,
    ThinkingLevelUpdate,
    ResourcesUpdate,
    ToolsUpdate,
    QueueUpdate,
    SavePoint,
    Abort,
    Settled,
}

impl HookType {
    /// The `HookType` an own-event corresponds to (for hook dispatch).
    fn of(event: &AgentHarnessOwnEvent) -> HookType {
        match event {
            AgentHarnessOwnEvent::QueueUpdate { .. } => HookType::QueueUpdate,
            AgentHarnessOwnEvent::SavePoint { .. } => HookType::SavePoint,
            AgentHarnessOwnEvent::Abort { .. } => HookType::Abort,
            AgentHarnessOwnEvent::Settled { .. } => HookType::Settled,
            AgentHarnessOwnEvent::BeforeAgentStart { .. } => HookType::BeforeAgentStart,
            AgentHarnessOwnEvent::Context { .. } => HookType::Context,
            AgentHarnessOwnEvent::BeforeProviderRequest { .. } => HookType::BeforeProviderRequest,
            AgentHarnessOwnEvent::BeforeProviderPayload { .. } => HookType::BeforeProviderPayload,
            AgentHarnessOwnEvent::AfterProviderResponse { .. } => HookType::AfterProviderResponse,
            AgentHarnessOwnEvent::ToolCall { .. } => HookType::ToolCall,
            AgentHarnessOwnEvent::ToolResult { .. } => HookType::ToolResult,
            AgentHarnessOwnEvent::SessionBeforeCompact { .. } => HookType::SessionBeforeCompact,
            AgentHarnessOwnEvent::SessionCompact { .. } => HookType::SessionCompact,
            AgentHarnessOwnEvent::SessionBeforeTree { .. } => HookType::SessionBeforeTree,
            AgentHarnessOwnEvent::SessionTree { .. } => HookType::SessionTree,
            AgentHarnessOwnEvent::ModelUpdate { .. } => HookType::ModelUpdate,
            AgentHarnessOwnEvent::ThinkingLevelUpdate { .. } => HookType::ThinkingLevelUpdate,
            AgentHarnessOwnEvent::ToolsUpdate { .. } => HookType::ToolsUpdate,
            AgentHarnessOwnEvent::ResourcesUpdate { .. } => HookType::ResourcesUpdate,
        }
    }
}

#[derive(Default)]
struct Handlers {
    subscribers: Vec<(u64, SubscriberFn)>,
    hooks: BTreeMap<u8, Vec<(u64, HookFn)>>,
}

fn hook_key(t: HookType) -> u8 {
    t as u8
}

// ---------------------------------------------------------------------------
// System prompt
// ---------------------------------------------------------------------------

/// The harness system prompt: a fixed string. (Async/callback prompts arrive with
/// the Phase 9 system-prompt builder; a fixed string covers Phase 7.)
#[derive(Debug, Clone)]
pub enum SystemPrompt {
    Text(String),
}

// ---------------------------------------------------------------------------
// Mutable harness state
// ---------------------------------------------------------------------------

pub(crate) struct HarnessState {
    phase: AgentHarnessPhase,
    model: Model,
    thinking_level: ThinkingLevel,
    system_prompt: SystemPrompt,
    stream_options: AgentHarnessStreamOptions,
    resources: AgentHarnessResources,
    tools: BTreeMap<String, Arc<dyn AgentTool>>,
    /// Insertion order of tool names (a Map in TS preserves insertion order).
    tool_order: Vec<String>,
    active_tool_names: Vec<String>,
    steer_queue: Vec<AgentMessage>,
    steering_mode: QueueMode,
    follow_up_queue: Vec<AgentMessage>,
    follow_up_mode: QueueMode,
    next_turn_queue: Vec<AgentMessage>,
    pending_session_writes: Vec<PendingSessionWrite>,
    /// Cancellation token for the active run (Some while a run is in flight).
    run_cancel: Option<tokio_util::sync::CancellationToken>,
    /// Flips to `true` when the active run settles (for `abort`/`wait_for_idle`).
    /// A `watch` retains its latest value, so a waiter that subscribes after the
    /// run completes still observes completion (no missed-notification race).
    run_done: Option<tokio::sync::watch::Receiver<bool>>,
    /// Session id snapshot for the active run (read by the provider wrapper for
    /// the `before_provider_request` event).
    run_session_id: String,
    /// Stream-option snapshot for the active run (read by the provider wrapper).
    /// Mirrors pi's per-turn `turnState.streamOptions` snapshot.
    run_stream_options: AgentHarnessStreamOptions,
}

impl HarnessState {
    fn tools_in_order(&self) -> Vec<Arc<dyn AgentTool>> {
        self.tool_order
            .iter()
            .filter_map(|n| self.tools.get(n).cloned())
            .collect()
    }

    fn active_tools(&self) -> Vec<Arc<dyn AgentTool>> {
        self.active_tool_names
            .iter()
            .filter_map(|n| self.tools.get(n).cloned())
            .collect()
    }
}

// ---------------------------------------------------------------------------
// Shared inner (cloned into loop-config closures + provider wrapper)
// ---------------------------------------------------------------------------

pub(crate) struct HarnessShared<S: SessionStorage> {
    pub(crate) session: Arc<Session<S>>,
    state: Mutex<HarnessState>,
    handlers: Mutex<Handlers>,
    next_handler_id: std::sync::atomic::AtomicU64,
}

// ---------------------------------------------------------------------------
// Options + constructor
// ---------------------------------------------------------------------------

/// Construction options for [`AgentHarness`]. Ports `AgentHarnessOptions`.
pub struct AgentHarnessOptions<S: SessionStorage> {
    pub env: Arc<dyn crate::harness::env::ExecutionEnv>,
    pub session: Session<S>,
    pub provider: Arc<dyn LlmProvider>,
    pub model: Model,
    pub tools: Vec<Arc<dyn AgentTool>>,
    pub resources: AgentHarnessResources,
    pub system_prompt: Option<String>,
    pub stream_options: AgentHarnessStreamOptions,
    pub thinking_level: ThinkingLevel,
    pub active_tool_names: Option<Vec<String>>,
    pub steering_mode: QueueMode,
    pub follow_up_mode: QueueMode,
}

impl<S: SessionStorage> AgentHarnessOptions<S> {
    /// Minimal constructor: env + session + provider + model. Other fields default.
    pub fn new(
        env: Arc<dyn crate::harness::env::ExecutionEnv>,
        session: Session<S>,
        provider: Arc<dyn LlmProvider>,
        model: Model,
    ) -> Self {
        AgentHarnessOptions {
            env,
            session,
            provider,
            model,
            tools: Vec::new(),
            resources: AgentHarnessResources::default(),
            system_prompt: None,
            stream_options: AgentHarnessStreamOptions::default(),
            thinking_level: ThinkingLevel::Off,
            active_tool_names: None,
            steering_mode: QueueMode::OneAtATime,
            follow_up_mode: QueueMode::OneAtATime,
        }
    }
}

/// Snapshot of state used to build one turn. Ports `AgentHarnessTurnState`.
pub(crate) struct TurnState {
    pub(crate) messages: Vec<AgentMessage>,
    pub(crate) resources: AgentHarnessResources,
    pub(crate) stream_options: AgentHarnessStreamOptions,
    pub(crate) session_id: String,
    pub(crate) system_prompt: String,
    pub(crate) model: Model,
    pub(crate) thinking_level: ThinkingLevel,
    #[allow(dead_code)]
    pub(crate) tools: Vec<Arc<dyn AgentTool>>,
    pub(crate) active_tools: Vec<Arc<dyn AgentTool>>,
}

/// The durable orchestrator. Ports the `AgentHarness` class.
pub struct AgentHarness<S: SessionStorage> {
    pub env: Arc<dyn crate::harness::env::ExecutionEnv>,
    pub(crate) shared: Arc<HarnessShared<S>>,
    pub(crate) provider: Arc<dyn LlmProvider>,
}

/// Convert a [`ThinkingLevel`] to its session-entry string (camelCase, matching pi).
pub(crate) fn thinking_level_str(level: ThinkingLevel) -> String {
    serde_json::to_value(level)
        .ok()
        .and_then(|v| v.as_str().map(str::to_string))
        .unwrap_or_else(|| "off".to_string())
}

fn find_duplicates(names: &[String]) -> Vec<String> {
    let mut seen = std::collections::HashSet::new();
    let mut dups = Vec::new();
    for n in names {
        if !seen.insert(n.clone()) && !dups.contains(n) {
            dups.push(n.clone());
        }
    }
    dups
}

fn validate_unique(names: &[String], message: &str) -> Result<(), AgentHarnessError> {
    let dups = find_duplicates(names);
    if !dups.is_empty() {
        return Err(AgentHarnessError::new(
            AgentHarnessErrorCode::InvalidArgument,
            format!("{message}: {}", dups.join(", ")),
        ));
    }
    Ok(())
}

fn validate_tool_names(
    tool_names: &[String],
    tools: &BTreeMap<String, Arc<dyn AgentTool>>,
) -> Result<(), AgentHarnessError> {
    validate_unique(tool_names, "Duplicate active tool name(s)")?;
    let missing: Vec<String> = tool_names
        .iter()
        .filter(|n| !tools.contains_key(*n))
        .cloned()
        .collect();
    if !missing.is_empty() {
        return Err(AgentHarnessError::new(
            AgentHarnessErrorCode::InvalidArgument,
            format!("Unknown tool(s): {}", missing.join(", ")),
        ));
    }
    Ok(())
}

impl<S: SessionStorage + 'static> AgentHarness<S> {
    /// Construct a harness. Validates unique tool names and that the active tool
    /// names are a subset of the registered tools. Ports the TS constructor.
    pub fn new(options: AgentHarnessOptions<S>) -> Result<Self, AgentHarnessError> {
        let tool_names: Vec<String> = options.tools.iter().map(|t| t.name().to_string()).collect();
        validate_unique(&tool_names, "Duplicate tool name(s)")?;

        let mut tools = BTreeMap::new();
        let mut tool_order = Vec::new();
        for tool in &options.tools {
            let name = tool.name().to_string();
            tools.insert(name.clone(), Arc::clone(tool));
            tool_order.push(name);
        }

        let active_tool_names = match options.active_tool_names {
            Some(names) => names,
            None => tool_order.clone(),
        };
        validate_unique(&active_tool_names, "Duplicate active tool name(s)")?;
        validate_tool_names(&active_tool_names, &tools)?;

        let state = HarnessState {
            phase: AgentHarnessPhase::Idle,
            model: options.model,
            thinking_level: options.thinking_level,
            system_prompt: SystemPrompt::Text(
                options
                    .system_prompt
                    .unwrap_or_else(|| "You are a helpful assistant.".to_string()),
            ),
            stream_options: options.stream_options,
            resources: options.resources,
            tools,
            tool_order,
            active_tool_names,
            steer_queue: Vec::new(),
            steering_mode: options.steering_mode,
            follow_up_queue: Vec::new(),
            follow_up_mode: options.follow_up_mode,
            next_turn_queue: Vec::new(),
            pending_session_writes: Vec::new(),
            run_cancel: None,
            run_done: None,
            run_session_id: String::new(),
            run_stream_options: AgentHarnessStreamOptions::default(),
        };

        let shared = Arc::new(HarnessShared {
            session: Arc::new(options.session),
            state: Mutex::new(state),
            handlers: Mutex::new(Handlers::default()),
            next_handler_id: std::sync::atomic::AtomicU64::new(0),
        });

        Ok(AgentHarness {
            env: options.env,
            shared,
            provider: options.provider,
        })
    }

    // ── getters ────────────────────────────────────────────────────────────

    pub async fn phase(&self) -> AgentHarnessPhase {
        self.shared.state.lock().await.phase
    }

    pub async fn get_model(&self) -> Model {
        self.shared.state.lock().await.model.clone()
    }

    pub async fn get_thinking_level(&self) -> ThinkingLevel {
        self.shared.state.lock().await.thinking_level
    }

    pub async fn get_tools(&self) -> Vec<Arc<dyn AgentTool>> {
        self.shared.state.lock().await.tools_in_order()
    }

    pub async fn get_active_tools(&self) -> Vec<Arc<dyn AgentTool>> {
        self.shared.state.lock().await.active_tools()
    }

    pub async fn get_steering_mode(&self) -> QueueMode {
        self.shared.state.lock().await.steering_mode
    }

    pub async fn get_follow_up_mode(&self) -> QueueMode {
        self.shared.state.lock().await.follow_up_mode
    }

    pub async fn get_resources(&self) -> AgentHarnessResources {
        self.shared.state.lock().await.resources.clone()
    }

    pub async fn get_stream_options(&self) -> AgentHarnessStreamOptions {
        self.shared.state.lock().await.stream_options.clone()
    }

    // ── durable setters ──────────────────────────────────────────────────────

    /// Set the model. Idle → append a `model_change` session entry now; busy →
    /// queue a pending write. Emits `model_update`. Ports `setModel`.
    pub async fn set_model(&self, model: Model) -> Result<(), AgentHarnessError> {
        let previous_model;
        {
            let mut state = self.shared.state.lock().await;
            previous_model = state.model.clone();
            if state.phase == AgentHarnessPhase::Idle {
                self.shared
                    .session
                    .append_model_change(model.provider.clone(), model.id.clone())
                    .await
                    .map_err(session_error)?;
            } else {
                state
                    .pending_session_writes
                    .push(PendingSessionWrite::ModelChange {
                        provider: model.provider.clone(),
                        model_id: model.id.clone(),
                    });
            }
            state.model = model.clone();
        }
        self.emit_own(AgentHarnessOwnEvent::ModelUpdate {
            model,
            previous_model: Some(previous_model),
            source: UpdateSource::Set,
        })
        .await
    }

    /// Set the thinking level. Idle → append a `thinking_level_change` entry now;
    /// busy → queue a pending write. Emits `thinking_level_update`.
    pub async fn set_thinking_level(&self, level: ThinkingLevel) -> Result<(), AgentHarnessError> {
        let previous_level;
        {
            let mut state = self.shared.state.lock().await;
            previous_level = state.thinking_level;
            if state.phase == AgentHarnessPhase::Idle {
                self.shared
                    .session
                    .append_thinking_level_change(thinking_level_str(level))
                    .await
                    .map_err(session_error)?;
            } else {
                state
                    .pending_session_writes
                    .push(PendingSessionWrite::ThinkingLevelChange {
                        thinking_level: thinking_level_str(level),
                    });
            }
            state.thinking_level = level;
        }
        self.emit_own(AgentHarnessOwnEvent::ThinkingLevelUpdate {
            level,
            previous_level,
        })
        .await
    }

    /// Replace the tool set (and optionally the active tool names). Idle → append
    /// an `active_tools_change` entry now; busy → queue a pending write. Emits
    /// `tools_update`. Ports `setTools`.
    pub async fn set_tools(
        &self,
        tools: Vec<Arc<dyn AgentTool>>,
        active_tool_names: Option<Vec<String>>,
    ) -> Result<(), AgentHarnessError> {
        let names: Vec<String> = tools.iter().map(|t| t.name().to_string()).collect();
        validate_unique(&names, "Duplicate tool name(s)")?;
        let mut next_tools = BTreeMap::new();
        let mut next_order = Vec::new();
        for tool in &tools {
            let name = tool.name().to_string();
            next_tools.insert(name.clone(), Arc::clone(tool));
            next_order.push(name);
        }

        let (previous_tool_names, previous_active_tool_names, new_active);
        {
            let mut state = self.shared.state.lock().await;
            let next_active = active_tool_names.unwrap_or_else(|| state.active_tool_names.clone());
            validate_tool_names(&next_active, &next_tools)?;
            previous_tool_names = state.tool_order.clone();
            previous_active_tool_names = state.active_tool_names.clone();
            if state.phase == AgentHarnessPhase::Idle {
                self.shared
                    .session
                    .append_active_tools_change(next_active.clone())
                    .await
                    .map_err(session_error)?;
            } else {
                state
                    .pending_session_writes
                    .push(PendingSessionWrite::ActiveToolsChange {
                        active_tool_names: next_active.clone(),
                    });
            }
            state.tools = next_tools;
            state.tool_order = next_order;
            state.active_tool_names = next_active.clone();
            new_active = next_active;
        }
        self.emit_own(AgentHarnessOwnEvent::ToolsUpdate {
            tool_names: names,
            previous_tool_names,
            active_tool_names: new_active,
            previous_active_tool_names,
            source: UpdateSource::Set,
        })
        .await
    }

    /// Set the active tool names (a subset of the registered tools). Idle → append
    /// an `active_tools_change` entry now; busy → queue a pending write. Ports
    /// `setActiveTools`.
    pub async fn set_active_tools(&self, tool_names: Vec<String>) -> Result<(), AgentHarnessError> {
        let (all_tool_names, previous_active_tool_names);
        {
            let mut state = self.shared.state.lock().await;
            validate_tool_names(&tool_names, &state.tools)?;
            all_tool_names = state.tool_order.clone();
            previous_active_tool_names = state.active_tool_names.clone();
            if state.phase == AgentHarnessPhase::Idle {
                self.shared
                    .session
                    .append_active_tools_change(tool_names.clone())
                    .await
                    .map_err(session_error)?;
            } else {
                state
                    .pending_session_writes
                    .push(PendingSessionWrite::ActiveToolsChange {
                        active_tool_names: tool_names.clone(),
                    });
            }
            state.active_tool_names = tool_names.clone();
        }
        self.emit_own(AgentHarnessOwnEvent::ToolsUpdate {
            tool_names: all_tool_names.clone(),
            previous_tool_names: all_tool_names,
            active_tool_names: tool_names,
            previous_active_tool_names,
            source: UpdateSource::Set,
        })
        .await
    }

    pub async fn set_steering_mode(&self, mode: QueueMode) {
        self.shared.state.lock().await.steering_mode = mode;
    }

    pub async fn set_follow_up_mode(&self, mode: QueueMode) {
        self.shared.state.lock().await.follow_up_mode = mode;
    }

    pub async fn set_stream_options(&self, options: AgentHarnessStreamOptions) {
        self.shared.state.lock().await.stream_options = options;
    }

    /// Replace the resources. Emits `resources_update`. Ports `setResources`.
    pub async fn set_resources(
        &self,
        resources: AgentHarnessResources,
    ) -> Result<(), AgentHarnessError> {
        let previous_resources;
        {
            let mut state = self.shared.state.lock().await;
            previous_resources = state.resources.clone();
            state.resources = resources.clone();
        }
        self.emit_own(AgentHarnessOwnEvent::ResourcesUpdate {
            resources,
            previous_resources,
        })
        .await
    }

    /// Append a message to the transcript. Idle → append now; busy → queue a
    /// pending write. Ports `appendMessage`.
    pub async fn append_message(&self, message: AgentMessage) -> Result<(), AgentHarnessError> {
        let mut state = self.shared.state.lock().await;
        if state.phase == AgentHarnessPhase::Idle {
            self.shared
                .session
                .append_message(message)
                .await
                .map_err(session_error)?;
        } else {
            state
                .pending_session_writes
                .push(PendingSessionWrite::Message { message });
        }
        Ok(())
    }

    // ── hook / subscriber registration ─────────────────────────────────────────

    /// Register a subscriber that receives every harness event. Returns the
    /// registration id (pass to [`unsubscribe`]). Ports `subscribe`.
    pub async fn subscribe(&self, listener: SubscriberFn) -> u64 {
        let id = self
            .shared
            .next_handler_id
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.shared
            .handlers
            .lock()
            .await
            .subscribers
            .push((id, listener));
        id
    }

    /// Remove a subscriber by id.
    pub async fn unsubscribe(&self, id: u64) {
        self.shared
            .handlers
            .lock()
            .await
            .subscribers
            .retain(|(hid, _)| *hid != id);
    }

    /// Register a typed hook for one event type. Returns the registration id.
    /// Ports `on(type, handler)`.
    pub async fn on(&self, hook_type: HookType, handler: HookFn) -> u64 {
        let id = self
            .shared
            .next_handler_id
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.shared
            .handlers
            .lock()
            .await
            .hooks
            .entry(hook_key(hook_type))
            .or_default()
            .push((id, handler));
        id
    }

    /// Remove a typed hook by id.
    pub async fn off(&self, hook_type: HookType, id: u64) {
        if let Some(v) = self
            .shared
            .handlers
            .lock()
            .await
            .hooks
            .get_mut(&hook_key(hook_type))
        {
            v.retain(|(hid, _)| *hid != id);
        }
    }

    // ── emit helpers ────────────────────────────────────────────────────────

    /// Emit an "own" event to all subscribers, in registration order. Ports
    /// `emitOwn`/`emitAny` (both fan out to subscribers).
    pub(crate) async fn emit_own(
        &self,
        event: AgentHarnessOwnEvent,
    ) -> Result<(), AgentHarnessError> {
        self.shared
            .emit_to_subscribers(AgentHarnessEvent::Own(event))
            .await
    }

    /// Emit a forwarded loop event to all subscribers. Ports `emitAny` for `AgentEvent`.
    pub(crate) async fn emit_agent(
        &self,
        event: crate::types::AgentEvent,
    ) -> Result<(), AgentHarnessError> {
        self.shared
            .emit_to_subscribers(AgentHarnessEvent::Agent(event))
            .await
    }

    // ── pending-write flush ────────────────────────────────────────────────────

    /// Drain queued durable writes into the session in order. Ports
    /// `flushPendingSessionWrites`. Delegates to [`HarnessShared`] so the
    /// `prepare_next_turn` closure (which holds only the shared inner) can flush too.
    pub(crate) async fn flush_pending_session_writes(&self) -> Result<(), AgentHarnessError> {
        self.shared.flush_pending_session_writes().await
    }
}

impl<S: SessionStorage> HarnessShared<S> {
    /// Drain queued durable writes into the session in order. Ports
    /// `flushPendingSessionWrites`.
    pub(crate) async fn flush_pending_session_writes(&self) -> Result<(), AgentHarnessError> {
        loop {
            let write = {
                let mut state = self.state.lock().await;
                if state.pending_session_writes.is_empty() {
                    break;
                }
                state.pending_session_writes.remove(0)
            };
            self.apply_pending_write(write).await?;
        }
        Ok(())
    }

    async fn apply_pending_write(
        &self,
        write: PendingSessionWrite,
    ) -> Result<(), AgentHarnessError> {
        let session = &self.session;
        match write {
            PendingSessionWrite::Message { message } => {
                session
                    .append_message(message)
                    .await
                    .map_err(session_error)?;
            }
            PendingSessionWrite::ModelChange { provider, model_id } => {
                session
                    .append_model_change(provider, model_id)
                    .await
                    .map_err(session_error)?;
            }
            PendingSessionWrite::ThinkingLevelChange { thinking_level } => {
                session
                    .append_thinking_level_change(thinking_level)
                    .await
                    .map_err(session_error)?;
            }
            PendingSessionWrite::ActiveToolsChange { active_tool_names } => {
                session
                    .append_active_tools_change(active_tool_names)
                    .await
                    .map_err(session_error)?;
            }
            PendingSessionWrite::Custom { custom_type, data } => {
                session
                    .append_custom_entry(custom_type, data)
                    .await
                    .map_err(session_error)?;
            }
            PendingSessionWrite::CustomMessage {
                custom_type,
                content,
                display,
                details,
            } => {
                session
                    .append_custom_message_entry(custom_type, content, display, details)
                    .await
                    .map_err(session_error)?;
            }
            PendingSessionWrite::Label { target_id, label } => {
                session
                    .append_label(target_id, label)
                    .await
                    .map_err(session_error)?;
            }
            PendingSessionWrite::SessionInfo { name } => {
                session
                    .append_session_name(name.unwrap_or_default())
                    .await
                    .map_err(session_error)?;
            }
            PendingSessionWrite::Leaf { target_id } => {
                session
                    .storage()
                    .set_leaf_id(target_id)
                    .await
                    .map_err(session_error)?;
            }
        }
        Ok(())
    }
}

impl<S: SessionStorage> HarnessShared<S> {
    /// Lock the mutable harness state (used by loop-config closures).
    pub(crate) async fn state_lock(&self) -> tokio::sync::MutexGuard<'_, HarnessState> {
        self.state.lock().await
    }

    /// Emit a `queue_update` snapshot to subscribers (used by queue-drain closures).
    pub(crate) async fn emit_queue_update_for_drain(&self) -> Result<(), AgentHarnessError> {
        let (steer, follow_up, next_turn) = {
            let state = self.state.lock().await;
            (
                state.steer_queue.clone(),
                state.follow_up_queue.clone(),
                state.next_turn_queue.clone(),
            )
        };
        self.emit_to_subscribers(AgentHarnessEvent::Own(AgentHarnessOwnEvent::QueueUpdate {
            steer,
            follow_up,
            next_turn,
        }))
        .await
    }

    async fn emit_to_subscribers(&self, event: AgentHarnessEvent) -> Result<(), AgentHarnessError> {
        let subscribers: Vec<SubscriberFn> = self
            .handlers
            .lock()
            .await
            .subscribers
            .iter()
            .map(|(_, f)| Arc::clone(f))
            .collect();
        for listener in subscribers {
            listener(event.clone())
                .await
                .map_err(|e| normalize_harness_error(e, AgentHarnessErrorCode::Hook))?;
        }
        Ok(())
    }

    /// Run all hooks registered for an event's type, returning the last non-`None`
    /// result. Ports `emitHook`.
    pub(crate) async fn emit_hook(
        &self,
        event: AgentHarnessOwnEvent,
    ) -> Result<Option<HarnessEventResult>, AgentHarnessError> {
        let hooks: Vec<HookFn> = {
            let handlers = self.handlers.lock().await;
            match handlers.hooks.get(&hook_key(HookType::of(&event))) {
                Some(v) => v.iter().map(|(_, f)| Arc::clone(f)).collect(),
                None => Vec::new(),
            }
        };
        let mut last = None;
        for hook in hooks {
            let result = hook(event.clone())
                .await
                .map_err(|e| normalize_harness_error(e, AgentHarnessErrorCode::Hook))?;
            if let Some(r) = result {
                last = Some(r);
            }
        }
        Ok(last)
    }
}

mod compaction;
mod navigate;
mod provider_wrapper;
mod run;

pub use run::AbortResult;

#[cfg(test)]
mod tests;
