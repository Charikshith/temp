//! Turn execution, event handling, session persistence, abort, and the
//! steering/follow-up/next-turn queue surface.
//!
//! Ports the run-facing half of `agent-harness.ts`: `createTurnState`,
//! `createContext`, `createLoopConfig`, `handleAgentEvent`, `executeTurn`,
//! `prompt`, `abort`, `waitForIdle`, and the queue methods.

use std::sync::Arc;

use pi_ai::{AssistantMessage, Content, StopReason, StreamOptions, Usage};
use tokio::sync::watch;
use tokio_util::sync::CancellationToken;

use crate::agent_loop::run_agent_loop;
use crate::harness::prompt_templates::format_prompt_template_invocation;
use crate::harness::skills::format_skill_invocation;
use crate::types::{
    AfterToolCallResult, AgentContext, AgentEvent, AgentLoopConfig, AgentMessage,
    BeforeToolCallResult, QueueMode,
};

use super::types::{AgentHarnessOwnEvent, HarnessEventResult};
use super::{
    session_error, AgentHarness, AgentHarnessError, AgentHarnessErrorCode, AgentHarnessPhase,
    HarnessShared, SystemPrompt, TurnState,
};
use crate::harness::messages::convert_to_llm;
use crate::harness::system_prompt::format_skills_for_system_prompt;

/// Build a user message from text + optional image content blocks. Ports `createUserMessage`.
fn create_user_message(text: &str, images: &[Content]) -> AgentMessage {
    let mut content = vec![Content::text(text)];
    content.extend(images.iter().cloned());
    AgentMessage::User(pi_ai::UserMessage {
        content,
        timestamp: None,
    })
}

/// Synthesize a failure assistant message. Ports `createFailureMessage`.
///
/// NOTE: the Rust `AssistantMessage` has no `errorMessage` field (pi carries the
/// error text for UI), so `_error` is dropped here. Recorded as a deviation.
fn create_failure_message(model: &pi_ai::Model, _error: &str, aborted: bool) -> AssistantMessage {
    AssistantMessage {
        content: vec![Content::text("")],
        model: Some(model.id.clone()),
        provider: Some(model.provider.clone()),
        usage: Usage::default(),
        stop_reason: Some(if aborted {
            StopReason::Aborted
        } else {
            StopReason::Error
        }),
        timestamp: None,
    }
}

impl<S: crate::harness::session::SessionStorage + 'static> AgentHarness<S> {
    // ── turn state ───────────────────────────────────────────────────────────

    /// Build the per-turn snapshot from current state + session context. Ports
    /// `createTurnState`.
    pub(crate) async fn create_turn_state(&self) -> Result<TurnState, AgentHarnessError> {
        let context = self
            .shared
            .session
            .build_context()
            .await
            .map_err(session_error)?;
        // Read the stable session id directly via the storage accessor.
        let session_id = self.shared.session.storage().id().to_string();

        let state = self.shared.state.lock().await;
        let tools = state.tools_in_order();
        let active_tools = state.active_tools();
        let mut system_prompt = match &state.system_prompt {
            SystemPrompt::Text(s) => s.clone(),
        };
        // Append the available-skills block when there are visible skills.
        // Ports agent-harness.ts createTurnState systemPrompt resolution.
        let skills_block = format_skills_for_system_prompt(&state.resources.skills);
        if !skills_block.is_empty() {
            system_prompt = format!("{}\n\n{}", system_prompt, skills_block);
        }
        Ok(TurnState {
            messages: context.messages,
            resources: state.resources.clone(),
            stream_options: state.stream_options.clone(),
            session_id,
            system_prompt,
            model: state.model.clone(),
            thinking_level: state.thinking_level,
            tools,
            active_tools,
        })
    }

    /// Build an [`AgentContext`] from a turn state. Ports `createContext`.
    fn create_context(turn_state: &TurnState, system_prompt: Option<&str>) -> AgentContext {
        AgentContext {
            system_prompt: system_prompt
                .map(str::to_string)
                .unwrap_or_else(|| turn_state.system_prompt.clone()),
            messages: turn_state.messages.clone(),
            tools: turn_state.active_tools.clone(),
        }
    }

    // ── queue surface ─────────────────────────────────────────────────────────

    pub(crate) async fn emit_queue_update(&self) -> Result<(), AgentHarnessError> {
        let (steer, follow_up, next_turn) = {
            let state = self.shared.state.lock().await;
            (
                state.steer_queue.clone(),
                state.follow_up_queue.clone(),
                state.next_turn_queue.clone(),
            )
        };
        self.emit_own(AgentHarnessOwnEvent::QueueUpdate {
            steer,
            follow_up,
            next_turn,
        })
        .await
    }

    /// Queue a steering message (delivered before the next assistant response).
    /// Errors `invalid_state` when idle. Ports `steer`.
    pub async fn steer(&self, text: &str, images: &[Content]) -> Result<(), AgentHarnessError> {
        {
            let mut state = self.shared.state.lock().await;
            if state.phase == AgentHarnessPhase::Idle {
                return Err(AgentHarnessError::new(
                    AgentHarnessErrorCode::InvalidState,
                    "Cannot steer while idle",
                ));
            }
            state.steer_queue.push(create_user_message(text, images));
        }
        self.emit_queue_update().await
    }

    /// Queue a follow-up message (drives another turn after the agent would stop).
    /// Errors `invalid_state` when idle. Ports `followUp`.
    pub async fn follow_up(&self, text: &str, images: &[Content]) -> Result<(), AgentHarnessError> {
        {
            let mut state = self.shared.state.lock().await;
            if state.phase == AgentHarnessPhase::Idle {
                return Err(AgentHarnessError::new(
                    AgentHarnessErrorCode::InvalidState,
                    "Cannot follow up while idle",
                ));
            }
            state
                .follow_up_queue
                .push(create_user_message(text, images));
        }
        self.emit_queue_update().await
    }

    /// Queue a message to prepend to the next `prompt`. Allowed at any time. Ports `nextTurn`.
    pub async fn next_turn(&self, text: &str, images: &[Content]) -> Result<(), AgentHarnessError> {
        {
            let mut state = self.shared.state.lock().await;
            state
                .next_turn_queue
                .push(create_user_message(text, images));
        }
        self.emit_queue_update().await
    }

    // ── event handling ─────────────────────────────────────────────────────────

    /// Handle one loop [`AgentEvent`]: persist messages, flush pending writes at
    /// turn/agent boundaries, and emit save_point/settled. Ports `handleAgentEvent`.
    pub(crate) async fn handle_agent_event(
        &self,
        event: AgentEvent,
    ) -> Result<(), AgentHarnessError> {
        match &event {
            AgentEvent::MessageEnd { message } => {
                self.shared
                    .session
                    .append_message(message.clone())
                    .await
                    .map_err(session_error)?;
                self.emit_agent(event).await
            }
            AgentEvent::TurnEnd { .. } => {
                let event_result = self.emit_agent(event).await;
                let had_pending = {
                    let state = self.shared.state.lock().await;
                    !state.pending_session_writes.is_empty()
                };
                self.flush_pending_session_writes().await?;
                event_result?;
                self.emit_own(AgentHarnessOwnEvent::SavePoint {
                    had_pending_mutations: had_pending,
                })
                .await
            }
            AgentEvent::AgentEnd { .. } => {
                self.flush_pending_session_writes().await?;
                let next_turn_count = {
                    let mut state = self.shared.state.lock().await;
                    state.phase = AgentHarnessPhase::Idle;
                    state.next_turn_queue.len()
                };
                self.emit_agent(event).await?;
                self.emit_own(AgentHarnessOwnEvent::Settled { next_turn_count })
                    .await
            }
            _ => self.emit_agent(event).await,
        }
    }

    // ── loop config ─────────────────────────────────────────────────────────────

    /// Build the [`AgentLoopConfig`] whose callbacks bridge to harness hooks and
    /// queues. Ports `createLoopConfig`.
    fn create_loop_config(
        shared: Arc<HarnessShared<S>>,
        model: pi_ai::Model,
        thinking_level: pi_ai::ThinkingLevel,
        steering_mode: QueueMode,
        follow_up_mode: QueueMode,
    ) -> AgentLoopConfig {
        let mut config = AgentLoopConfig::new(model);
        config.options = StreamOptions {
            thinking_level,
            ..StreamOptions::default()
        };
        config.convert_to_llm = Box::new(|messages: &[AgentMessage]| convert_to_llm(messages));

        // transform_context → `context` hook (replace the message list per request)
        {
            let shared = Arc::clone(&shared);
            config.transform_context = Some(Box::new(move |messages: Vec<AgentMessage>| {
                let shared = Arc::clone(&shared);
                Box::pin(async move {
                    let result = shared
                        .emit_hook(AgentHarnessOwnEvent::Context {
                            messages: messages.clone(),
                        })
                        .await
                        .ok()
                        .flatten();
                    match result {
                        Some(HarnessEventResult::Context(c)) => c.messages,
                        _ => messages,
                    }
                })
            }));
        }

        // before_tool_call → `tool_call` hook (block / reason)
        {
            let shared = Arc::clone(&shared);
            config.before_tool_call = Some(Box::new(move |ctx| {
                let shared = Arc::clone(&shared);
                Box::pin(async move {
                    let result = shared
                        .emit_hook(AgentHarnessOwnEvent::ToolCall {
                            tool_call_id: ctx.tool_call.id.clone(),
                            tool_name: ctx.tool_call.name.clone(),
                            input: ctx.args.clone(),
                        })
                        .await
                        .ok()
                        .flatten();
                    match result {
                        Some(HarnessEventResult::ToolCall(r)) => Some(BeforeToolCallResult {
                            block: r.block.unwrap_or(false),
                            reason: r.reason,
                        }),
                        _ => None,
                    }
                })
            }));
        }

        // after_tool_call → `tool_result` hook
        {
            let shared = Arc::clone(&shared);
            config.after_tool_call = Some(Box::new(move |ctx| {
                let shared = Arc::clone(&shared);
                Box::pin(async move {
                    let result = shared
                        .emit_hook(AgentHarnessOwnEvent::ToolResult {
                            tool_call_id: ctx.tool_call.id.clone(),
                            tool_name: ctx.tool_call.name.clone(),
                            input: ctx.args.clone(),
                            content: ctx.result.content.clone(),
                            details: ctx.result.details.clone(),
                            is_error: ctx.is_error,
                        })
                        .await
                        .ok()
                        .flatten();
                    match result {
                        Some(HarnessEventResult::ToolResult(p)) => Some(AfterToolCallResult {
                            content: p.content,
                            details: p.details,
                            is_error: p.is_error,
                            terminate: p.terminate,
                        }),
                        _ => None,
                    }
                })
            }));
        }

        // get_steering_messages → drain steer queue
        {
            let shared = Arc::clone(&shared);
            config.get_steering_messages = Some(Box::new(move || {
                let shared = Arc::clone(&shared);
                Box::pin(
                    async move { drain_queue(&shared, QueueTarget::Steer, steering_mode).await },
                )
            }));
        }

        // get_follow_up_messages → drain follow-up queue
        {
            let shared = Arc::clone(&shared);
            config.get_follow_up_messages = Some(Box::new(move || {
                let shared = Arc::clone(&shared);
                Box::pin(async move {
                    drain_queue(&shared, QueueTarget::FollowUp, follow_up_mode).await
                })
            }));
        }

        // prepare_next_turn → flush pending writes, then adopt the live model /
        // thinking level for subsequent turns. Ports createLoopConfig.prepareNextTurn
        // (agent-harness.ts:457-466): a mid-run `set_model`/`set_thinking_level`
        // queued a pending write; this flushes it and swaps the loop's model/thinking
        // so the NEXT provider request uses the new values.
        //
        // NOTE(deviation): pi also returns a freshly-rebuilt `context` from
        // `session.buildContext()`. The Rust harness runs the loop in a separate
        // task with the loop already accumulating the full context, and persistence
        // happens concurrently in the event-drain task — so re-reading the session
        // here would race. We return `context: None` (= "keep current context", pi's
        // own `context ?? currentContext` semantics) and swap only model/thinking,
        // which is the observable behavior this fix targets.
        {
            let shared = Arc::clone(&shared);
            config.prepare_next_turn = Some(Box::new(move || {
                let shared = Arc::clone(&shared);
                Box::pin(async move {
                    // Flush deferred durable writes (idempotent vs the turn_end flush).
                    let _ = shared.flush_pending_session_writes().await;
                    let (model, thinking_level) = {
                        let state = shared.state_lock().await;
                        (state.model.clone(), state.thinking_level)
                    };
                    Some(crate::types::AgentLoopTurnUpdate {
                        context: None,
                        model: Some(model),
                        thinking_level: Some(thinking_level),
                    })
                })
            }));
        }

        config
    }

    // ── turn execution ───────────────────────────────────────────────────────────

    /// Run one prompt turn end-to-end. Ports `executeTurn`.
    async fn execute_turn(
        &self,
        turn_state: TurnState,
        text: &str,
        images: &[Content],
    ) -> Result<AssistantMessage, AgentHarnessError> {
        let model = turn_state.model.clone();
        let mut messages: Vec<AgentMessage> = vec![create_user_message(text, images)];

        // Prepend any next-turn queued messages.
        let queued = {
            let mut state = self.shared.state.lock().await;
            std::mem::take(&mut state.next_turn_queue)
        };
        if !queued.is_empty() {
            self.emit_queue_update().await?;
            let mut prepended = queued;
            prepended.append(&mut messages);
            messages = prepended;
        }

        // before_agent_start hook (may inject messages / override system prompt).
        let before = self
            .shared
            .emit_hook(AgentHarnessOwnEvent::BeforeAgentStart {
                prompt: text.to_string(),
                images: images.to_vec(),
                system_prompt: turn_state.system_prompt.clone(),
                resources: turn_state.resources.clone(),
            })
            .await?;
        let mut system_prompt_override: Option<String> = None;
        if let Some(HarnessEventResult::BeforeAgentStart(r)) = before {
            if let Some(extra) = r.messages {
                messages.extend(extra);
            }
            system_prompt_override = r.system_prompt;
        }

        // Build the initial context. The `context` (transform_context) hook is
        // applied inside the loop per request (see create_loop_config), matching
        // pi where transformContext fires in streamAssistantResponse on the full
        // message list (prompts already merged).
        let context = Self::create_context(&turn_state, system_prompt_override.as_deref());

        // Set up the run: cancellation token + done-notify shared for abort/wait_for_idle.
        // Snapshot per-turn values from the turn state (matching pi's turnState),
        // not live harness state.
        let cancel = CancellationToken::new();
        let (done_tx, done_rx) = watch::channel(false);
        let session_id = turn_state.session_id.clone();
        let thinking_level = turn_state.thinking_level;
        let stream_options = turn_state.stream_options.clone();
        let (steering_mode, follow_up_mode) = {
            let mut state = self.shared.state.lock().await;
            state.run_cancel = Some(cancel.clone());
            state.run_done = Some(done_rx);
            state.run_session_id = session_id;
            state.run_stream_options = stream_options;
            (state.steering_mode, state.follow_up_mode)
        };

        let config = Self::create_loop_config(
            Arc::clone(&self.shared),
            model.clone(),
            thinking_level,
            steering_mode,
            follow_up_mode,
        );

        // Wrap the provider so each request fires `before_provider_request`.
        let provider: Arc<dyn pi_ai::LlmProvider> =
            Arc::new(super::provider_wrapper::ProviderRequestHookWrapper::new(
                Arc::clone(&self.provider),
                Arc::clone(&self.shared),
            ));

        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<AgentEvent>();
        let prompts = messages;
        let cancel_for_loop = cancel.clone();
        let loop_handle = tokio::spawn(async move {
            run_agent_loop(prompts, context, config, provider, cancel_for_loop, tx).await
        });

        // Drain events IN ORDER, handling each (persist/emit) before the next.
        let mut handler_error: Option<AgentHarnessError> = None;
        while let Some(event) = rx.recv().await {
            if handler_error.is_some() {
                continue; // keep draining to let the loop finish, but stop handling
            }
            if let Err(e) = self.handle_agent_event(event).await {
                handler_error = Some(e);
            }
        }

        let run_result = loop_handle.await;

        // Final-flush safety net (port of pi executeTurn:621-626 `finally`): drain
        // any deferred durable writes even when event handling errored mid-drain.
        // Without this, a handler error before the `agent_end` flush would silently
        // drop pending writes (e.g. a queued `set_model`). Best-effort: a flush
        // error does not mask the original handler error.
        let flush_error = self.flush_pending_session_writes().await.err();

        // Clear run state and wake any abort/wait_for_idle waiters. The `watch`
        // send is observed even by waiters that subscribe after this point.
        {
            let mut state = self.shared.state.lock().await;
            state.run_cancel = None;
            state.run_done = None;
        }
        let _ = done_tx.send(true);

        // The original handler error takes precedence over a flush error.
        if let Some(e) = handler_error.or(flush_error) {
            return Err(e);
        }

        let new_messages = match run_result {
            Ok(msgs) => msgs,
            Err(join_err) => {
                // The spawned loop panicked: synthesize a failure message + events.
                return self
                    .emit_run_failure(&model, &join_err.to_string(), cancel.is_cancelled())
                    .await;
            }
        };

        // Return the last assistant message produced.
        for message in new_messages.iter().rev() {
            if let AgentMessage::Assistant(am) = message {
                return Ok(am.clone());
            }
        }
        Err(AgentHarnessError::new(
            AgentHarnessErrorCode::InvalidState,
            "AgentHarness prompt completed without an assistant message",
        ))
    }

    /// Synthesize a failure assistant message and drive the persistence events for
    /// it. Ports `emitRunFailure` + `createFailureMessage`.
    async fn emit_run_failure(
        &self,
        model: &pi_ai::Model,
        error: &str,
        aborted: bool,
    ) -> Result<AssistantMessage, AgentHarnessError> {
        let failure = create_failure_message(model, error, aborted);
        let msg = AgentMessage::Assistant(failure.clone());
        self.handle_agent_event(AgentEvent::MessageStart {
            message: msg.clone(),
        })
        .await?;
        self.handle_agent_event(AgentEvent::MessageEnd {
            message: msg.clone(),
        })
        .await?;
        self.handle_agent_event(AgentEvent::TurnEnd {
            message: msg,
            tool_results: Vec::new(),
        })
        .await?;
        self.handle_agent_event(AgentEvent::AgentEnd {
            messages: vec![AgentMessage::Assistant(failure.clone())],
        })
        .await?;
        Ok(failure)
    }

    /// Run a prompt turn. Busy-guards on a non-idle phase. Ports `prompt`.
    pub async fn prompt(
        &self,
        text: &str,
        images: &[Content],
    ) -> Result<AssistantMessage, AgentHarnessError> {
        {
            let mut state = self.shared.state.lock().await;
            if state.phase != AgentHarnessPhase::Idle {
                return Err(AgentHarnessError::new(
                    AgentHarnessErrorCode::Busy,
                    "AgentHarness is busy",
                ));
            }
            state.phase = AgentHarnessPhase::Turn;
        }

        let turn_state = match self.create_turn_state().await {
            Ok(ts) => ts,
            Err(e) => {
                self.shared.state.lock().await.phase = AgentHarnessPhase::Idle;
                return Err(e);
            }
        };

        match self.execute_turn(turn_state, text, images).await {
            Ok(msg) => Ok(msg),
            Err(e) => {
                self.shared.state.lock().await.phase = AgentHarnessPhase::Idle;
                Err(e)
            }
        }
    }

    /// Run a named skill. Busy-guards, looks the skill up in resources, and runs a
    /// turn whose user message is the formatted skill invocation. Ports `skill()`.
    pub async fn skill(
        &self,
        name: &str,
        additional_instructions: Option<&str>,
    ) -> Result<AssistantMessage, AgentHarnessError> {
        {
            let mut state = self.shared.state.lock().await;
            if state.phase != AgentHarnessPhase::Idle {
                return Err(AgentHarnessError::new(
                    AgentHarnessErrorCode::Busy,
                    "AgentHarness is busy",
                ));
            }
            state.phase = AgentHarnessPhase::Turn;
        }

        let turn_state = match self.create_turn_state().await {
            Ok(ts) => ts,
            Err(e) => {
                self.shared.state.lock().await.phase = AgentHarnessPhase::Idle;
                return Err(e);
            }
        };

        let skill = match turn_state.resources.skills.iter().find(|s| s.name == name) {
            Some(s) => s.clone(),
            None => {
                self.shared.state.lock().await.phase = AgentHarnessPhase::Idle;
                return Err(AgentHarnessError::new(
                    AgentHarnessErrorCode::InvalidArgument,
                    format!("Unknown skill: {}", name),
                ));
            }
        };

        let invocation = format_skill_invocation(&skill, additional_instructions);
        match self.execute_turn(turn_state, &invocation, &[]).await {
            Ok(msg) => Ok(msg),
            Err(e) => {
                self.shared.state.lock().await.phase = AgentHarnessPhase::Idle;
                Err(e)
            }
        }
    }

    /// Run a named prompt template with positional arguments. Busy-guards, looks the
    /// template up in resources, and runs a turn whose user message is the formatted
    /// template invocation. Ports `promptFromTemplate()`.
    pub async fn prompt_from_template(
        &self,
        name: &str,
        args: &[String],
    ) -> Result<AssistantMessage, AgentHarnessError> {
        {
            let mut state = self.shared.state.lock().await;
            if state.phase != AgentHarnessPhase::Idle {
                return Err(AgentHarnessError::new(
                    AgentHarnessErrorCode::Busy,
                    "AgentHarness is busy",
                ));
            }
            state.phase = AgentHarnessPhase::Turn;
        }

        let turn_state = match self.create_turn_state().await {
            Ok(ts) => ts,
            Err(e) => {
                self.shared.state.lock().await.phase = AgentHarnessPhase::Idle;
                return Err(e);
            }
        };

        let template = match turn_state
            .resources
            .prompt_templates
            .iter()
            .find(|t| t.name == name)
        {
            Some(t) => t.clone(),
            None => {
                self.shared.state.lock().await.phase = AgentHarnessPhase::Idle;
                return Err(AgentHarnessError::new(
                    AgentHarnessErrorCode::InvalidArgument,
                    format!("Unknown prompt template: {}", name),
                ));
            }
        };

        let invocation = format_prompt_template_invocation(&template, args);
        match self.execute_turn(turn_state, &invocation, &[]).await {
            Ok(msg) => Ok(msg),
            Err(e) => {
                self.shared.state.lock().await.phase = AgentHarnessPhase::Idle;
                Err(e)
            }
        }
    }

    // ── abort / wait_for_idle ─────────────────────────────────────────────────────

    /// Wait until any in-flight run completes. Ports `waitForIdle`.
    pub async fn wait_for_idle(&self) {
        let done = { self.shared.state.lock().await.run_done.clone() };
        if let Some(mut rx) = done {
            // Loop until the watch reports completion. `changed()` errors only if
            // the sender dropped, which also signals the run ended.
            while !*rx.borrow() {
                if rx.changed().await.is_err() {
                    break;
                }
            }
        }
    }

    /// Clear queues, cancel the active run, wait for it to settle, and emit `abort`.
    /// Ports `abort`.
    pub async fn abort(&self) -> Result<AbortResult, AgentHarnessError> {
        let (cleared_steer, cleared_follow_up, cancel) = {
            let mut state = self.shared.state.lock().await;
            let cleared_steer = std::mem::take(&mut state.steer_queue);
            let cleared_follow_up = std::mem::take(&mut state.follow_up_queue);
            (cleared_steer, cleared_follow_up, state.run_cancel.clone())
        };
        if let Some(cancel) = cancel {
            cancel.cancel();
        }
        // Best-effort: collect errors but always attempt all steps (matches pi).
        let mut first_error: Option<AgentHarnessError> = None;
        if let Err(e) = self.emit_queue_update().await {
            first_error.get_or_insert(e);
        }
        self.wait_for_idle().await;
        if let Err(e) = self
            .emit_own(AgentHarnessOwnEvent::Abort {
                cleared_steer: cleared_steer.clone(),
                cleared_follow_up: cleared_follow_up.clone(),
            })
            .await
        {
            first_error.get_or_insert(e);
        }
        if let Some(e) = first_error {
            return Err(e);
        }
        Ok(AbortResult {
            cleared_steer,
            cleared_follow_up,
        })
    }
}

/// Result of [`AgentHarness::abort`]. Ports `AbortResult`.
#[derive(Debug, Clone, PartialEq)]
pub struct AbortResult {
    pub cleared_steer: Vec<AgentMessage>,
    pub cleared_follow_up: Vec<AgentMessage>,
}

enum QueueTarget {
    Steer,
    FollowUp,
}

/// Drain a steering/follow-up queue per its [`QueueMode`], emitting a queue_update
/// when non-empty. Ports `drainQueuedMessages`.
async fn drain_queue<S: crate::harness::session::SessionStorage + 'static>(
    shared: &Arc<HarnessShared<S>>,
    target: QueueTarget,
    mode: QueueMode,
) -> Vec<AgentMessage> {
    let drained = {
        let mut state = shared.state_lock().await;
        let queue = match target {
            QueueTarget::Steer => &mut state.steer_queue,
            QueueTarget::FollowUp => &mut state.follow_up_queue,
        };
        match mode {
            QueueMode::All => std::mem::take(queue),
            QueueMode::OneAtATime => {
                if queue.is_empty() {
                    Vec::new()
                } else {
                    vec![queue.remove(0)]
                }
            }
        }
    };
    if drained.is_empty() {
        return drained;
    }
    // Emit a queue update; on failure, restore (matches pi's unshift-on-error).
    if shared.emit_queue_update_for_drain().await.is_err() {
        let mut state = shared.state_lock().await;
        let queue = match target {
            QueueTarget::Steer => &mut state.steer_queue,
            QueueTarget::FollowUp => &mut state.follow_up_queue,
        };
        for (i, m) in drained.iter().enumerate() {
            queue.insert(i, m.clone());
        }
        return Vec::new();
    }
    drained
}
