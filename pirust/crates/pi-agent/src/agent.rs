//! The stateful `Agent` actor: a tokio task owns the transcript + runtime state
//! and the steering/follow-up queues, drives `run_agent_loop` as a sub-task, and
//! rebuilds state purely from the loop's event stream (port of `processEvents`).
//!
//! Ports pi-agent-core's `Agent` class (`agent.ts`): `PendingMessageQueue`,
//! `runWithLifecycle`, `processEvents`, `createLoopConfig`, `continue`,
//! `handleRunFailure`, `finishRun`.

use std::collections::{HashSet, VecDeque};
use std::sync::Arc;

use pi_ai::{LlmProvider, Model, StopReason, ThinkingLevel};
use tokio::sync::{broadcast, mpsc, oneshot, Mutex};
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;

use crate::agent_loop::run_agent_loop;
use crate::tool::AgentTool;
use crate::types::{
    AfterToolCall, AgentContext, AgentEvent, AgentLoopConfig, AgentMessage, BeforeToolCall,
    ConvertToLlm, MessageQueueFn, QueueMode, ToolExecutionMode,
};

// ---------------------------------------------------------------------------
// Public state snapshot
// ---------------------------------------------------------------------------

/// A snapshot of the agent's current state. Cloned on each `state()` read.
///
/// Ports pi's `AgentState`. `streaming_message` holds the in-flight assistant
/// message while a turn is streaming; `pending_tool_calls` tracks tool-call ids
/// currently executing; `error_message` carries the last turn's error text.
#[derive(Debug, Clone)]
pub struct AgentState {
    pub system_prompt: String,
    pub model: Model,
    pub thinking_level: ThinkingLevel,
    pub messages: Vec<AgentMessage>,
    pub is_streaming: bool,
    pub streaming_message: Option<AgentMessage>,
    pub pending_tool_calls: HashSet<String>,
    pub error_message: Option<String>,
}

impl AgentState {
    fn new(system_prompt: String, model: Model, thinking_level: ThinkingLevel) -> Self {
        AgentState {
            system_prompt,
            model,
            thinking_level,
            messages: Vec::new(),
            is_streaming: false,
            streaming_message: None,
            pending_tool_calls: HashSet::new(),
            error_message: None,
        }
    }
}

// ---------------------------------------------------------------------------
// Pending message queue (steering / follow-up)
// ---------------------------------------------------------------------------

/// FIFO queue of messages awaiting injection, drained per `QueueMode`.
/// Ports pi's `PendingMessageQueue` (agent.ts 118–152).
#[derive(Debug)]
pub struct PendingMessageQueue {
    items: VecDeque<AgentMessage>,
    pub mode: QueueMode,
}

impl PendingMessageQueue {
    pub fn new(mode: QueueMode) -> Self {
        PendingMessageQueue {
            items: VecDeque::new(),
            mode,
        }
    }

    /// Append a message to the back of the queue.
    pub fn enqueue(&mut self, message: AgentMessage) {
        self.items.push_back(message);
    }

    /// Whether any messages remain queued.
    pub fn has_items(&self) -> bool {
        !self.items.is_empty()
    }

    /// Drain per the mode: `All` returns every queued message; `OneAtATime`
    /// returns the single oldest (or `[]` when empty).
    pub fn drain(&mut self) -> Vec<AgentMessage> {
        match self.mode {
            QueueMode::All => self.items.drain(..).collect(),
            QueueMode::OneAtATime => self.items.pop_front().into_iter().collect(),
        }
    }

    /// Remove all queued messages.
    pub fn clear(&mut self) {
        self.items.clear();
    }
}

// ---------------------------------------------------------------------------
// Commands
// ---------------------------------------------------------------------------

/// Control messages sent to the actor over its command channel.
pub enum Command {
    /// Start a new run from the given prompt messages.
    Prompt(Vec<AgentMessage>),
    /// Continue from the current transcript (drains steering/follow-up if the
    /// last message is an assistant message; otherwise continues the context).
    Continue,
    /// Queue a steering message (injected after the current turn).
    Steer(AgentMessage),
    /// Queue a follow-up message (run only after the agent would otherwise stop).
    FollowUp(AgentMessage),
    /// Abort the active run, if any.
    Abort,
    /// Clear transcript + runtime state + both queues (only when no run is active).
    Reset,
    /// Clear both steering and follow-up queues.
    ClearAllQueues,
    /// Read a clone of the current state.
    GetState(oneshot::Sender<AgentState>),
    /// Resolve once the agent is idle (immediately if no run is active).
    WaitForIdle(oneshot::Sender<()>),
    /// Change the model used for the next run.
    SetModel(Model),
    /// Change the thinking level used for the next run.
    SetThinkingLevel(ThinkingLevel),
    /// Change the system prompt used for the next run.
    SetSystemPrompt(String),
    /// Replace the tool set used for the next run.
    SetTools(Vec<Arc<dyn AgentTool>>),
}

// ---------------------------------------------------------------------------
// Options
// ---------------------------------------------------------------------------

/// Construction options for an [`Agent`]. Analog of pi's `AgentOptions`.
///
/// The closure-typed fields (`convert_to_llm`, hooks) are owned and moved into
/// each run's `AgentLoopConfig`, so they must be reconstructable per run — we
/// store them as builders behind the actor rather than cloning per turn.
pub struct AgentOptions {
    pub system_prompt: String,
    pub model: Model,
    pub thinking_level: ThinkingLevel,
    pub tools: Vec<Arc<dyn AgentTool>>,
    pub provider: Arc<dyn LlmProvider>,
    /// Optional override for converting agent messages to LLM messages. Rebuilt
    /// per run; `None` uses the identity default.
    pub convert_to_llm: Option<Box<dyn Fn() -> ConvertToLlm + Send + Sync>>,
    /// Optional builder for the `before_tool_call` hook (rebuilt per run).
    pub before_tool_call: Option<Box<dyn Fn() -> BeforeToolCall + Send + Sync>>,
    /// Optional builder for the `after_tool_call` hook (rebuilt per run).
    pub after_tool_call: Option<Box<dyn Fn() -> AfterToolCall + Send + Sync>>,
    pub tool_execution: ToolExecutionMode,
    pub steering_mode: QueueMode,
    pub follow_up_mode: QueueMode,
}

impl AgentOptions {
    /// Minimal options: a provider and model, empty everything else.
    pub fn new(provider: Arc<dyn LlmProvider>, model: Model) -> Self {
        AgentOptions {
            system_prompt: String::new(),
            model,
            thinking_level: ThinkingLevel::Off,
            tools: Vec::new(),
            provider,
            convert_to_llm: None,
            before_tool_call: None,
            after_tool_call: None,
            tool_execution: ToolExecutionMode::Parallel,
            steering_mode: QueueMode::OneAtATime,
            follow_up_mode: QueueMode::OneAtATime,
        }
    }
}

// ---------------------------------------------------------------------------
// Handle
// ---------------------------------------------------------------------------

/// A cloneable handle to a spawned [`Agent`] actor.
///
/// Callers send [`Command`]s over `cmd_tx`; lifecycle [`AgentEvent`]s are
/// published over the `events` broadcast channel (`subscribe()` to receive).
#[derive(Clone)]
pub struct Agent {
    cmd_tx: mpsc::Sender<Command>,
    events: broadcast::Sender<AgentEvent>,
}

impl Agent {
    /// Spawn the actor task and return a handle to it.
    pub fn spawn(options: AgentOptions) -> Agent {
        let (cmd_tx, cmd_rx) = mpsc::channel::<Command>(64);
        let (event_tx, _event_rx) = broadcast::channel::<AgentEvent>(256);

        let actor = Actor::new(options, event_tx.clone());
        tokio::spawn(actor.run(cmd_rx));

        Agent {
            cmd_tx,
            events: event_tx,
        }
    }

    /// Subscribe to lifecycle events. Each subscriber gets its own receiver.
    pub fn subscribe(&self) -> broadcast::Receiver<AgentEvent> {
        self.events.subscribe()
    }

    // -- Control surface ----------------------------------------------------
    // Each method sends a `Command`; if the actor has stopped, sends are dropped.

    /// Start a new run from text.
    pub async fn prompt(&self, text: impl Into<String>) {
        let _ = self
            .cmd_tx
            .send(Command::Prompt(vec![AgentMessage::user_text(text.into())]))
            .await;
    }

    /// Start a new run from a batch of messages.
    pub async fn prompt_messages(&self, messages: Vec<AgentMessage>) {
        let _ = self.cmd_tx.send(Command::Prompt(messages)).await;
    }

    /// Continue from the current transcript (steering/follow-up aware).
    pub async fn continue_(&self) {
        let _ = self.cmd_tx.send(Command::Continue).await;
    }

    /// Queue a steering message.
    pub async fn steer(&self, message: AgentMessage) {
        let _ = self.cmd_tx.send(Command::Steer(message)).await;
    }

    /// Queue a follow-up message.
    pub async fn follow_up(&self, message: AgentMessage) {
        let _ = self.cmd_tx.send(Command::FollowUp(message)).await;
    }

    /// Abort the active run, if any.
    pub async fn abort(&self) {
        let _ = self.cmd_tx.send(Command::Abort).await;
    }

    /// Clear transcript + runtime state + queues (only when idle).
    pub async fn reset(&self) {
        let _ = self.cmd_tx.send(Command::Reset).await;
    }

    /// Clear both steering and follow-up queues.
    pub async fn clear_all_queues(&self) {
        let _ = self.cmd_tx.send(Command::ClearAllQueues).await;
    }

    /// Resolve once the agent is idle (immediately if no run is active).
    pub async fn wait_for_idle(&self) {
        let (tx, rx) = oneshot::channel();
        if self.cmd_tx.send(Command::WaitForIdle(tx)).await.is_err() {
            return;
        }
        let _ = rx.await;
    }

    /// Read a clone of the current state.
    pub async fn state(&self) -> AgentState {
        let (tx, rx) = oneshot::channel();
        let _ = self.cmd_tx.send(Command::GetState(tx)).await;
        rx.await.expect("actor dropped state request")
    }

    /// Set the model used for the next run.
    pub async fn set_model(&self, model: Model) {
        let _ = self.cmd_tx.send(Command::SetModel(model)).await;
    }

    /// Set the thinking level used for the next run.
    pub async fn set_thinking_level(&self, level: ThinkingLevel) {
        let _ = self.cmd_tx.send(Command::SetThinkingLevel(level)).await;
    }

    /// Set the system prompt used for the next run.
    pub async fn set_system_prompt(&self, prompt: impl Into<String>) {
        let _ = self
            .cmd_tx
            .send(Command::SetSystemPrompt(prompt.into()))
            .await;
    }

    /// Replace the tool set used for the next run.
    pub async fn set_tools(&self, tools: Vec<Arc<dyn AgentTool>>) {
        let _ = self.cmd_tx.send(Command::SetTools(tools)).await;
    }
}

// ---------------------------------------------------------------------------
// Actor internals
// ---------------------------------------------------------------------------

/// State for the currently-active run.
struct ActiveRun {
    cancel: CancellationToken,
    loop_events: mpsc::UnboundedReceiver<AgentEvent>,
    join: JoinHandle<Vec<AgentMessage>>,
    idle_waiters: Vec<oneshot::Sender<()>>,
}

/// The actor: owns state + shared queues + per-run config builders, drives runs.
struct Actor {
    state: AgentState,
    steering: Arc<Mutex<PendingMessageQueue>>,
    follow_up: Arc<Mutex<PendingMessageQueue>>,
    provider: Arc<dyn LlmProvider>,
    tools: Vec<Arc<dyn AgentTool>>,
    convert_to_llm: Option<Box<dyn Fn() -> ConvertToLlm + Send + Sync>>,
    before_tool_call: Option<Box<dyn Fn() -> BeforeToolCall + Send + Sync>>,
    after_tool_call: Option<Box<dyn Fn() -> AfterToolCall + Send + Sync>>,
    tool_execution: ToolExecutionMode,
    event_tx: broadcast::Sender<AgentEvent>,
    active: Option<ActiveRun>,
}

impl Actor {
    fn new(options: AgentOptions, event_tx: broadcast::Sender<AgentEvent>) -> Self {
        let state = AgentState::new(options.system_prompt, options.model, options.thinking_level);
        Actor {
            state,
            steering: Arc::new(Mutex::new(PendingMessageQueue::new(options.steering_mode))),
            follow_up: Arc::new(Mutex::new(PendingMessageQueue::new(options.follow_up_mode))),
            provider: options.provider,
            tools: options.tools,
            convert_to_llm: options.convert_to_llm,
            before_tool_call: options.before_tool_call,
            after_tool_call: options.after_tool_call,
            tool_execution: options.tool_execution,
            event_tx,
            active: None,
        }
    }

    /// Main actor loop: `select!` over incoming commands and (while a run is
    /// active) the running loop's event channel, so `steer`/`abort` are honored
    /// WHILE a run is active.
    async fn run(mut self, mut cmd_rx: mpsc::Receiver<Command>) {
        loop {
            tokio::select! {
                // Command intake.
                maybe_cmd = cmd_rx.recv() => {
                    match maybe_cmd {
                        Some(cmd) => self.handle_command(cmd).await,
                        // All handles dropped: abort any active run and exit.
                        None => {
                            if let Some(active) = &self.active {
                                active.cancel.cancel();
                            }
                            break;
                        }
                    }
                }

                // Loop events (only polled while a run is active).
                maybe_ev = recv_loop_event(&mut self.active), if self.active.is_some() => {
                    match maybe_ev {
                        Some(ev) => {
                            self.reduce_state(&ev);
                            // Rebroadcast; ignore "no subscribers" errors.
                            let _ = self.event_tx.send(ev);
                        }
                        // Channel closed → the run finished.
                        None => self.finish_run().await,
                    }
                }
            }
        }
    }

    /// Port of `processEvents` state reductions (agent.ts 509–547). The actor's
    /// transcript is rebuilt PURELY from this stream: messages are appended only
    /// on `message_end`, never from the loop's return value (no double-append).
    fn reduce_state(&mut self, event: &AgentEvent) {
        match event {
            AgentEvent::MessageStart { message } | AgentEvent::MessageUpdate { message, .. } => {
                self.state.streaming_message = Some(message.clone());
            }
            AgentEvent::MessageEnd { message } => {
                self.state.streaming_message = None;
                self.state.messages.push(message.clone());
            }
            AgentEvent::ToolExecutionStart { tool_call_id, .. } => {
                self.state.pending_tool_calls.insert(tool_call_id.clone());
            }
            AgentEvent::ToolExecutionEnd { tool_call_id, .. } => {
                self.state.pending_tool_calls.remove(tool_call_id);
            }
            AgentEvent::TurnEnd {
                message: AgentMessage::Assistant(a),
                ..
            } if matches!(a.stop_reason, Some(StopReason::Error)) => {
                // Surface the error; the assistant text carries detail.
                self.state.error_message = Some(error_text(a));
            }
            AgentEvent::AgentEnd { .. } => {
                self.state.streaming_message = None;
            }
            _ => {}
        }
    }

    /// Called when the active run's event channel closes. Mirrors pi's
    /// `finishRun`: clear runtime-owned state and resolve idle waiters.
    async fn finish_run(&mut self) {
        if let Some(mut active) = self.active.take() {
            // Drain any straggler events the loop emitted before closing.
            while let Ok(ev) = active.loop_events.try_recv() {
                self.reduce_state(&ev);
                let _ = self.event_tx.send(ev);
            }
            // NOTE(Phase 7): no handleRunFailure analog — a panicked loop task
            // currently does not synthesize an error message/events the way pi's
            // agent.ts does; the loop converts errors to StopReason::Error so this
            // only bites on a genuine bug-panic. Revisit with the harness.
            let _ = active.join.await;
            self.state.is_streaming = false;
            self.state.streaming_message = None;
            self.state.pending_tool_calls.clear();
            for waiter in active.idle_waiters.drain(..) {
                let _ = waiter.send(());
            }
        }
    }

    async fn handle_command(&mut self, cmd: Command) {
        match cmd {
            Command::Prompt(messages) => {
                if self.active.is_some() {
                    // pi throws; we emulate by ignoring with a note (no panic in an actor).
                    tracing_note("Prompt ignored: a run is already active");
                } else {
                    self.start_run(messages, false);
                }
            }
            Command::Continue => self.handle_continue().await,
            Command::Steer(m) => {
                self.steering.lock().await.enqueue(m);
            }
            Command::FollowUp(m) => {
                self.follow_up.lock().await.enqueue(m);
            }
            Command::Abort => {
                if let Some(active) = &self.active {
                    active.cancel.cancel();
                }
            }
            Command::Reset => {
                // Only reset when not active (documented choice; see plan 4.4).
                if self.active.is_none() {
                    self.state.messages.clear();
                    self.state.streaming_message = None;
                    self.state.pending_tool_calls.clear();
                    self.state.error_message = None;
                    self.steering.lock().await.clear();
                    self.follow_up.lock().await.clear();
                }
            }
            Command::ClearAllQueues => {
                self.steering.lock().await.clear();
                self.follow_up.lock().await.clear();
            }
            Command::GetState(tx) => {
                let _ = tx.send(self.state.clone());
            }
            Command::WaitForIdle(tx) => match &mut self.active {
                Some(active) => active.idle_waiters.push(tx),
                None => {
                    let _ = tx.send(());
                }
            },
            Command::SetModel(model) => self.state.model = model,
            Command::SetThinkingLevel(level) => self.state.thinking_level = level,
            Command::SetSystemPrompt(prompt) => self.state.system_prompt = prompt,
            Command::SetTools(tools) => self.tools = tools,
        }
    }

    /// Port of pi's `continue` (agent.ts 338–365): if the last message is an
    /// assistant message, drain steering (with skip-initial-poll) else follow-up,
    /// else error; otherwise continue from the existing transcript.
    async fn handle_continue(&mut self) {
        if self.active.is_some() {
            tracing_note("Continue ignored: a run is already active");
            return;
        }
        let last = self.state.messages.last().cloned();
        let Some(last) = last else {
            tracing_note("Continue ignored: no messages to continue from");
            return;
        };

        if let AgentMessage::Assistant(_) = last {
            let steered = self.steering.lock().await.drain();
            if !steered.is_empty() {
                // skip_initial_steering_poll: the drained messages are the prompts.
                self.start_run(steered, true);
                return;
            }
            let follow = self.follow_up.lock().await.drain();
            if !follow.is_empty() {
                self.start_run(follow, false);
                return;
            }
            tracing_note("Continue ignored: cannot continue from assistant message");
            return;
        }

        // Last message is user/toolResult → continue from the existing transcript.
        self.start_run(Vec::new(), false);
    }

    /// Start a run from `prompts`. Set up shared-queue-backed loop config, mark
    /// streaming, spawn the loop. State is rebuilt from events, so the prompts
    /// must NOT already be in `state.messages` (the loop emits message_end for
    /// them and the actor appends on that event).
    fn start_run(&mut self, prompts: Vec<AgentMessage>, skip_initial_steering_poll: bool) {
        self.state.is_streaming = true;
        self.state.streaming_message = None;
        self.state.error_message = None;

        let cancel = CancellationToken::new();
        let (loop_tx, loop_events) = mpsc::unbounded_channel::<AgentEvent>();

        let context = AgentContext {
            system_prompt: self.state.system_prompt.clone(),
            messages: self.state.messages.clone(),
            tools: self.tools.clone(),
        };

        let mut config = AgentLoopConfig::new(self.state.model.clone());
        config.options.thinking_level = self.state.thinking_level;
        config.tool_execution = self.tool_execution;
        if let Some(build) = &self.convert_to_llm {
            config.convert_to_llm = build();
        }
        if let Some(build) = &self.before_tool_call {
            config.before_tool_call = Some(build());
        }
        if let Some(build) = &self.after_tool_call {
            config.after_tool_call = Some(build());
        }
        config.get_steering_messages = Some(steering_callback(
            Arc::clone(&self.steering),
            skip_initial_steering_poll,
        ));
        config.get_follow_up_messages = Some(queue_callback(Arc::clone(&self.follow_up)));

        let provider = Arc::clone(&self.provider);
        let cancel_for_loop = cancel.clone();
        let join = tokio::spawn(async move {
            run_agent_loop(prompts, context, config, provider, cancel_for_loop, loop_tx).await
        });

        self.active = Some(ActiveRun {
            cancel,
            loop_events,
            join,
            idle_waiters: Vec::new(),
        });
    }
}

/// Receive the next loop event, returning `None` when there is no active run or
/// the channel has closed. Used as the `select!` loop-event source.
async fn recv_loop_event(active: &mut Option<ActiveRun>) -> Option<AgentEvent> {
    match active {
        Some(run) => run.loop_events.recv().await,
        None => None,
    }
}

/// Build a follow-up (or generic) queue callback that drains the shared queue.
fn queue_callback(queue: Arc<Mutex<PendingMessageQueue>>) -> MessageQueueFn {
    Box::new(move || {
        let queue = Arc::clone(&queue);
        Box::pin(async move { queue.lock().await.drain() })
    })
}

/// Build a steering callback that optionally skips its FIRST poll (returning
/// `[]`), mirroring pi's `skipInitialSteeringPoll` one-shot for `Continue`.
fn steering_callback(queue: Arc<Mutex<PendingMessageQueue>>, skip_first: bool) -> MessageQueueFn {
    let skip = Arc::new(std::sync::atomic::AtomicBool::new(skip_first));
    Box::new(move || {
        let queue = Arc::clone(&queue);
        let skip = Arc::clone(&skip);
        Box::pin(async move {
            if skip.swap(false, std::sync::atomic::Ordering::SeqCst) {
                return Vec::new();
            }
            queue.lock().await.drain()
        })
    })
}

/// Extract the concatenated text of an assistant message (used for `error_message`).
fn error_text(message: &pi_ai::AssistantMessage) -> String {
    message
        .content
        .iter()
        .filter_map(|c| match c {
            pi_ai::Content::Text { text, .. } => Some(text.as_str()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("")
}

/// Placeholder for structured logging. The crate does not depend on `tracing`,
/// so dropped/ignored commands are recorded via `debug_assert`-friendly eprintln
/// only in debug builds to aid local diagnosis without adding a dependency.
fn tracing_note(_msg: &str) {
    #[cfg(debug_assertions)]
    eprintln!("pi-agent actor: {_msg}");
}

// ---------------------------------------------------------------------------
// Tests (Task 4.3): queue drain semantics
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn user(text: &str) -> AgentMessage {
        AgentMessage::user_text(text)
    }

    #[test]
    fn queue_one_at_a_time_drains_oldest_each_poll() {
        let mut q = PendingMessageQueue::new(QueueMode::OneAtATime);
        assert!(!q.has_items());
        q.enqueue(user("a"));
        q.enqueue(user("b"));
        assert!(q.has_items());

        let first = q.drain();
        assert_eq!(first.len(), 1);
        assert_eq!(first[0], user("a"));

        let second = q.drain();
        assert_eq!(second.len(), 1);
        assert_eq!(second[0], user("b"));

        assert!(!q.has_items());
        assert!(q.drain().is_empty());
    }

    #[test]
    fn queue_all_drains_everything_at_once() {
        let mut q = PendingMessageQueue::new(QueueMode::All);
        q.enqueue(user("a"));
        q.enqueue(user("b"));
        q.enqueue(user("c"));

        let drained = q.drain();
        assert_eq!(drained, vec![user("a"), user("b"), user("c")]);
        assert!(!q.has_items());
        assert!(q.drain().is_empty());
    }

    #[test]
    fn queue_clear_removes_all() {
        let mut q = PendingMessageQueue::new(QueueMode::OneAtATime);
        q.enqueue(user("a"));
        q.enqueue(user("b"));
        q.clear();
        assert!(!q.has_items());
        assert!(q.drain().is_empty());
    }
}
