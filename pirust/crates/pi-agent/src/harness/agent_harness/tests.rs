//! Tests for the AgentHarness (Tasks 7.2–7.4).

use std::sync::Arc;
use std::sync::Mutex as StdMutex;

use async_trait::async_trait;
use pi_ai::{Content, FauxProvider, LlmProvider, Model, ToolSchema};
use serde_json::{json, Value};
use tokio_util::sync::CancellationToken;

use crate::harness::env::LocalExecutionEnv;
use crate::harness::session::EntryKind;
use crate::harness::session::{
    MemorySessionStorage, Session, SessionEntry, SessionMetadata, SessionStorage,
};
use crate::tool::AgentTool;
use crate::types::{AgentToolResult, AgentToolUpdateCallback, ToolError};

use super::*;

// ── test tools ───────────────────────────────────────────────────────────────

struct EchoTool;
#[async_trait]
impl AgentTool for EchoTool {
    fn name(&self) -> &str {
        "echo"
    }
    fn schema(&self) -> ToolSchema {
        ToolSchema {
            name: "echo".into(),
            description: "echo".into(),
            parameters: json!({ "type": "object" }),
        }
    }
    async fn execute(
        &self,
        _id: &str,
        args: Value,
        _cancel: CancellationToken,
        _on_update: &AgentToolUpdateCallback,
    ) -> Result<AgentToolResult, ToolError> {
        let text = args.get("text").and_then(|v| v.as_str()).unwrap_or("");
        Ok(AgentToolResult {
            content: vec![Content::text(format!("echo: {text}"))],
            details: Value::Null,
            terminate: false,
        })
    }
}

/// A provider that records the model id of every `stream` request and delegates
/// to an inner [`FauxProvider`]. Used to assert which model a turn was sent with.
struct RecordingProvider {
    inner: FauxProvider,
    models: Arc<StdMutex<Vec<String>>>,
}

impl RecordingProvider {
    fn new(models: Arc<StdMutex<Vec<String>>>) -> Self {
        RecordingProvider {
            inner: FauxProvider::new(),
            models,
        }
    }
}

#[async_trait]
impl LlmProvider for RecordingProvider {
    async fn stream(&self, request: pi_ai::StreamRequest) -> pi_ai::EventStream {
        self.models.lock().unwrap().push(request.model.id.clone());
        self.inner.stream(request).await
    }
}

/// An echo tool that sleeps briefly so a concurrent `set_model` lands mid-run.
struct SlowEchoTool;
#[async_trait]
impl AgentTool for SlowEchoTool {
    fn name(&self) -> &str {
        "echo"
    }
    fn schema(&self) -> ToolSchema {
        ToolSchema {
            name: "echo".into(),
            description: "echo".into(),
            parameters: json!({ "type": "object" }),
        }
    }
    async fn execute(
        &self,
        _id: &str,
        _args: Value,
        _cancel: CancellationToken,
        _on_update: &AgentToolUpdateCallback,
    ) -> Result<AgentToolResult, ToolError> {
        tokio::time::sleep(std::time::Duration::from_millis(60)).await;
        Ok(AgentToolResult {
            content: vec![Content::text("echo: slow")],
            details: Value::Null,
            terminate: false,
        })
    }
}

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

fn make_session() -> Session<MemorySessionStorage> {
    Session::new(MemorySessionStorage::new(None, None).unwrap())
}

fn make_harness(
    session: Session<MemorySessionStorage>,
    provider: Arc<dyn LlmProvider>,
) -> AgentHarness<MemorySessionStorage> {
    make_harness_with_tools(session, provider, Vec::new())
}

fn make_harness_with_tools(
    session: Session<MemorySessionStorage>,
    provider: Arc<dyn LlmProvider>,
    tools: Vec<Arc<dyn AgentTool>>,
) -> AgentHarness<MemorySessionStorage> {
    let env: Arc<dyn crate::harness::env::ExecutionEnv> = Arc::new(LocalExecutionEnv::new("."));
    let mut opts = AgentHarnessOptions::new(env, session, provider, model());
    opts.tools = tools;
    AgentHarness::new(opts).unwrap()
}

// Test helpers exposed on the harness for state inspection / forcing phase.
impl<S: SessionStorage + 'static> AgentHarness<S> {
    pub(crate) async fn test_set_phase(&self, phase: AgentHarnessPhase) {
        self.shared.state.lock().await.phase = phase;
    }

    pub(crate) async fn test_pending_count(&self) -> usize {
        self.shared.state.lock().await.pending_session_writes.len()
    }

    /// Push a pending durable write directly (models a busy-path `set_model` that
    /// already deferred a write). Test-only.
    pub(crate) async fn test_queue_pending_model_change(&self, provider: &str, model_id: &str) {
        self.shared.state.lock().await.pending_session_writes.push(
            PendingSessionWrite::ModelChange {
                provider: provider.to_string(),
                model_id: model_id.to_string(),
            },
        );
    }
}

async fn entries_of(harness: &AgentHarness<MemorySessionStorage>) -> Vec<SessionEntry> {
    harness.shared.session.get_entries().await.unwrap()
}

// ── Task 7.2 ───────────────────────────────────────────────────────────────

#[tokio::test]
async fn idle_set_model_appends_model_change_entry() {
    let faux = FauxProvider::new();
    let h = make_harness(make_session(), Arc::new(faux));

    h.set_model(Model {
        id: "claude-3".into(),
        provider: "anthropic".into(),
        ..model()
    })
    .await
    .unwrap();

    let entries = entries_of(&h).await;
    let model_changes: Vec<_> = entries
        .iter()
        .filter(|e| matches!(e.kind, EntryKind::ModelChange { .. }))
        .collect();
    assert_eq!(model_changes.len(), 1);
    match &model_changes[0].kind {
        EntryKind::ModelChange { provider, model_id } => {
            assert_eq!(provider, "anthropic");
            assert_eq!(model_id, "claude-3");
        }
        _ => unreachable!(),
    }
    assert_eq!(h.get_model().await.id, "claude-3");
}

#[tokio::test]
async fn busy_set_model_queues_pending_write_flushed_at_boundary() {
    let faux = FauxProvider::new();
    let h = make_harness(make_session(), Arc::new(faux));

    // Simulate an active run.
    h.test_set_phase(AgentHarnessPhase::Turn).await;

    h.set_model(Model {
        id: "claude-3".into(),
        provider: "anthropic".into(),
        ..model()
    })
    .await
    .unwrap();

    // No session entry yet; the write is pending.
    assert_eq!(h.test_pending_count().await, 1);
    let before: Vec<_> = entries_of(&h)
        .await
        .into_iter()
        .filter(|e| matches!(e.kind, EntryKind::ModelChange { .. }))
        .collect();
    assert_eq!(before.len(), 0, "no model_change persisted while busy");

    // Flush at the turn boundary.
    h.flush_pending_session_writes().await.unwrap();
    assert_eq!(h.test_pending_count().await, 0);
    let after: Vec<_> = entries_of(&h)
        .await
        .into_iter()
        .filter(|e| matches!(e.kind, EntryKind::ModelChange { .. }))
        .collect();
    assert_eq!(after.len(), 1, "model_change flushed at boundary");
}

#[tokio::test]
async fn append_message_idle_persists_busy_queues() {
    let faux = FauxProvider::new();
    let h = make_harness(make_session(), Arc::new(faux));

    // Idle: persists immediately.
    h.append_message(AgentMessage::user_text("idle msg"))
        .await
        .unwrap();
    let msgs: Vec<_> = entries_of(&h)
        .await
        .into_iter()
        .filter(|e| matches!(e.kind, EntryKind::Message { .. }))
        .collect();
    assert_eq!(msgs.len(), 1);

    // Busy: queued, not persisted.
    h.test_set_phase(AgentHarnessPhase::Turn).await;
    h.append_message(AgentMessage::user_text("busy msg"))
        .await
        .unwrap();
    assert_eq!(h.test_pending_count().await, 1);
    let msgs_busy: Vec<_> = entries_of(&h)
        .await
        .into_iter()
        .filter(|e| matches!(e.kind, EntryKind::Message { .. }))
        .collect();
    assert_eq!(msgs_busy.len(), 1, "busy append is not yet persisted");

    // Flush persists it.
    h.flush_pending_session_writes().await.unwrap();
    let msgs_flushed: Vec<_> = entries_of(&h)
        .await
        .into_iter()
        .filter(|e| matches!(e.kind, EntryKind::Message { .. }))
        .collect();
    assert_eq!(msgs_flushed.len(), 2);
}

#[tokio::test]
async fn set_thinking_level_idle_appends_entry() {
    let faux = FauxProvider::new();
    let h = make_harness(make_session(), Arc::new(faux));
    h.set_thinking_level(pi_ai::ThinkingLevel::High)
        .await
        .unwrap();
    let changes: Vec<_> = entries_of(&h)
        .await
        .into_iter()
        .filter(|e| matches!(e.kind, EntryKind::ThinkingLevelChange { .. }))
        .collect();
    assert_eq!(changes.len(), 1);
    match &changes[0].kind {
        EntryKind::ThinkingLevelChange { thinking_level } => assert_eq!(thinking_level, "high"),
        _ => unreachable!(),
    }
}

// ── Task 7.3 ───────────────────────────────────────────────────────────────

fn message_texts(entries: &[SessionEntry]) -> Vec<String> {
    entries
        .iter()
        .filter_map(|e| match &e.kind {
            EntryKind::Message { message } => Some(message.clone()),
            _ => None,
        })
        .map(|m| match m {
            AgentMessage::User(u) => format!("user:{}", content_text(&u.content)),
            AgentMessage::Assistant(a) => format!("assistant:{}", content_text(&a.content)),
            AgentMessage::ToolResult(t) => format!("tool:{}", content_text(&t.content)),
            other => format!("other:{other:?}"),
        })
        .collect()
}

fn content_text(content: &[Content]) -> String {
    content
        .iter()
        .filter_map(|c| match c {
            Content::Text { text, .. } => Some(text.clone()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("")
}

#[tokio::test]
async fn prompt_returns_assistant_and_persists_to_session() {
    let faux = FauxProvider::new();
    faux.push_text("hello there");
    let h = make_harness(make_session(), Arc::new(faux));

    let result = h.prompt("hi", &[]).await.unwrap();
    assert_eq!(content_text(&result.content), "hello there");
    assert_eq!(h.phase().await, AgentHarnessPhase::Idle);

    // The user + assistant messages are persisted.
    let texts = message_texts(&entries_of(&h).await);
    assert_eq!(texts, vec!["user:hi", "assistant:hello there"]);

    // build_context afterwards shows them.
    let ctx = h.shared.session.build_context().await.unwrap();
    assert_eq!(ctx.messages.len(), 2);
}

#[tokio::test]
async fn tool_call_hook_can_block_a_tool() {
    let faux = FauxProvider::new();
    faux.push_tool_call("c1", "echo", json!({ "text": "hi" }));
    faux.push_text("done after block");
    let h = make_harness_with_tools(make_session(), Arc::new(faux), vec![Arc::new(EchoTool)]);

    h.on(
        HookType::ToolCall,
        Arc::new(|_event| {
            Box::pin(async {
                Ok(Some(HarnessEventResult::ToolCall(ToolCallResult {
                    block: Some(true),
                    reason: Some("blocked by test".into()),
                })))
            })
        }),
    )
    .await;

    let result = h.prompt("please echo", &[]).await.unwrap();
    assert_eq!(content_text(&result.content), "done after block");

    // The persisted tool result must be the blocked-error text.
    let tool_results: Vec<String> = entries_of(&h)
        .await
        .iter()
        .filter_map(|e| match &e.kind {
            EntryKind::Message {
                message: AgentMessage::ToolResult(t),
            } => Some((content_text(&t.content), t.is_error)),
            _ => None,
        })
        .map(|(text, is_error)| {
            assert!(is_error, "blocked tool result should be an error");
            text
        })
        .collect();
    assert_eq!(tool_results.len(), 1);
    assert!(
        tool_results[0].contains("blocked by test"),
        "got: {}",
        tool_results[0]
    );
}

#[tokio::test]
async fn context_hook_transforms_messages() {
    let faux = FauxProvider::new();
    faux.push_text("ok");
    let h = make_harness(make_session(), Arc::new(faux));

    // Capture what the loop receives as context by having the hook inject an
    // extra message and asserting it flows through (the hook replaces messages).
    let seen: Arc<StdMutex<Option<usize>>> = Arc::new(StdMutex::new(None));
    let seen_clone = Arc::clone(&seen);
    h.on(
        HookType::Context,
        Arc::new(move |event| {
            let seen = Arc::clone(&seen_clone);
            Box::pin(async move {
                if let AgentHarnessOwnEvent::Context { messages } = event {
                    *seen.lock().unwrap() = Some(messages.len());
                    // Transform: append a synthetic user message.
                    let mut new_messages = messages;
                    new_messages.push(AgentMessage::user_text("injected by context hook"));
                    Ok(Some(HarnessEventResult::Context(ContextResult {
                        messages: new_messages,
                    })))
                } else {
                    Ok(None)
                }
            })
        }),
    )
    .await;

    h.prompt("hi", &[]).await.unwrap();
    // The context hook observed the single user message before the assistant turn.
    assert_eq!(*seen.lock().unwrap(), Some(1));
}

#[tokio::test]
async fn durable_model_change_mid_run_flushed_at_turn_end() {
    // Two-turn run: a (slow) tool call, then a text turn. While the run is active
    // (phase == Turn), a concurrent `set_model` queues a pending write that must
    // be flushed at a turn boundary, landing a model_change entry after the run.
    let faux = FauxProvider::new();
    faux.push_tool_call("c1", "echo", json!({ "text": "hi" }));
    faux.push_text("done");
    let h = Arc::new(make_harness_with_tools(
        make_session(),
        Arc::new(faux),
        vec![Arc::new(SlowEchoTool)],
    ));

    let runner = Arc::clone(&h);
    let prompt_task = tokio::spawn(async move { runner.prompt("go", &[]).await });

    // Wait until the run is active, then change the model mid-run.
    loop {
        if h.phase().await == AgentHarnessPhase::Turn {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(2)).await;
    }
    h.set_model(Model {
        id: "claude-3".into(),
        provider: "anthropic".into(),
        ..model()
    })
    .await
    .unwrap();

    let result = prompt_task.await.unwrap().unwrap();
    assert_eq!(content_text(&result.content), "done");

    let model_changes: Vec<_> = entries_of(&h)
        .await
        .into_iter()
        .filter(|e| matches!(e.kind, EntryKind::ModelChange { .. }))
        .collect();
    assert_eq!(
        model_changes.len(),
        1,
        "mid-run model change must be flushed to the session"
    );
}

#[tokio::test]
async fn subscriber_receives_event_stream() {
    let faux = FauxProvider::new();
    faux.push_text("hi back");
    let h = make_harness(make_session(), Arc::new(faux));

    let events: Arc<StdMutex<Vec<String>>> = Arc::new(StdMutex::new(Vec::new()));
    let events_clone = Arc::clone(&events);
    h.subscribe(Arc::new(move |event| {
        let events = Arc::clone(&events_clone);
        Box::pin(async move {
            let tag = match event {
                AgentHarnessEvent::Agent(a) => format!("agent:{a:?}"),
                AgentHarnessEvent::Own(o) => format!("own:{o:?}"),
            };
            events.lock().unwrap().push(tag);
            Ok(())
        })
    }))
    .await;

    h.prompt("hi", &[]).await.unwrap();

    let captured = events.lock().unwrap();
    // Agent lifecycle events forwarded.
    assert!(captured.iter().any(|e| e.contains("AgentStart")));
    assert!(captured.iter().any(|e| e.contains("AgentEnd")));
    // Harness own events emitted.
    assert!(captured.iter().any(|e| e.contains("SavePoint")));
    assert!(captured.iter().any(|e| e.contains("Settled")));
}

#[tokio::test]
async fn abort_ends_a_run() {
    // A tool call turn whose tool sleeps; abort cancels the run mid-flight.
    let faux = FauxProvider::new();
    faux.push_tool_call("c1", "echo", json!({ "text": "hi" }));
    faux.push_text("never reached cleanly");
    let h = Arc::new(make_harness_with_tools(
        make_session(),
        Arc::new(faux),
        vec![Arc::new(SlowEchoTool)],
    ));

    let runner = Arc::clone(&h);
    let prompt_task = tokio::spawn(async move { runner.prompt("go", &[]).await });

    loop {
        if h.phase().await == AgentHarnessPhase::Turn {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(2)).await;
    }
    let abort_result = h.abort().await.unwrap();
    assert!(abort_result.cleared_steer.is_empty());

    // The run completes (loop returns) and the harness returns to idle.
    let _ = prompt_task.await.unwrap();
    assert_eq!(h.phase().await, AgentHarnessPhase::Idle);
}

// ── FIX 1: prepare_next_turn — mid-run model change takes effect next turn ──────

#[tokio::test]
async fn mid_run_model_change_applies_to_next_turn_request() {
    // Two-turn run: a (slow) tool call, then a text turn. A concurrent `set_model`
    // lands while turn 1 is executing; the SECOND provider request must use the
    // NEW model. Without prepare_next_turn wiring, the loop would keep the old
    // model for turn 2 and this assertion fails.
    let models = Arc::new(StdMutex::new(Vec::<String>::new()));
    let recording = RecordingProvider::new(Arc::clone(&models));
    recording
        .inner
        .push_tool_call("c1", "echo", json!({ "text": "hi" }));
    recording.inner.push_text("done");

    let h = Arc::new(make_harness_with_tools(
        make_session(),
        Arc::new(recording),
        vec![Arc::new(SlowEchoTool)],
    ));

    let runner = Arc::clone(&h);
    let prompt_task = tokio::spawn(async move { runner.prompt("go", &[]).await });

    // Wait until the run is active, then change the model mid-run.
    loop {
        if h.phase().await == AgentHarnessPhase::Turn {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(2)).await;
    }
    h.set_model(Model {
        id: "claude-3".into(),
        provider: "anthropic".into(),
        ..model()
    })
    .await
    .unwrap();

    let result = prompt_task.await.unwrap().unwrap();
    assert_eq!(content_text(&result.content), "done");

    let recorded = models.lock().unwrap().clone();
    assert_eq!(
        recorded.len(),
        2,
        "two provider requests (tool + text turn)"
    );
    assert_eq!(recorded[0], "faux-1", "turn 1 used the original model");
    assert_eq!(
        recorded[1], "claude-3",
        "turn 2 must use the model set mid-run (prepare_next_turn)"
    );
}

// ── FIX 2: pending writes flushed even when a handler errors mid-run ────────────

#[tokio::test]
async fn pending_writes_flushed_when_handler_errors_mid_run() {
    // A subscriber errors on the first `message_end`, so the drain stops handling
    // and the later `turn_end`/`agent_end` are skipped (their flushes never run).
    // The run error-stops (empty faux queue → Error), so `prepare_next_turn` is not
    // reached either. A durable write queued before the run (busy → pending) must
    // still be persisted by the final-flush safety net once the run settles — even
    // though `prompt` returns the handler error.
    let faux = FauxProvider::new(); // empty queue → first turn error-stops
    let h = make_harness(make_session(), Arc::new(faux));

    // Queue a durable model change (as a busy-path `set_model` would have deferred).
    h.test_queue_pending_model_change("anthropic", "claude-3")
        .await;
    assert_eq!(h.test_pending_count().await, 1);

    // Subscriber errors on the first message_end (the user prompt's), so neither
    // turn_end nor agent_end is handled → no flush from those handlers.
    h.subscribe(Arc::new(move |event| {
        Box::pin(async move {
            if let AgentHarnessEvent::Agent(crate::types::AgentEvent::MessageEnd { .. }) = event {
                return Err(AgentHarnessError::new(
                    AgentHarnessErrorCode::Hook,
                    "subscriber boom",
                ));
            }
            Ok(())
        })
    }))
    .await;

    // The run surfaces the handler error.
    let result = h.prompt("go", &[]).await;
    assert!(result.is_err(), "handler error should surface from prompt");

    // ...but the queued model_change was NOT dropped: the safety net persisted it.
    let model_changes: Vec<_> = entries_of(&h)
        .await
        .into_iter()
        .filter(|e| matches!(e.kind, EntryKind::ModelChange { .. }))
        .collect();
    assert_eq!(
        model_changes.len(),
        1,
        "pending model_change must be flushed by the final-flush safety net"
    );
    // No pending writes remain after settle.
    assert_eq!(h.test_pending_count().await, 0);
}

// ── FIX 3: before_provider_request carries the real session id ─────────────────

#[tokio::test]
async fn before_provider_request_carries_session_id() {
    let storage = MemorySessionStorage::new(
        None,
        Some(SessionMetadata {
            id: "sess-xyz".to_string(),
            created_at: crate::harness::session::now_timestamp(),
        }),
    )
    .unwrap();
    let faux = FauxProvider::new();
    faux.push_text("hi");
    let h = make_harness(Session::new(storage), Arc::new(faux));

    let seen_id: Arc<StdMutex<Option<String>>> = Arc::new(StdMutex::new(None));
    let seen_clone = Arc::clone(&seen_id);
    h.on(
        HookType::BeforeProviderRequest,
        Arc::new(move |event| {
            let seen = Arc::clone(&seen_clone);
            Box::pin(async move {
                if let AgentHarnessOwnEvent::BeforeProviderRequest { session_id, .. } = event {
                    *seen.lock().unwrap() = Some(session_id);
                }
                Ok::<Option<HarnessEventResult>, _>(None)
            })
        }),
    )
    .await;

    h.prompt("go", &[]).await.unwrap();
    assert_eq!(seen_id.lock().unwrap().as_deref(), Some("sess-xyz"));
}

// ── Task 8b.2: AgentHarness::compact() ─────────────────────────────────────────

use crate::harness::compaction::CompactionResult;

/// Append a transcript of `n` user messages directly to the session (idle path).
async fn seed_user_messages(h: &AgentHarness<MemorySessionStorage>, n: usize) {
    for i in 0..n {
        h.shared
            .session
            .append_message(AgentMessage::user_text(format!("message {i}")))
            .await
            .unwrap();
    }
}

#[tokio::test]
async fn compact_appends_entry_and_next_context_shows_summary_and_tail() {
    let faux = FauxProvider::new();
    faux.push_text("## Goal\nThe summary of earlier work.");
    let h = make_harness(make_session(), Arc::new(faux));
    seed_user_messages(&h, 4).await;

    let result = h.compact(None).await.unwrap();
    assert!(result
        .summary
        .starts_with("## Goal\nThe summary of earlier work."));

    // A compaction entry was appended.
    let compactions: Vec<_> = entries_of(&h)
        .await
        .into_iter()
        .filter(|e| matches!(e.kind, EntryKind::Compaction { .. }))
        .collect();
    assert_eq!(compactions.len(), 1, "one compaction entry appended");

    // The next built context begins with the compaction summary, then the kept tail.
    let ctx = h.shared.session.build_context().await.unwrap();
    assert!(
        matches!(ctx.messages[0], AgentMessage::CompactionSummary(_)),
        "context begins with the compaction summary"
    );
    let cs = match &ctx.messages[0] {
        AgentMessage::CompactionSummary(cs) => cs,
        _ => unreachable!(),
    };
    assert!(cs
        .summary
        .starts_with("## Goal\nThe summary of earlier work."));
    // The kept tail (default keepRecentTokens is large, so all 4 messages survive).
    let tail: Vec<String> = ctx.messages[1..]
        .iter()
        .filter_map(|m| match m {
            AgentMessage::User(u) => Some(content_text(&u.content)),
            _ => None,
        })
        .collect();
    assert_eq!(
        tail,
        vec!["message 0", "message 1", "message 2", "message 3"]
    );
}

#[tokio::test]
async fn compact_busy_guard_errors_when_not_idle() {
    let faux = FauxProvider::new();
    let h = make_harness(make_session(), Arc::new(faux));
    seed_user_messages(&h, 2).await;
    h.test_set_phase(AgentHarnessPhase::Turn).await;
    let err = h.compact(None).await.unwrap_err();
    assert_eq!(err.code, AgentHarnessErrorCode::Busy);
}

#[tokio::test]
async fn compact_hook_can_cancel() {
    let faux = FauxProvider::new();
    faux.push_text("should not be used");
    let h = make_harness(make_session(), Arc::new(faux));
    seed_user_messages(&h, 4).await;

    h.on(
        HookType::SessionBeforeCompact,
        Arc::new(|_event| {
            Box::pin(async {
                Ok(Some(HarnessEventResult::SessionBeforeCompact(
                    SessionBeforeCompactResult {
                        cancel: Some(true),
                        compaction: None,
                    },
                )))
            })
        }),
    )
    .await;

    let err = h.compact(None).await.unwrap_err();
    assert_eq!(err.code, AgentHarnessErrorCode::Compaction);

    // No compaction entry appended.
    let compactions: Vec<_> = entries_of(&h)
        .await
        .into_iter()
        .filter(|e| matches!(e.kind, EntryKind::Compaction { .. }))
        .collect();
    assert!(
        compactions.is_empty(),
        "cancelled compaction appends nothing"
    );
    // Phase returns to idle.
    assert_eq!(h.phase().await, AgentHarnessPhase::Idle);
}

#[tokio::test]
async fn compact_hook_can_supply_summary_verbatim() {
    // The provider would error if asked (empty queue); the hook-provided summary
    // must be used verbatim WITHOUT calling the provider.
    let faux = FauxProvider::new();
    let h = make_harness(make_session(), Arc::new(faux));
    seed_user_messages(&h, 4).await;

    // We need the prepared first_kept_entry_id; capture it from the event.
    h.on(
        HookType::SessionBeforeCompact,
        Arc::new(|event| {
            Box::pin(async move {
                let first_kept = match event {
                    AgentHarnessOwnEvent::SessionBeforeCompact { preparation, .. } => {
                        preparation.first_kept_entry_id.clone()
                    }
                    _ => String::new(),
                };
                Ok(Some(HarnessEventResult::SessionBeforeCompact(
                    SessionBeforeCompactResult {
                        cancel: None,
                        compaction: Some(CompactionResult {
                            summary: "hook supplied summary".into(),
                            first_kept_entry_id: first_kept,
                            tokens_before: 7,
                            details: None,
                        }),
                    },
                )))
            })
        }),
    )
    .await;

    let result = h.compact(None).await.unwrap();
    assert_eq!(result.summary, "hook supplied summary");
    assert_eq!(result.tokens_before, 7);

    // The appended compaction entry carries from_hook = true.
    let compaction = entries_of(&h)
        .await
        .into_iter()
        .find(|e| matches!(e.kind, EntryKind::Compaction { .. }))
        .expect("compaction entry present");
    match compaction.kind {
        EntryKind::Compaction {
            summary, from_hook, ..
        } => {
            assert_eq!(summary, "hook supplied summary");
            assert_eq!(from_hook, Some(true));
        }
        _ => unreachable!(),
    }
}

// ── Task 8c.2: AgentHarness::navigate_tree() ───────────────────────────────────

#[tokio::test]
async fn navigate_tree_to_same_leaf_is_noop() {
    let faux = FauxProvider::new();
    let h = make_harness(make_session(), Arc::new(faux));
    let a = h
        .shared
        .session
        .append_message(AgentMessage::user_text("a"))
        .await
        .unwrap();
    let res = h
        .navigate_tree(&a, NavigateTreeOptions::default())
        .await
        .unwrap();
    assert!(!res.cancelled);
    assert!(res.summary_entry.is_none());
    assert!(res.editor_text.is_none());
}

#[tokio::test]
async fn navigate_tree_missing_target_errors() {
    let faux = FauxProvider::new();
    let h = make_harness(make_session(), Arc::new(faux));
    h.shared
        .session
        .append_message(AgentMessage::user_text("a"))
        .await
        .unwrap();
    let err = h
        .navigate_tree("missing", NavigateTreeOptions::default())
        .await
        .unwrap_err();
    assert_eq!(err.code, AgentHarnessErrorCode::InvalidArgument);
}

#[tokio::test]
async fn navigate_tree_to_user_target_rewinds_and_returns_editor_text() {
    // Tree: a → b → c. Navigate to b (a user message) → leaf becomes b's parent (a)
    // and editor_text is b's text. No summarize → no branch_summary entry.
    let faux = FauxProvider::new();
    let h = make_harness(make_session(), Arc::new(faux));
    let s = &h.shared.session;
    let a = s
        .append_message(AgentMessage::user_text("a"))
        .await
        .unwrap();
    let b = s
        .append_message(AgentMessage::user_text("b text"))
        .await
        .unwrap();
    let _c = s
        .append_message(AgentMessage::user_text("c"))
        .await
        .unwrap();

    let res = h
        .navigate_tree(&b, NavigateTreeOptions::default())
        .await
        .unwrap();
    assert!(!res.cancelled);
    assert_eq!(res.editor_text.as_deref(), Some("b text"));
    assert_eq!(s.get_leaf_id().await.unwrap(), Some(a));
}

#[tokio::test]
async fn navigate_tree_with_summarize_creates_branch_summary_and_appears_in_context() {
    // Tree: a → b → c (old leaf = c). Fork to a non-user target so the new leaf is
    // the target itself and the branch summary lands on that branch. Then assert the
    // summary message appears in the new context.
    //
    // Use an assistant message as the target (non-user → new leaf = target).
    let faux = FauxProvider::new();
    faux.push_text("## Goal\nBranch exploration summary.");
    let h = make_harness(make_session(), Arc::new(faux));
    let s = &h.shared.session;

    let root = s
        .append_message(AgentMessage::user_text("root"))
        .await
        .unwrap();
    // Build a diverged branch off root: r1, r2 (these get summarized).
    let _r1 = s
        .append_message(AgentMessage::user_text("r1"))
        .await
        .unwrap();
    let _r2 = s
        .append_message(AgentMessage::user_text("r2"))
        .await
        .unwrap();

    let res = h
        .navigate_tree(
            &root,
            NavigateTreeOptions {
                summarize: true,
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert!(!res.cancelled);
    let summary_entry = res
        .summary_entry
        .expect("a branch_summary entry was created");
    match &summary_entry.kind {
        EntryKind::BranchSummary { summary, .. } => {
            assert!(summary.contains("## Goal\nBranch exploration summary."));
        }
        _ => panic!("expected branch_summary entry"),
    }

    // A branch_summary entry exists in the session.
    let branch_summaries: Vec<_> = entries_of(&h)
        .await
        .into_iter()
        .filter(|e| matches!(e.kind, EntryKind::BranchSummary { .. }))
        .collect();
    assert_eq!(branch_summaries.len(), 1);

    // The new context (root → branch_summary) shows the branch-summary message.
    let ctx = s.build_context().await.unwrap();
    assert!(
        ctx.messages
            .iter()
            .any(|m| matches!(m, AgentMessage::BranchSummary(_))),
        "the branch summary message appears in the new context"
    );
}

#[tokio::test]
async fn navigate_tree_hook_can_cancel() {
    let faux = FauxProvider::new();
    let h = make_harness(make_session(), Arc::new(faux));
    let s = &h.shared.session;
    let a = s
        .append_message(AgentMessage::user_text("a"))
        .await
        .unwrap();
    let b = s
        .append_message(AgentMessage::user_text("b"))
        .await
        .unwrap();

    h.on(
        HookType::SessionBeforeTree,
        Arc::new(|_event| {
            Box::pin(async {
                Ok(Some(HarnessEventResult::SessionBeforeTree(
                    SessionBeforeTreeResult {
                        cancel: Some(true),
                        ..Default::default()
                    },
                )))
            })
        }),
    )
    .await;

    let res = h
        .navigate_tree(&a, NavigateTreeOptions::default())
        .await
        .unwrap();
    assert!(res.cancelled);
    // Leaf unchanged (still b).
    assert_eq!(s.get_leaf_id().await.unwrap(), Some(b));
    assert_eq!(h.phase().await, AgentHarnessPhase::Idle);
}
