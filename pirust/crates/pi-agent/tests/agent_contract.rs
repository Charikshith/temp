//! Integration tests: drive the `Agent` actor through its public handle API.
//! All runs use the scripted `FauxProvider` — no network, no API keys.

use std::sync::Arc;

use pi_agent::types::AgentEvent;
use pi_agent::{Agent, AgentMessage, AgentOptions};
use pi_ai::{Content, FauxProvider, LlmProvider, Model};
use serde_json::json;
use tokio::sync::broadcast;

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

/// Collect every broadcast event until `AgentEnd` (or the channel lags/closes).
async fn collect_until_agent_end(mut rx: broadcast::Receiver<AgentEvent>) -> Vec<AgentEvent> {
    let mut events = Vec::new();
    while let Ok(ev) = rx.recv().await {
        let is_end = matches!(ev, AgentEvent::AgentEnd { .. });
        events.push(ev);
        if is_end {
            break;
        }
    }
    events
}

#[tokio::test]
async fn basic_prompt_appends_user_and_assistant() {
    let faux = FauxProvider::new();
    faux.push_text("hi there");
    let provider: Arc<dyn LlmProvider> = Arc::new(faux);

    let agent = Agent::spawn(AgentOptions::new(provider, model()));
    agent.prompt("hello").await;
    agent.wait_for_idle().await;

    let state = agent.state().await;
    assert_eq!(state.messages.len(), 2, "user + assistant");
    assert!(matches!(state.messages[0], AgentMessage::User(_)));
    assert!(matches!(state.messages[1], AgentMessage::Assistant(_)));
    assert!(!state.is_streaming, "not streaming after idle");
    assert!(state.streaming_message.is_none());
    assert!(state.pending_tool_calls.is_empty());
}

#[tokio::test]
async fn subscribe_sees_lifecycle_bookends_and_message_end() {
    let faux = FauxProvider::new();
    faux.push_text("done");
    let provider: Arc<dyn LlmProvider> = Arc::new(faux);

    let agent = Agent::spawn(AgentOptions::new(provider, model()));
    let rx = agent.subscribe();

    agent.prompt("go").await;
    let events = collect_until_agent_end(rx).await;
    agent.wait_for_idle().await;

    assert_eq!(events.first(), Some(&AgentEvent::AgentStart));
    assert!(matches!(events.last(), Some(AgentEvent::AgentEnd { .. })));
    assert!(events
        .iter()
        .any(|e| matches!(e, AgentEvent::MessageEnd { .. })));
}

#[tokio::test]
async fn steer_message_injected_before_post_tool_turn() {
    // First turn is a tool call; the loop runs a second turn afterwards. To make
    // the timing deterministic, the tool blocks until the test releases it: we
    // wait until the tool has STARTED (so the pre-loop steering poll has already
    // returned empty), then steer, then release the tool. The post-turn steering
    // poll then injects the steered message AFTER the tool result.
    let faux = FauxProvider::new();
    faux.push_tool_call("c1", "gate", json!({}));
    faux.push_text("after tool");
    let provider: Arc<dyn LlmProvider> = Arc::new(faux);

    let (started_tx, started_rx) = tokio::sync::oneshot::channel::<()>();
    let (release_tx, release_rx) = tokio::sync::oneshot::channel::<()>();

    let mut options = AgentOptions::new(provider, model());
    options.tools = vec![Arc::new(GateTool::new(started_tx, release_rx))];
    let agent = Agent::spawn(options);

    agent.prompt("please run the tool").await;
    // Wait until the tool is mid-execution (pre-loop steering poll has fired).
    started_rx.await.unwrap();
    agent.steer(AgentMessage::user_text("steer me")).await;
    // Now let the tool finish; the post-turn steering poll picks up our message.
    release_tx.send(()).unwrap();
    agent.wait_for_idle().await;

    let state = agent.state().await;
    // user, assistant(tool call), toolResult, steer(user), assistant(after tool)
    let steer_idx = state.messages.iter().position(
        |m| matches!(m, AgentMessage::User(u) if u.content == vec![Content::text("steer me")]),
    );
    assert!(steer_idx.is_some(), "steered message should be present");
    let idx = steer_idx.unwrap();
    // It must come AFTER the tool result and BEFORE the final assistant turn.
    assert!(
        matches!(state.messages[idx - 1], AgentMessage::ToolResult(_)),
        "steered message should follow the tool result"
    );
    assert!(matches!(
        state.messages[idx + 1],
        AgentMessage::Assistant(_)
    ));
}

#[tokio::test]
async fn follow_up_triggers_second_turn() {
    let faux = FauxProvider::new();
    faux.push_text("first");
    faux.push_text("second");
    let provider: Arc<dyn LlmProvider> = Arc::new(faux);

    let agent = Agent::spawn(AgentOptions::new(provider, model()));

    agent.prompt("go").await;
    agent.follow_up(AgentMessage::user_text("follow up")).await;
    agent.wait_for_idle().await;

    let state = agent.state().await;
    // user, assistant(first), follow-up(user), assistant(second)
    assert_eq!(state.messages.len(), 4);
    assert!(matches!(state.messages[2], AgentMessage::User(_)));
    assert!(matches!(state.messages[3], AgentMessage::Assistant(_)));
}

#[tokio::test]
async fn abort_ends_run_and_resolves_idle() {
    // The run blocks in the gated tool; we abort while it is provably in-flight.
    // The loop honors cancellation after the tool batch (matching Phase 3), so it
    // stops without running the queued follow-up turns.
    let faux = FauxProvider::new();
    faux.push_tool_call("c1", "gate", json!({}));
    faux.push_text("would continue");
    faux.push_text("and again");
    let provider: Arc<dyn LlmProvider> = Arc::new(faux);

    let (started_tx, started_rx) = tokio::sync::oneshot::channel::<()>();
    let (release_tx, release_rx) = tokio::sync::oneshot::channel::<()>();

    let mut options = AgentOptions::new(provider, model());
    options.tools = vec![Arc::new(GateTool::new(started_tx, release_rx))];
    let agent = Agent::spawn(options);

    agent.prompt("go").await;
    started_rx.await.unwrap();
    agent.abort().await;
    // Release the tool so the (now cancelled) loop can wind down.
    release_tx.send(()).unwrap();
    // Must resolve even though the run was aborted mid-flight.
    agent.wait_for_idle().await;

    let state = agent.state().await;
    assert!(!state.is_streaming, "not streaming after abort");
    assert!(state.pending_tool_calls.is_empty());
    // The two queued follow-up text turns must NOT have run.
    assert!(
        !state
            .messages
            .iter()
            .any(|m| matches!(m, AgentMessage::Assistant(a) if a.content == vec![Content::text("would continue")])),
        "aborted run must not run the follow-up turn"
    );
}

#[tokio::test]
async fn wait_for_idle_resolves_immediately_when_no_run() {
    let faux = FauxProvider::new();
    let provider: Arc<dyn LlmProvider> = Arc::new(faux);
    let agent = Agent::spawn(AgentOptions::new(provider, model()));
    // No run started; should return immediately.
    agent.wait_for_idle().await;
    let state = agent.state().await;
    assert!(state.messages.is_empty());
}

#[tokio::test]
async fn second_prompt_while_active_is_ignored_without_corruption() {
    // The first run blocks inside the gated tool, so the run is provably ACTIVE
    // when the second prompt arrives — guaranteeing it hits the "busy" path.
    let faux = FauxProvider::new();
    faux.push_tool_call("c1", "gate", json!({}));
    faux.push_text("done");
    let provider: Arc<dyn LlmProvider> = Arc::new(faux);

    let (started_tx, started_rx) = tokio::sync::oneshot::channel::<()>();
    let (release_tx, release_rx) = tokio::sync::oneshot::channel::<()>();

    let mut options = AgentOptions::new(provider, model());
    options.tools = vec![Arc::new(GateTool::new(started_tx, release_rx))];
    let agent = Agent::spawn(options);

    agent.prompt("first").await;
    // The run is now active and blocked in the tool.
    started_rx.await.unwrap();
    // This second prompt must be ignored (a run is active) — no corruption/panic.
    agent
        .prompt_messages(vec![AgentMessage::user_text("second")])
        .await;
    // Release the tool so the first run can finish.
    release_tx.send(()).unwrap();
    agent.wait_for_idle().await;

    let state = agent.state().await;
    // The transcript should reflect exactly the first run: user, assistant(tool),
    // toolResult, assistant(done). The "second" prompt must not appear.
    assert!(
        !state.messages.iter().any(
            |m| matches!(m, AgentMessage::User(u) if u.content == vec![Content::text("second")])
        ),
        "ignored prompt must not appear in transcript"
    );
    assert!(!state.is_streaming);
}

#[tokio::test]
async fn reset_clears_transcript_when_idle() {
    let faux = FauxProvider::new();
    faux.push_text("hi");
    let provider: Arc<dyn LlmProvider> = Arc::new(faux);
    let agent = Agent::spawn(AgentOptions::new(provider, model()));

    agent.prompt("hello").await;
    agent.wait_for_idle().await;
    assert_eq!(agent.state().await.messages.len(), 2);

    agent.reset().await;
    let state = agent.state().await;
    assert!(state.messages.is_empty());
    assert!(state.error_message.is_none());
}

#[tokio::test]
async fn continue_after_assistant_drains_steering_queue() {
    // First run completes with a plain assistant turn. Then we queue a steering
    // message and `continue_()`. Because the last message is an assistant message,
    // continue drains the steering queue (with skip-initial-poll so the message is
    // injected as the run's prompt, not double-polled) and runs a fresh turn.
    let faux = FauxProvider::new();
    faux.push_text("first answer");
    faux.push_text("after steering");
    let provider: Arc<dyn LlmProvider> = Arc::new(faux);

    let agent = Agent::spawn(AgentOptions::new(provider, model()));
    agent.prompt("hello").await;
    agent.wait_for_idle().await;
    assert_eq!(agent.state().await.messages.len(), 2, "user + assistant");

    agent.steer(AgentMessage::user_text("steer continue")).await;
    agent.continue_().await;
    agent.wait_for_idle().await;

    let state = agent.state().await;
    // user, assistant(first), steer(user), assistant(after steering)
    assert_eq!(state.messages.len(), 4);
    let steer_idx = state.messages.iter().position(
        |m| matches!(m, AgentMessage::User(u) if u.content == vec![Content::text("steer continue")]),
    );
    assert_eq!(steer_idx, Some(2), "steered message injected at index 2");
    assert!(
        matches!(state.messages[3], AgentMessage::Assistant(_)),
        "a new assistant turn ran after the steered message"
    );
}

#[tokio::test]
async fn continue_after_assistant_drains_follow_up_when_steering_empty() {
    // First run completes. Steering queue is empty, but a follow-up is queued.
    // continue_() falls through to draining the follow-up queue and runs a turn.
    let faux = FauxProvider::new();
    faux.push_text("first answer");
    faux.push_text("after follow up");
    let provider: Arc<dyn LlmProvider> = Arc::new(faux);

    let agent = Agent::spawn(AgentOptions::new(provider, model()));
    agent.prompt("hello").await;
    agent.wait_for_idle().await;

    agent
        .follow_up(AgentMessage::user_text("follow continue"))
        .await;
    agent.continue_().await;
    agent.wait_for_idle().await;

    let state = agent.state().await;
    // user, assistant(first), follow-up(user), assistant(after follow up)
    assert_eq!(state.messages.len(), 4);
    let follow_idx = state.messages.iter().position(
        |m| matches!(m, AgentMessage::User(u) if u.content == vec![Content::text("follow continue")]),
    );
    assert_eq!(follow_idx, Some(2), "follow-up message injected at index 2");
    assert!(matches!(state.messages[3], AgentMessage::Assistant(_)));
}

#[tokio::test]
async fn continue_after_assistant_with_both_queues_empty_is_noop() {
    // Per agent.ts, continue from an assistant message with nothing queued throws
    // "Cannot continue from message role: assistant". The actor can't throw, so it
    // is a no-op: no new run, no transcript change, no panic/corruption.
    let faux = FauxProvider::new();
    faux.push_text("only answer");
    // Deliberately NO second turn queued: if continue wrongly started a run it
    // would hit the empty faux queue and append an error assistant message.
    let provider: Arc<dyn LlmProvider> = Arc::new(faux);

    let agent = Agent::spawn(AgentOptions::new(provider, model()));
    agent.prompt("hello").await;
    agent.wait_for_idle().await;
    let before = agent.state().await.messages.len();
    assert_eq!(before, 2);

    agent.continue_().await;
    agent.wait_for_idle().await;

    let state = agent.state().await;
    assert_eq!(
        state.messages.len(),
        before,
        "no-op continue must not change the transcript"
    );
    assert!(!state.is_streaming);
    assert!(state.error_message.is_none());
}

#[tokio::test]
async fn set_model_and_set_system_prompt_round_trip() {
    let faux = FauxProvider::new();
    let provider: Arc<dyn LlmProvider> = Arc::new(faux);
    let agent = Agent::spawn(AgentOptions::new(provider, model()));

    // Sanity: starts at the original model/prompt.
    let initial = agent.state().await;
    assert_eq!(initial.model.id, "faux-1");
    assert_eq!(initial.system_prompt, "");

    let new_model = Model {
        id: "faux-2".into(),
        provider: "faux".into(),
        context_window: 16_384,
        max_tokens: 8192,
        supports_thinking: true,
        supports_images: false,
    };
    agent.set_model(new_model.clone()).await;
    agent.set_system_prompt("you are a test agent").await;

    let state = agent.state().await;
    assert_eq!(state.model, new_model);
    assert_eq!(state.system_prompt, "you are a test agent");
}

#[tokio::test]
async fn clear_all_queues_empties_steering_and_follow_up() {
    // Queue several steering + follow-up messages, clear them, then continue from
    // an assistant message. With both queues empty, continue is a no-op (no new
    // turn) — proving the queues were actually cleared.
    let faux = FauxProvider::new();
    faux.push_text("answer");
    // No further turns queued: a spurious run would hit the empty faux queue.
    let provider: Arc<dyn LlmProvider> = Arc::new(faux);

    let agent = Agent::spawn(AgentOptions::new(provider, model()));
    agent.prompt("hello").await;
    agent.wait_for_idle().await;

    agent.steer(AgentMessage::user_text("s1")).await;
    agent.steer(AgentMessage::user_text("s2")).await;
    agent.follow_up(AgentMessage::user_text("f1")).await;
    agent.follow_up(AgentMessage::user_text("f2")).await;

    agent.clear_all_queues().await;

    // continue from the assistant message: both queues are empty → no-op.
    let before = agent.state().await.messages.len();
    agent.continue_().await;
    agent.wait_for_idle().await;

    let state = agent.state().await;
    assert_eq!(
        state.messages.len(),
        before,
        "queues were cleared, so continue is a no-op"
    );
    // None of the queued messages should ever appear in the transcript.
    for txt in ["s1", "s2", "f1", "f2"] {
        assert!(
            !state.messages.iter().any(
                |m| matches!(m, AgentMessage::User(u) if u.content == vec![Content::text(txt)])
            ),
            "cleared queue message {txt} must not appear"
        );
    }
}

// --- Test tools ---

use async_trait::async_trait;
use pi_agent::types::{AgentToolResult, AgentToolUpdateCallback, ToolError};
use pi_agent::AgentTool;
use pi_ai::ToolSchema;
use std::sync::Mutex;
use tokio::sync::oneshot;
use tokio_util::sync::CancellationToken;

/// A tool that signals when it starts, then blocks until released. Used to make
/// steering timing deterministic in tests.
struct GateTool {
    started: Mutex<Option<oneshot::Sender<()>>>,
    release: Mutex<Option<oneshot::Receiver<()>>>,
}

impl GateTool {
    fn new(started: oneshot::Sender<()>, release: oneshot::Receiver<()>) -> Self {
        GateTool {
            started: Mutex::new(Some(started)),
            release: Mutex::new(Some(release)),
        }
    }
}

#[async_trait]
impl AgentTool for GateTool {
    fn name(&self) -> &str {
        "gate"
    }
    fn schema(&self) -> ToolSchema {
        ToolSchema {
            name: "gate".into(),
            description: "gated tool for deterministic tests".into(),
            parameters: json!({ "type": "object" }),
        }
    }
    async fn execute(
        &self,
        _id: &str,
        _args: serde_json::Value,
        _cancel: CancellationToken,
        _on_update: &AgentToolUpdateCallback,
    ) -> Result<AgentToolResult, ToolError> {
        if let Some(tx) = self.started.lock().unwrap().take() {
            let _ = tx.send(());
        }
        // Take the receiver OUT of the mutex before awaiting (a std Mutex guard
        // is not Send and must not be held across an await point).
        let release = self.release.lock().unwrap().take();
        if let Some(rx) = release {
            let _ = rx.await;
        }
        Ok(AgentToolResult {
            content: vec![Content::text("gate done")],
            details: serde_json::Value::Null,
            terminate: false,
        })
    }
}
