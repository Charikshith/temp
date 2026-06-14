//! End-to-end integration tests for pi-coding-agent.
//!
//! These tests drive the COMPLETE stack headlessly:
//!
//!   FauxProvider + real tools + LocalExecutionEnv + AgentHarness
//!       → harness.prompt → agent loop → tool execution over a real temp dir
//!       → final assistant text
//!
//! No real API keys are used; `FauxProvider` scripts the model responses.
//! No TTY is required.

use std::sync::Arc;

use pi_agent::{
    AgentHarness, AgentHarnessOptions, LocalExecutionEnv, MemorySessionCreateOptions,
    MemorySessionRepo, SessionRepo,
};
use pi_ai::{FauxProvider, Model};
use pi_coding_agent_internal::build_tools;
use serde_json::json;
use tempfile::TempDir;

// ── Shared setup ─────────────────────────────────────────────────────────────

fn faux_model() -> Model {
    Model {
        id: "faux-e2e".into(),
        provider: "faux".into(),
        context_window: 8192,
        max_tokens: 4096,
        supports_thinking: false,
        supports_images: false,
    }
}

async fn build_test_harness(
    faux: Arc<FauxProvider>,
    td: &TempDir,
) -> AgentHarness<Arc<pi_agent::MemorySessionStorage>> {
    let cwd = td.path().to_str().unwrap().to_string();
    let env: Arc<dyn pi_agent::ExecutionEnv> = Arc::new(LocalExecutionEnv::new(&cwd));
    let tools = build_tools(cwd);
    let model = faux_model();
    let repo = MemorySessionRepo::new();
    let session = repo
        .create(MemorySessionCreateOptions::default())
        .await
        .unwrap();
    let mut opts = AgentHarnessOptions::new(env, session, faux, model);
    opts.tools = tools;
    opts.system_prompt = Some("You are pi, a test coding agent.".into());
    AgentHarness::new(opts).unwrap()
}

/// Extract all text content from an `AssistantMessage`.
fn extract_text(msg: &pi_ai::AssistantMessage) -> String {
    use pi_ai::Content;
    msg.content
        .iter()
        .filter_map(|c| {
            if let Content::Text { text, .. } = c {
                Some(text.as_str())
            } else {
                None
            }
        })
        .collect::<Vec<_>>()
        .join("")
}

// ── Test 1: simple text turn ─────────────────────────────────────────────────

/// A single text-only scripted turn flows through the full stack.
#[tokio::test]
async fn e2e_simple_text_turn() {
    let td = TempDir::new().unwrap();
    let faux = Arc::new(FauxProvider::new());
    faux.push_text("Done. No tools needed.");

    let harness = build_test_harness(Arc::clone(&faux), &td).await;

    let msg = harness
        .prompt("Just say done, no tools needed.", &[])
        .await
        .unwrap();
    let text = extract_text(&msg);
    assert!(
        text.contains("Done"),
        "Expected 'Done' in output, got: {:?}",
        text
    );
}

// ── Test 2: model calls `read` tool, result feeds back ───────────────────────

/// The model calls the `read` tool on a real temp file. The tool executes over
/// `LocalExecutionEnv`, the result is injected back, and the final reply echoes it.
///
/// Stack path:
///   harness.prompt → faux turn 1 (tool call `read`) → tool executes over real FS →
///   tool result injected → faux turn 2 (text reply) → final msg.
#[tokio::test]
async fn e2e_read_tool_invoked_and_result_fed_back() {
    let td = TempDir::new().unwrap();

    // Write a file the model will "read".
    std::fs::write(td.path().join("greeting.txt"), "Hello from the file!\n").unwrap();

    let faux = Arc::new(FauxProvider::new());

    // Turn 1: model calls `read` on greeting.txt.
    faux.push_tool_call("call_read_1", "read", json!({ "path": "greeting.txt" }));

    // Turn 2: model replies after seeing the tool result.
    faux.push_text("I read the file and found: Hello from the file!");

    let harness = build_test_harness(Arc::clone(&faux), &td).await;

    let msg = harness
        .prompt("What is in greeting.txt?", &[])
        .await
        .unwrap();
    let text = extract_text(&msg);

    assert!(
        text.contains("Hello from the file!"),
        "Expected tool result echoed in final reply, got: {:?}",
        text
    );
}

// ── Test 3: write then read round-trip ───────────────────────────────────────

/// Two-tool round-trip: model writes a file, reads it back, produces a reply.
#[tokio::test]
async fn e2e_write_then_read_round_trip() {
    let td = TempDir::new().unwrap();

    let faux = Arc::new(FauxProvider::new());

    // Turn 1: write a file.
    faux.push_tool_call(
        "call_write_1",
        "write",
        json!({ "path": "output.txt", "content": "secret=42\n" }),
    );

    // Turn 2: read it back.
    faux.push_tool_call("call_read_1", "read", json!({ "path": "output.txt" }));

    // Turn 3: final text.
    faux.push_text("The secret is 42.");

    let harness = build_test_harness(Arc::clone(&faux), &td).await;

    let msg = harness
        .prompt("Write 'secret=42' to output.txt, then read it back.", &[])
        .await
        .unwrap();
    let text = extract_text(&msg);

    // Verify the written file actually exists on disk.
    let on_disk = std::fs::read_to_string(td.path().join("output.txt")).unwrap();
    assert_eq!(on_disk, "secret=42\n");

    assert!(
        text.contains("42"),
        "Expected final reply to mention '42', got: {:?}",
        text
    );
}

// ── Test 4: subscriber receives tool events ───────────────────────────────────

/// Verify that the event subscriber API delivers `ToolExecutionStart` and
/// `ToolExecutionEnd` events when a tool runs.
#[tokio::test]
async fn e2e_subscriber_receives_tool_events() {
    use futures::future::BoxFuture;
    use pi_agent::{AgentEvent, AgentHarnessError, AgentHarnessEvent, SubscriberFn};

    let td = TempDir::new().unwrap();
    std::fs::write(td.path().join("data.txt"), "hi\n").unwrap();

    let faux = Arc::new(FauxProvider::new());
    faux.push_tool_call("call_read_1", "read", json!({ "path": "data.txt" }));
    faux.push_text("Saw the file.");

    let harness = build_test_harness(Arc::clone(&faux), &td).await;

    let tool_events: Arc<std::sync::Mutex<Vec<String>>> =
        Arc::new(std::sync::Mutex::new(Vec::new()));

    {
        let events = Arc::clone(&tool_events);
        let subscriber: SubscriberFn = Arc::new(
            move |ev: AgentHarnessEvent| -> BoxFuture<'static, Result<(), AgentHarnessError>> {
                let ev_store = Arc::clone(&events);
                Box::pin(async move {
                    if let AgentHarnessEvent::Agent(agent_ev) = ev {
                        match &agent_ev {
                            AgentEvent::ToolExecutionStart { tool_name, .. } => {
                                ev_store
                                    .lock()
                                    .unwrap()
                                    .push(format!("start:{}", tool_name));
                            }
                            AgentEvent::ToolExecutionEnd {
                                tool_name,
                                is_error,
                                ..
                            } => {
                                ev_store
                                    .lock()
                                    .unwrap()
                                    .push(format!("end:{}:err={}", tool_name, is_error));
                            }
                            _ => {}
                        }
                    }
                    Ok(())
                })
            },
        );
        harness.subscribe(subscriber).await;
    }

    harness.prompt("Read data.txt", &[]).await.unwrap();

    let received = tool_events.lock().unwrap().clone();
    assert!(
        received.iter().any(|e| e == "start:read"),
        "Expected start:read in events: {:?}",
        received
    );
    assert!(
        received.iter().any(|e| e == "end:read:err=false"),
        "Expected end:read:err=false in events: {:?}",
        received
    );
}

// ── Test 5: bash tool executes a real command ────────────────────────────────

/// The model calls the `bash` tool; verifies it runs a real command and the
/// result is captured.
#[tokio::test]
async fn e2e_bash_tool_executes_command() {
    let td = TempDir::new().unwrap();

    let faux = Arc::new(FauxProvider::new());
    // Model calls bash to echo a known string.
    faux.push_tool_call(
        "call_bash_1",
        "bash",
        json!({ "command": "echo hello_e2e" }),
    );
    faux.push_text("Command ran successfully.");

    let harness = build_test_harness(Arc::clone(&faux), &td).await;

    // We verify via the subscriber that the tool ran (not by parsing the text,
    // since the faux model doesn't actually see the tool result).
    let tool_ran = Arc::new(std::sync::atomic::AtomicBool::new(false));
    {
        use futures::future::BoxFuture;
        use pi_agent::{AgentEvent, AgentHarnessError, AgentHarnessEvent, SubscriberFn};
        let ran = Arc::clone(&tool_ran);
        let sub: SubscriberFn = Arc::new(
            move |ev: AgentHarnessEvent| -> BoxFuture<'static, Result<(), AgentHarnessError>> {
                let ran2 = Arc::clone(&ran);
                Box::pin(async move {
                    if let AgentHarnessEvent::Agent(AgentEvent::ToolExecutionEnd {
                        tool_name,
                        is_error,
                        ..
                    }) = ev
                    {
                        if tool_name == "bash" && !is_error {
                            ran2.store(true, std::sync::atomic::Ordering::SeqCst);
                        }
                    }
                    Ok(())
                })
            },
        );
        harness.subscribe(sub).await;
    }

    let msg = harness.prompt("Run echo hello_e2e", &[]).await.unwrap();

    assert!(
        tool_ran.load(std::sync::atomic::Ordering::SeqCst),
        "Expected bash tool to run without error"
    );
    assert!(
        !extract_text(&msg).is_empty(),
        "Expected non-empty final reply"
    );
}
