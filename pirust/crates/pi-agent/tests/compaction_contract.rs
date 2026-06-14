//! Integration contract test for the Phase 8 B/C context-management layer.
//!
//! Drives real turns through the harness, then:
//!   1. `compact()` over the accumulated transcript, and asserts a NEW harness
//!      resuming the SAME session sees the compaction summary at the window start
//!      followed by the kept tail.
//!   2. `navigate_tree()` with `summarize: true` to an earlier entry, asserting a
//!      branch_summary entry is created and the branch-summary message appears in
//!      the new context.

use std::sync::Arc;

use pi_ai::{FauxProvider, LlmProvider, Model};

use pi_agent::{
    AgentHarness, AgentHarnessOptions, AgentMessage, ExecutionEnv, LocalExecutionEnv,
    MemorySessionStorage, NavigateTreeOptions, Session,
};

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

fn make_harness(
    storage: Arc<MemorySessionStorage>,
    provider: Arc<dyn LlmProvider>,
) -> AgentHarness<Arc<MemorySessionStorage>> {
    let env: Arc<dyn ExecutionEnv> = Arc::new(LocalExecutionEnv::new("."));
    let session = Session::new(storage);
    let opts = AgentHarnessOptions::new(env, session, provider, model());
    AgentHarness::new(opts).unwrap()
}

#[tokio::test]
async fn compact_then_resume_shows_summary_and_kept_tail() {
    let storage = Arc::new(MemorySessionStorage::new(None, None).unwrap());

    // Two real prompt turns to build a transcript.
    let faux = FauxProvider::new();
    faux.push_text("first reply");
    faux.push_text("second reply");
    // The compaction summarization request (third faux turn).
    faux.push_text("## Goal\nThe compacted summary of the session.");
    let harness = make_harness(Arc::clone(&storage), Arc::new(faux));

    harness.prompt("first question", &[]).await.unwrap();
    harness.prompt("second question", &[]).await.unwrap();

    // Compact the accumulated branch.
    let result = harness.compact(None).await.unwrap();
    assert!(result
        .summary
        .starts_with("## Goal\nThe compacted summary of the session."));

    // Resume: a NEW harness/session over the SAME storage sees the compaction
    // summary at the window start, then the kept tail.
    let resume_session = Session::new(Arc::clone(&storage));
    let ctx = resume_session.build_context().await.unwrap();
    assert!(
        matches!(ctx.messages[0], AgentMessage::CompactionSummary(_)),
        "resumed context begins with the compaction summary"
    );
    let cs = match &ctx.messages[0] {
        AgentMessage::CompactionSummary(cs) => cs,
        _ => unreachable!(),
    };
    assert!(cs
        .summary
        .starts_with("## Goal\nThe compacted summary of the session."));

    // The kept tail still carries the original turns' messages (4 messages: 2 user,
    // 2 assistant — default keepRecentTokens is large, so nothing is dropped).
    assert_eq!(
        ctx.messages.len(),
        5,
        "compaction summary + the 4 kept turn messages"
    );
}

#[tokio::test]
async fn navigate_tree_with_summarize_creates_branch_summary_in_new_context() {
    let storage = Arc::new(MemorySessionStorage::new(None, None).unwrap());

    let faux = FauxProvider::new();
    faux.push_text("explored reply");
    // The branch-summary generation request.
    faux.push_text("## Goal\nExplored an alternative approach.");
    let harness = make_harness(Arc::clone(&storage), Arc::new(faux));

    // Seed a root the branch will return to, plus a diverged branch to summarize.
    let session = Session::new(Arc::clone(&storage));
    let root = session
        .append_message(AgentMessage::user_text("root question"))
        .await
        .unwrap();
    // Run a turn on top of root, producing the branch we'll later summarize.
    harness.prompt("explore this", &[]).await.unwrap();

    // Navigate back to root with summarization.
    let res = harness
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
    assert!(
        res.summary_entry.is_some(),
        "a branch_summary entry was created"
    );

    // The new context (root → branch_summary) shows the branch-summary message.
    let ctx = Session::new(Arc::clone(&storage))
        .build_context()
        .await
        .unwrap();
    let branch_summary = ctx
        .messages
        .iter()
        .find_map(|m| match m {
            AgentMessage::BranchSummary(bs) => Some(bs),
            _ => None,
        })
        .expect("branch summary message appears in the new context");
    assert!(branch_summary
        .summary
        .contains("## Goal\nExplored an alternative approach."));
}
