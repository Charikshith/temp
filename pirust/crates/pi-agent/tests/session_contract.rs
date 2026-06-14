//! Integration test: exercises the full public session API end-to-end with the
//! JSONL backend in a temp dir — create, append, build context, fork `at`, persist.
use pi_agent::{
    AgentMessage, EntryKind, ForkPosition, JsonlSessionCreateOptions, JsonlSessionListOptions,
    JsonlSessionRepo, SessionForkOptions, SessionRepo,
};
use pi_ai::AssistantMessage;

#[tokio::test]
async fn jsonl_session_create_append_context_fork_persist() {
    let dir = tempfile::tempdir().unwrap();
    let repo = JsonlSessionRepo::new(dir.path());

    // ── create a session and append a few messages + a model change ──────────
    let session = repo
        .create(JsonlSessionCreateOptions {
            cwd: "/work/example".to_string(),
            id: Some("main".to_string()),
            parent_session_path: None,
        })
        .await
        .expect("create session");

    session
        .append_model_change("anthropic".to_string(), "claude-3-5-sonnet".to_string())
        .await
        .unwrap();
    let u1 = session
        .append_message(AgentMessage::user_text("first question"))
        .await
        .unwrap();
    session
        .append_message(AgentMessage::Assistant(AssistantMessage::text(
            "first answer",
        )))
        .await
        .unwrap();
    let u2 = session
        .append_message(AgentMessage::user_text("second question"))
        .await
        .unwrap();
    session
        .append_message(AgentMessage::Assistant(AssistantMessage::text(
            "second answer",
        )))
        .await
        .unwrap();

    // ── build context: model reduced, messages in order ─────────────────────
    let ctx = session.build_context().await.unwrap();
    let model = ctx.model.expect("model present");
    assert_eq!(model.provider, "anthropic");
    assert_eq!(model.model_id, "claude-3-5-sonnet");
    assert_eq!(ctx.messages.len(), 4);

    let source_meta = session.get_metadata().await;

    // ── fork `at` an earlier user entry (u2): fork branch is the path up to u2 ─
    let forked = repo
        .fork(
            source_meta.clone(),
            JsonlSessionCreateOptions {
                cwd: "/work/example".to_string(),
                id: Some("forked".to_string()),
                parent_session_path: None,
            },
            SessionForkOptions {
                entry_id: Some(u2.clone()),
                position: ForkPosition::At,
                id: None,
            },
        )
        .await
        .expect("fork at u2");

    let branch = forked.get_branch(None).await.unwrap();
    // model_change, u1, a1, u2  → 4 entries, ending at u2.
    assert_eq!(branch.len(), 4);
    assert_eq!(branch.last().unwrap().base.id, u2);
    // first entry is the model_change
    assert!(matches!(branch[0].kind, EntryKind::ModelChange { .. }));
    // u1 is present in the forked branch
    assert!(branch.iter().any(|e| e.base.id == u1));

    // forked context truncated to 3 messages (u1, a1, u2 — a2 dropped).
    let fctx = forked.build_context().await.unwrap();
    assert_eq!(fctx.messages.len(), 3);

    // ── original is untouched (still 5 entries on its branch) ────────────────
    let original_branch = session.get_branch(None).await.unwrap();
    assert_eq!(original_branch.len(), 5);

    // ── reopen the forked session from disk and verify persistence ───────────
    let forked_meta = forked.get_metadata().await;
    assert_eq!(forked_meta.parent_session_path, Some(source_meta.path));
    let reopened = repo.open(forked_meta).await.expect("reopen forked");
    let reopened_branch = reopened.get_branch(None).await.unwrap();
    assert_eq!(reopened_branch.len(), 4);
    assert_eq!(reopened_branch.last().unwrap().base.id, u2);

    // ── list enumerates both sessions under the cwd ──────────────────────────
    let listed = repo
        .list(JsonlSessionListOptions {
            cwd: Some("/work/example".to_string()),
        })
        .await
        .unwrap();
    assert_eq!(listed.len(), 2);
}
