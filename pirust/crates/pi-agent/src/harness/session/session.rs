//! `Session<S>` wrapper + `build_session_context`.
//! Faithfully ports `Session` and `buildSessionContext` from `session.ts`.

use crate::messages::{
    create_branch_summary_message, create_compaction_summary_message, create_custom_message,
    MessageContent,
};
use crate::types::AgentMessage;

use super::entry::{
    now_timestamp, EntryBase, EntryKind, ModelRef, SessionContext, SessionEntry, SessionError,
};
use super::storage::SessionStorage;

/// Synthesize the [`AgentMessage`] a single tree entry contributes to the live
/// context, or `None` for entries that carry no message (`model_change`, `label`,
/// `compaction` itself, etc.). Faithful port of `buildSessionContext`'s inner
/// `appendMessage` (session.ts:43–59): `message` passes through; `custom_message`
/// becomes a custom message; a `branch_summary` WITH a summary becomes a branch
/// summary message.
fn entry_to_message(entry: &SessionEntry) -> Option<AgentMessage> {
    match &entry.kind {
        EntryKind::Message { message } => Some(message.clone()),
        EntryKind::CustomMessage {
            custom_type,
            content,
            display,
            details,
        } => {
            // The on-disk `content` is `string | (TextContent | ImageContent)[]`;
            // deserialize into the same untagged shape. A malformed value falls
            // back to an empty block list rather than panicking.
            let content: MessageContent =
                serde_json::from_value(content.clone()).unwrap_or(MessageContent::Blocks(vec![]));
            Some(AgentMessage::Custom(create_custom_message(
                custom_type.clone(),
                content,
                *display,
                details.clone(),
                &entry.base.timestamp,
            )))
        }
        // Only a branch_summary that actually carries a summary contributes
        // (mirrors TS `entry.type === "branch_summary" && entry.summary`).
        EntryKind::BranchSummary {
            from_id, summary, ..
        } if !summary.is_empty() => Some(AgentMessage::BranchSummary(
            create_branch_summary_message(summary.clone(), from_id.clone(), &entry.base.timestamp),
        )),
        _ => None,
    }
}

/// Reduce a root→leaf path of entries into a live [`SessionContext`].
///
/// Faithfully ports `buildSessionContext`: it scans the path to derive the
/// current thinking level, model, and active tool names, then materializes the
/// message list (synthesizing compaction-summary / branch-summary / custom
/// messages and applying the compaction cut if a `compaction` entry is present).
pub fn build_session_context(path_entries: &[SessionEntry]) -> SessionContext {
    let mut thinking_level = "off".to_string();
    let mut model: Option<ModelRef> = None;
    let mut active_tool_names: Option<Vec<String>> = None;
    // Track the index of the latest compaction entry (mirrors TS `compaction`).
    let mut compaction_idx: Option<usize> = None;

    for (i, entry) in path_entries.iter().enumerate() {
        match &entry.kind {
            EntryKind::ThinkingLevelChange { thinking_level: tl } => {
                thinking_level = tl.clone();
            }
            EntryKind::ModelChange { provider, model_id } => {
                model = Some(ModelRef {
                    provider: provider.clone(),
                    model_id: model_id.clone(),
                });
            }
            EntryKind::Message {
                message: AgentMessage::Assistant(am),
            } => {
                // TS reads message.provider / message.model unconditionally; in Rust
                // these are Option, so we only set a model when both are present.
                if let (Some(provider), Some(model_id)) = (&am.provider, &am.model) {
                    model = Some(ModelRef {
                        provider: provider.clone(),
                        model_id: model_id.clone(),
                    });
                }
            }
            EntryKind::ActiveToolsChange {
                active_tool_names: names,
            } => {
                active_tool_names = Some(names.clone());
            }
            EntryKind::Compaction { .. } => {
                compaction_idx = Some(i);
            }
            _ => {}
        }
    }

    let mut messages: Vec<AgentMessage> = Vec::new();

    let append_message = |entry: &SessionEntry, out: &mut Vec<AgentMessage>| {
        if let Some(msg) = entry_to_message(entry) {
            out.push(msg);
        }
    };

    match compaction_idx {
        Some(idx) => {
            // Push the compaction-summary message at the window start, then walk the
            // kept tail (mirrors session.ts:61–72).
            let (summary, tokens_before, first_kept_entry_id) = match &path_entries[idx].kind {
                EntryKind::Compaction {
                    summary,
                    tokens_before,
                    first_kept_entry_id,
                    ..
                } => (summary.clone(), *tokens_before, first_kept_entry_id.clone()),
                _ => unreachable!("compaction_idx points at a compaction entry"),
            };
            messages.push(AgentMessage::CompactionSummary(
                create_compaction_summary_message(
                    summary,
                    tokens_before,
                    &path_entries[idx].base.timestamp,
                ),
            ));
            let mut found_first_kept = false;
            for entry in path_entries.iter().take(idx) {
                if entry.base.id == first_kept_entry_id {
                    found_first_kept = true;
                }
                if found_first_kept {
                    append_message(entry, &mut messages);
                }
            }
            for entry in path_entries.iter().skip(idx + 1) {
                append_message(entry, &mut messages);
            }
        }
        None => {
            for entry in path_entries {
                append_message(entry, &mut messages);
            }
        }
    }

    SessionContext {
        messages,
        thinking_level,
        model,
        active_tool_names,
    }
}

/// Typed wrapper around a [`SessionStorage`] backend.
/// Faithfully ports the `Session` class from `session.ts`.
pub struct Session<S: SessionStorage> {
    storage: S,
}

impl<S: SessionStorage> Session<S> {
    pub fn new(storage: S) -> Self {
        Self { storage }
    }

    pub fn storage(&self) -> &S {
        &self.storage
    }

    /// Consume the wrapper and return the underlying storage.
    pub fn into_storage(self) -> S {
        self.storage
    }

    pub async fn get_metadata(&self) -> S::Metadata {
        self.storage.get_metadata().await
    }

    pub async fn get_leaf_id(&self) -> Result<Option<String>, SessionError> {
        self.storage.get_leaf_id().await
    }

    pub async fn get_entry(&self, id: &str) -> Result<Option<SessionEntry>, SessionError> {
        self.storage.get_entry(id).await
    }

    pub async fn get_entries(&self) -> Result<Vec<SessionEntry>, SessionError> {
        self.storage.get_entries().await
    }

    /// Return the path root→leaf, starting from `from_id` if given, else the current leaf.
    pub async fn get_branch(
        &self,
        from_id: Option<&str>,
    ) -> Result<Vec<SessionEntry>, SessionError> {
        let leaf_id: Option<String> = match from_id {
            Some(id) => Some(id.to_string()),
            None => self.storage.get_leaf_id().await?,
        };
        self.storage.get_path_to_root(leaf_id.as_deref()).await
    }

    pub async fn build_context(&self) -> Result<SessionContext, SessionError> {
        let branch = self.get_branch(None).await?;
        Ok(build_session_context(&branch))
    }

    pub async fn get_label(&self, id: &str) -> Result<Option<String>, SessionError> {
        self.storage.get_label(id).await
    }

    pub async fn get_session_name(&self) -> Result<Option<String>, SessionError> {
        let entries = self.storage.find_entries("session_info").await?;
        // Latest session_info wins; trimmed; empty → None.
        if let Some(last) = entries.last() {
            if let EntryKind::SessionInfo { name: Some(n) } = &last.kind {
                let trimmed = n.trim();
                if !trimmed.is_empty() {
                    return Ok(Some(trimmed.to_string()));
                }
            }
        }
        Ok(None)
    }

    async fn append_typed_entry(&self, entry: SessionEntry) -> Result<String, SessionError> {
        let id = entry.base.id.clone();
        self.storage.append_entry(entry).await?;
        Ok(id)
    }

    async fn new_base(&self) -> Result<EntryBase, SessionError> {
        Ok(EntryBase {
            id: self.storage.create_entry_id().await,
            parent_id: self.storage.get_leaf_id().await?,
            timestamp: now_timestamp(),
        })
    }

    pub async fn append_message(&self, message: AgentMessage) -> Result<String, SessionError> {
        let base = self.new_base().await?;
        self.append_typed_entry(SessionEntry {
            base,
            kind: EntryKind::Message { message },
        })
        .await
    }

    pub async fn append_thinking_level_change(
        &self,
        thinking_level: String,
    ) -> Result<String, SessionError> {
        let base = self.new_base().await?;
        self.append_typed_entry(SessionEntry {
            base,
            kind: EntryKind::ThinkingLevelChange { thinking_level },
        })
        .await
    }

    pub async fn append_model_change(
        &self,
        provider: String,
        model_id: String,
    ) -> Result<String, SessionError> {
        let base = self.new_base().await?;
        self.append_typed_entry(SessionEntry {
            base,
            kind: EntryKind::ModelChange { provider, model_id },
        })
        .await
    }

    pub async fn append_active_tools_change(
        &self,
        active_tool_names: Vec<String>,
    ) -> Result<String, SessionError> {
        let base = self.new_base().await?;
        self.append_typed_entry(SessionEntry {
            base,
            kind: EntryKind::ActiveToolsChange { active_tool_names },
        })
        .await
    }

    pub async fn append_compaction(
        &self,
        summary: String,
        first_kept_entry_id: String,
        tokens_before: u64,
        details: Option<serde_json::Value>,
        from_hook: Option<bool>,
    ) -> Result<String, SessionError> {
        let base = self.new_base().await?;
        self.append_typed_entry(SessionEntry {
            base,
            kind: EntryKind::Compaction {
                summary,
                first_kept_entry_id,
                tokens_before,
                details,
                from_hook,
            },
        })
        .await
    }

    pub async fn append_custom_entry(
        &self,
        custom_type: String,
        data: Option<serde_json::Value>,
    ) -> Result<String, SessionError> {
        let base = self.new_base().await?;
        self.append_typed_entry(SessionEntry {
            base,
            kind: EntryKind::Custom { custom_type, data },
        })
        .await
    }

    pub async fn append_custom_message_entry(
        &self,
        custom_type: String,
        content: serde_json::Value,
        display: bool,
        details: Option<serde_json::Value>,
    ) -> Result<String, SessionError> {
        let base = self.new_base().await?;
        self.append_typed_entry(SessionEntry {
            base,
            kind: EntryKind::CustomMessage {
                custom_type,
                content,
                display,
                details,
            },
        })
        .await
    }

    /// Append a label entry for `target_id`. Errors `NotFound` if the target is missing.
    pub async fn append_label(
        &self,
        target_id: String,
        label: Option<String>,
    ) -> Result<String, SessionError> {
        if self.storage.get_entry(&target_id).await?.is_none() {
            return Err(SessionError::NotFound(format!(
                "Entry {target_id} not found"
            )));
        }
        let base = self.new_base().await?;
        self.append_typed_entry(SessionEntry {
            base,
            kind: EntryKind::Label { target_id, label },
        })
        .await
    }

    pub async fn append_session_name(&self, name: String) -> Result<String, SessionError> {
        let base = self.new_base().await?;
        self.append_typed_entry(SessionEntry {
            base,
            kind: EntryKind::SessionInfo {
                name: Some(name.trim().to_string()),
            },
        })
        .await
    }

    /// Move the leaf to `entry_id` (or root if `None`); optionally append a `branch_summary`.
    /// Errors `NotFound` if a non-`None` target is missing.
    /// Returns the new branch-summary entry id when a summary was provided.
    pub async fn move_to(
        &self,
        entry_id: Option<String>,
        summary: Option<BranchSummary>,
    ) -> Result<Option<String>, SessionError> {
        if let Some(ref id) = entry_id {
            if self.storage.get_entry(id).await?.is_none() {
                return Err(SessionError::NotFound(format!("Entry {id} not found")));
            }
        }
        self.storage.set_leaf_id(entry_id.clone()).await?;
        let summary = match summary {
            None => return Ok(None),
            Some(s) => s,
        };
        // The branch_summary's parent is the move target (mirrors TS).
        let id = self.storage.create_entry_id().await;
        let entry = SessionEntry {
            base: EntryBase {
                id,
                parent_id: entry_id.clone(),
                timestamp: now_timestamp(),
            },
            kind: EntryKind::BranchSummary {
                from_id: entry_id.unwrap_or_else(|| "root".to_string()),
                summary: summary.summary,
                details: summary.details,
                from_hook: summary.from_hook,
            },
        };
        Ok(Some(self.append_typed_entry(entry).await?))
    }
}

/// Optional branch-summary payload passed to [`Session::move_to`].
pub struct BranchSummary {
    pub summary: String,
    pub details: Option<serde_json::Value>,
    pub from_hook: Option<bool>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::harness::session::memory::MemorySessionStorage;
    use pi_ai::AssistantMessage;

    fn session() -> Session<MemorySessionStorage> {
        Session::new(MemorySessionStorage::new(None, None).unwrap())
    }

    fn assistant_with_model(text: &str, provider: &str, model: &str) -> AgentMessage {
        let mut am = AssistantMessage::text(text);
        am.provider = Some(provider.to_string());
        am.model = Some(model.to_string());
        AgentMessage::Assistant(am)
    }

    #[tokio::test]
    async fn build_context_returns_model_and_messages_in_order() {
        let s = session();
        s.append_model_change("anthropic".to_string(), "claude-3".to_string())
            .await
            .unwrap();
        s.append_message(AgentMessage::user_text("hi"))
            .await
            .unwrap();
        s.append_message(AgentMessage::Assistant(AssistantMessage::text("hello")))
            .await
            .unwrap();

        let ctx = s.build_context().await.unwrap();
        let model = ctx.model.expect("model set");
        assert_eq!(model.provider, "anthropic");
        assert_eq!(model.model_id, "claude-3");
        assert_eq!(ctx.messages.len(), 2);
        // order: user then assistant
        assert!(matches!(ctx.messages[0], AgentMessage::User(_)));
        assert!(matches!(ctx.messages[1], AgentMessage::Assistant(_)));
    }

    #[tokio::test]
    async fn assistant_message_provider_model_sets_model() {
        let s = session();
        s.append_message(AgentMessage::user_text("hi"))
            .await
            .unwrap();
        s.append_message(assistant_with_model("hello", "openai", "gpt-4"))
            .await
            .unwrap();

        let ctx = s.build_context().await.unwrap();
        let model = ctx.model.expect("model set from assistant message");
        assert_eq!(model.provider, "openai");
        assert_eq!(model.model_id, "gpt-4");
    }

    #[tokio::test]
    async fn thinking_level_reduction() {
        let s = session();
        assert_eq!(s.build_context().await.unwrap().thinking_level, "off");
        s.append_thinking_level_change("high".to_string())
            .await
            .unwrap();
        assert_eq!(s.build_context().await.unwrap().thinking_level, "high");
        s.append_thinking_level_change("low".to_string())
            .await
            .unwrap();
        assert_eq!(s.build_context().await.unwrap().thinking_level, "low");
    }

    #[tokio::test]
    async fn active_tools_reduction() {
        let s = session();
        assert!(s.build_context().await.unwrap().active_tool_names.is_none());
        s.append_active_tools_change(vec!["read".to_string(), "write".to_string()])
            .await
            .unwrap();
        let ctx = s.build_context().await.unwrap();
        assert_eq!(
            ctx.active_tool_names,
            Some(vec!["read".to_string(), "write".to_string()])
        );
    }

    #[tokio::test]
    async fn compaction_truncates_pre_first_kept_messages() {
        let s = session();
        // m1, m2, m3 then compaction keeping from m2
        let _m1 = s
            .append_message(AgentMessage::user_text("m1"))
            .await
            .unwrap();
        let m2 = s
            .append_message(AgentMessage::user_text("m2"))
            .await
            .unwrap();
        let _m3 = s
            .append_message(AgentMessage::user_text("m3"))
            .await
            .unwrap();
        s.append_compaction("summary".to_string(), m2.clone(), 100, None, None)
            .await
            .unwrap();
        // a message after compaction
        s.append_message(AgentMessage::user_text("m4"))
            .await
            .unwrap();

        let ctx = s.build_context().await.unwrap();
        // The window starts with a synthesized compactionSummary message, then the
        // kept tail m2, m3 (kept), m4 (post-compaction).
        assert!(
            matches!(ctx.messages[0], AgentMessage::CompactionSummary(_)),
            "first message is the compaction summary"
        );
        let texts: Vec<String> = ctx
            .messages
            .iter()
            .filter_map(|m| match m {
                AgentMessage::User(u) => match &u.content[0] {
                    pi_ai::Content::Text { text, .. } => Some(text.clone()),
                    _ => None,
                },
                _ => None,
            })
            .collect();
        assert_eq!(texts, vec!["m2", "m3", "m4"]);
    }

    #[tokio::test]
    async fn compaction_entry_synthesizes_summary_message_with_fields() {
        let s = session();
        let m1 = s
            .append_message(AgentMessage::user_text("m1"))
            .await
            .unwrap();
        s.append_compaction("the summary text".to_string(), m1.clone(), 4242, None, None)
            .await
            .unwrap();

        let ctx = s.build_context().await.unwrap();
        match &ctx.messages[0] {
            AgentMessage::CompactionSummary(cs) => {
                assert_eq!(cs.summary, "the summary text");
                assert_eq!(cs.tokens_before, 4242);
            }
            other => panic!("expected compactionSummary, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn custom_message_entry_synthesizes_custom_message() {
        let s = session();
        s.append_custom_message_entry(
            "artifact".to_string(),
            serde_json::json!("hello body"),
            true,
            Some(serde_json::json!({ "k": 1 })),
        )
        .await
        .unwrap();

        let ctx = s.build_context().await.unwrap();
        assert_eq!(ctx.messages.len(), 1);
        match &ctx.messages[0] {
            AgentMessage::Custom(c) => {
                assert_eq!(c.custom_type, "artifact");
                assert_eq!(
                    c.content,
                    crate::messages::MessageContent::Text("hello body".into())
                );
                assert!(c.display);
                assert_eq!(c.details, Some(serde_json::json!({ "k": 1 })));
            }
            other => panic!("expected custom message, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn branch_summary_entry_synthesizes_branch_summary_message() {
        let s = session();
        let a = s
            .append_message(AgentMessage::user_text("a"))
            .await
            .unwrap();
        let _b = s
            .append_message(AgentMessage::user_text("b"))
            .await
            .unwrap();
        // Move back to `a` with a summary; this appends a branch_summary entry whose
        // parent is `a`, so it lands on the new branch.
        s.move_to(
            Some(a.clone()),
            Some(BranchSummary {
                summary: "explored the other branch".to_string(),
                details: None,
                from_hook: None,
            }),
        )
        .await
        .unwrap();

        let ctx = s.build_context().await.unwrap();
        // Branch is: a (user) → branch_summary. The summary synthesizes a message.
        let branch_summary = ctx
            .messages
            .iter()
            .find_map(|m| match m {
                AgentMessage::BranchSummary(bs) => Some(bs),
                _ => None,
            })
            .expect("a branchSummary message is present");
        assert_eq!(branch_summary.summary, "explored the other branch");
        assert_eq!(branch_summary.from_id, a);
    }

    #[tokio::test]
    async fn move_to_changes_leaf_and_branch() {
        let s = session();
        let a = s
            .append_message(AgentMessage::user_text("a"))
            .await
            .unwrap();
        let _b = s
            .append_message(AgentMessage::user_text("b"))
            .await
            .unwrap();
        let _c = s
            .append_message(AgentMessage::user_text("c"))
            .await
            .unwrap();

        // Move leaf back to "a"
        let res = s.move_to(Some(a.clone()), None).await.unwrap();
        assert!(res.is_none());
        assert_eq!(s.get_leaf_id().await.unwrap(), Some(a.clone()));

        let branch = s.get_branch(None).await.unwrap();
        assert_eq!(branch.len(), 1);
        assert_eq!(branch[0].base.id, a);
    }

    #[tokio::test]
    async fn move_to_with_summary_appends_branch_summary() {
        let s = session();
        let a = s
            .append_message(AgentMessage::user_text("a"))
            .await
            .unwrap();
        let _b = s
            .append_message(AgentMessage::user_text("b"))
            .await
            .unwrap();

        let summary_id = s
            .move_to(
                Some(a.clone()),
                Some(BranchSummary {
                    summary: "did stuff".to_string(),
                    details: None,
                    from_hook: None,
                }),
            )
            .await
            .unwrap();
        assert!(summary_id.is_some());
        let entry = s.get_entry(&summary_id.unwrap()).await.unwrap().unwrap();
        match entry.kind {
            EntryKind::BranchSummary {
                from_id, summary, ..
            } => {
                assert_eq!(from_id, a);
                assert_eq!(summary, "did stuff");
            }
            _ => panic!("expected branch_summary"),
        }
    }

    #[tokio::test]
    async fn move_to_missing_target_errors() {
        let s = session();
        let err = s.move_to(Some("missing".to_string()), None).await;
        assert!(matches!(err, Err(SessionError::NotFound(_))));
    }

    #[tokio::test]
    async fn append_label_on_missing_id_errors() {
        let s = session();
        let err = s
            .append_label("missing".to_string(), Some("x".to_string()))
            .await;
        assert!(matches!(err, Err(SessionError::NotFound(_))));
    }

    #[tokio::test]
    async fn get_session_name_returns_latest() {
        let s = session();
        assert!(s.get_session_name().await.unwrap().is_none());
        s.append_session_name("First".to_string()).await.unwrap();
        assert_eq!(
            s.get_session_name().await.unwrap(),
            Some("First".to_string())
        );
        s.append_session_name("Second".to_string()).await.unwrap();
        assert_eq!(
            s.get_session_name().await.unwrap(),
            Some("Second".to_string())
        );
    }
}
