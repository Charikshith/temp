//! Session repositories: `MemorySessionRepo` + `JsonlSessionRepo`.
//! Faithfully ports `memory-repo.ts`, `jsonl-repo.ts`, and `repo-utils.ts`.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use async_trait::async_trait;

use super::entry::{
    now_timestamp, EntryKind, JsonlSessionMetadata, SessionEntry, SessionError, SessionMetadata,
};
use super::jsonl::JsonlSessionStorage;
use super::memory::MemorySessionStorage;
use super::session::Session;
use super::storage::SessionStorage;

// ── shared option/value types ──────────────────────────────────────────────────

/// Fork position relative to the target entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ForkPosition {
    /// Fork before the target entry (target must be a user message). This is the default.
    #[default]
    Before,
    /// Fork at (including) the target entry.
    At,
}

/// Options for forking a session.
#[derive(Debug, Clone, Default)]
pub struct SessionForkOptions {
    pub entry_id: Option<String>,
    pub position: ForkPosition,
    pub id: Option<String>,
}

/// Create options for a JSONL session.
#[derive(Debug, Clone)]
pub struct JsonlSessionCreateOptions {
    pub cwd: String,
    pub id: Option<String>,
    pub parent_session_path: Option<String>,
}

/// List options for a JSONL repo (optionally filter by cwd).
#[derive(Debug, Clone, Default)]
pub struct JsonlSessionListOptions {
    pub cwd: Option<String>,
}

fn create_session_id() -> String {
    uuid::Uuid::new_v4().to_string()
}

/// Compute the entries to copy into a fork (ports `getEntriesToFork`).
async fn entries_to_fork<S: SessionStorage>(
    storage: &S,
    options: &SessionForkOptions,
) -> Result<Vec<SessionEntry>, SessionError> {
    let entry_id = match &options.entry_id {
        None => return storage.get_entries().await,
        Some(id) => id,
    };
    let target = storage
        .get_entry(entry_id)
        .await?
        .ok_or_else(|| SessionError::InvalidForkTarget(format!("Entry {entry_id} not found")))?;

    let effective_leaf_id: Option<String> = match options.position {
        ForkPosition::At => Some(target.base.id.clone()),
        ForkPosition::Before => {
            // Target must be a user message.
            let is_user_message = matches!(
                &target.kind,
                EntryKind::Message {
                    message: crate::types::AgentMessage::User(_)
                }
            );
            if !is_user_message {
                return Err(SessionError::InvalidForkTarget(format!(
                    "Entry {entry_id} is not a user message"
                )));
            }
            target.base.parent_id.clone()
        }
    };
    storage.get_path_to_root(effective_leaf_id.as_deref()).await
}

// ── SessionRepo trait ───────────────────────────────────────────────────────────

/// Repository over sessions, generic in metadata / create / list option types.
#[async_trait]
pub trait SessionRepo {
    type Metadata: Clone + Send + Sync;
    type CreateOptions: Send + Sync;
    type ListOptions: Send + Sync;
    type Storage: SessionStorage<Metadata = Self::Metadata>;

    async fn create(
        &self,
        options: Self::CreateOptions,
    ) -> Result<Session<Self::Storage>, SessionError>;
    async fn open(&self, metadata: Self::Metadata) -> Result<Session<Self::Storage>, SessionError>;
    async fn list(&self, options: Self::ListOptions) -> Result<Vec<Self::Metadata>, SessionError>;
    async fn delete(&self, metadata: Self::Metadata) -> Result<(), SessionError>;
    async fn fork(
        &self,
        source: Self::Metadata,
        options: Self::CreateOptions,
        fork: SessionForkOptions,
    ) -> Result<Session<Self::Storage>, SessionError>;
}

// ── in-memory repo ───────────────────────────────────────────────────────────────

/// Create options for the in-memory repo.
#[derive(Debug, Clone, Default)]
pub struct MemorySessionCreateOptions {
    pub id: Option<String>,
}

/// In-memory repository.  Sessions are stored keyed by metadata id, sharing the
/// live backing storage via `Arc` so that `open`/`fork` observe later appends
/// (mirroring TS, which keeps the live `Session` instance in a map).
pub struct MemorySessionRepo {
    sessions: Mutex<HashMap<String, Arc<MemorySessionStorage>>>,
}

impl Default for MemorySessionRepo {
    fn default() -> Self {
        Self::new()
    }
}

impl MemorySessionRepo {
    pub fn new() -> Self {
        Self {
            sessions: Mutex::new(HashMap::new()),
        }
    }
}

#[async_trait]
impl SessionRepo for MemorySessionRepo {
    type Metadata = SessionMetadata;
    type CreateOptions = MemorySessionCreateOptions;
    type ListOptions = ();
    type Storage = Arc<MemorySessionStorage>;

    async fn create(
        &self,
        options: MemorySessionCreateOptions,
    ) -> Result<Session<Arc<MemorySessionStorage>>, SessionError> {
        let metadata = SessionMetadata {
            id: options.id.unwrap_or_else(create_session_id),
            created_at: now_timestamp(),
        };
        let storage = Arc::new(MemorySessionStorage::new(None, Some(metadata.clone()))?);
        self.sessions
            .lock()
            .unwrap()
            .insert(metadata.id.clone(), Arc::clone(&storage));
        Ok(Session::new(storage))
    }

    async fn open(
        &self,
        metadata: SessionMetadata,
    ) -> Result<Session<Arc<MemorySessionStorage>>, SessionError> {
        let storage = self
            .sessions
            .lock()
            .unwrap()
            .get(&metadata.id)
            .cloned()
            .ok_or_else(|| SessionError::NotFound(format!("Session not found: {}", metadata.id)))?;
        Ok(Session::new(storage))
    }

    async fn list(&self, _options: ()) -> Result<Vec<SessionMetadata>, SessionError> {
        let stored: Vec<Arc<MemorySessionStorage>> =
            self.sessions.lock().unwrap().values().cloned().collect();
        let mut out = Vec::with_capacity(stored.len());
        for s in stored {
            out.push(s.get_metadata().await);
        }
        Ok(out)
    }

    async fn delete(&self, metadata: SessionMetadata) -> Result<(), SessionError> {
        self.sessions.lock().unwrap().remove(&metadata.id);
        Ok(())
    }

    async fn fork(
        &self,
        source: SessionMetadata,
        options: MemorySessionCreateOptions,
        fork: SessionForkOptions,
    ) -> Result<Session<Arc<MemorySessionStorage>>, SessionError> {
        // Open the source (validates existence) and compute the fork entries.
        let source_session = self.open(source).await?;
        let forked_entries = entries_to_fork(source_session.storage(), &fork).await?;
        let metadata = SessionMetadata {
            id: options.id.unwrap_or_else(create_session_id),
            created_at: now_timestamp(),
        };
        let storage = Arc::new(MemorySessionStorage::new(
            Some(forked_entries),
            Some(metadata.clone()),
        )?);
        self.sessions
            .lock()
            .unwrap()
            .insert(metadata.id.clone(), Arc::clone(&storage));
        Ok(Session::new(storage))
    }
}

// ── JSONL repo ───────────────────────────────────────────────────────────────────

/// JSONL-backed repository rooted at a sessions directory.
pub struct JsonlSessionRepo {
    sessions_root: PathBuf,
}

/// Encode a cwd into a directory name (ports `encodeCwd`):
/// strip leading slash/backslash, then replace `/ \ :` with `-`, wrapped in `--…--`.
fn encode_cwd(cwd: &str) -> String {
    let trimmed = cwd.trim_start_matches(['/', '\\']);
    let replaced: String = trimmed
        .chars()
        .map(|c| {
            if matches!(c, '/' | '\\' | ':') {
                '-'
            } else {
                c
            }
        })
        .collect();
    format!("--{replaced}--")
}

/// Sanitize a timestamp for use in a filename (ports `timestamp.replace(/[:.]/g, "-")`).
fn sanitize_timestamp(ts: &str) -> String {
    ts.chars()
        .map(|c| if matches!(c, ':' | '.') { '-' } else { c })
        .collect()
}

impl JsonlSessionRepo {
    pub fn new(sessions_root: impl Into<PathBuf>) -> Self {
        Self {
            sessions_root: sessions_root.into(),
        }
    }

    fn session_dir(&self, cwd: &str) -> PathBuf {
        self.sessions_root.join(encode_cwd(cwd))
    }

    fn session_file_path(&self, cwd: &str, session_id: &str, timestamp: &str) -> PathBuf {
        self.session_dir(cwd).join(format!(
            "{}_{}.jsonl",
            sanitize_timestamp(timestamp),
            session_id
        ))
    }

    async fn list_session_dirs(&self) -> Result<Vec<PathBuf>, SessionError> {
        if !self.sessions_root.exists() {
            return Ok(vec![]);
        }
        let mut dirs = Vec::new();
        let mut rd = tokio::fs::read_dir(&self.sessions_root)
            .await
            .map_err(|e| SessionError::Storage(format!("Failed to list sessions root: {e}")))?;
        while let Some(entry) = rd.next_entry().await.map_err(|e| {
            SessionError::Storage(format!("Failed to read sessions root entry: {e}"))
        })? {
            if entry
                .file_type()
                .await
                .map(|ft| ft.is_dir())
                .unwrap_or(false)
            {
                dirs.push(entry.path());
            }
        }
        Ok(dirs)
    }
}

#[async_trait]
impl SessionRepo for JsonlSessionRepo {
    type Metadata = JsonlSessionMetadata;
    type CreateOptions = JsonlSessionCreateOptions;
    type ListOptions = JsonlSessionListOptions;
    type Storage = JsonlSessionStorage;

    async fn create(
        &self,
        options: JsonlSessionCreateOptions,
    ) -> Result<Session<JsonlSessionStorage>, SessionError> {
        let id = options.id.unwrap_or_else(create_session_id);
        let created_at = now_timestamp();
        let session_dir = self.session_dir(&options.cwd);
        tokio::fs::create_dir_all(&session_dir).await.map_err(|e| {
            SessionError::Storage(format!(
                "Failed to create session directory {}: {e}",
                session_dir.display()
            ))
        })?;
        let file_path = self.session_file_path(&options.cwd, &id, &created_at);
        let storage =
            JsonlSessionStorage::create(file_path, options.cwd, id, options.parent_session_path)
                .await?;
        Ok(Session::new(storage))
    }

    async fn open(
        &self,
        metadata: JsonlSessionMetadata,
    ) -> Result<Session<JsonlSessionStorage>, SessionError> {
        if !PathBuf::from(&metadata.path).exists() {
            return Err(SessionError::NotFound(format!(
                "Session not found: {}",
                metadata.path
            )));
        }
        let storage = JsonlSessionStorage::open(&metadata.path).await?;
        Ok(Session::new(storage))
    }

    async fn list(
        &self,
        options: JsonlSessionListOptions,
    ) -> Result<Vec<JsonlSessionMetadata>, SessionError> {
        let dirs = match options.cwd {
            Some(ref cwd) => vec![self.session_dir(cwd)],
            None => self.list_session_dirs().await?,
        };
        let mut sessions: Vec<JsonlSessionMetadata> = Vec::new();
        for dir in dirs {
            if !dir.exists() {
                continue;
            }
            let mut rd = tokio::fs::read_dir(&dir).await.map_err(|e| {
                SessionError::Storage(format!("Failed to list sessions in {}: {e}", dir.display()))
            })?;
            while let Some(entry) = rd.next_entry().await.map_err(|e| {
                SessionError::Storage(format!("Failed to read session dir entry: {e}"))
            })? {
                let is_file = entry
                    .file_type()
                    .await
                    .map(|ft| ft.is_file())
                    .unwrap_or(false);
                let is_jsonl = entry.file_name().to_string_lossy().ends_with(".jsonl");
                if is_file && is_jsonl {
                    match JsonlSessionStorage::load_metadata(entry.path()).await {
                        Ok(meta) => sessions.push(meta),
                        // Skip files that aren't valid sessions (matches TS: swallow invalid_session).
                        Err(SessionError::InvalidSession(_)) => {}
                        Err(e) => return Err(e),
                    }
                }
            }
        }
        // Newest first (descending by createdAt string — ISO-8601 sorts lexicographically).
        sessions.sort_by(|a, b| b.created_at.cmp(&a.created_at));
        Ok(sessions)
    }

    async fn delete(&self, metadata: JsonlSessionMetadata) -> Result<(), SessionError> {
        match tokio::fs::remove_file(&metadata.path).await {
            Ok(()) => Ok(()),
            // force: true semantics — ignore missing file.
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(SessionError::Storage(format!(
                "Failed to delete session {}: {e}",
                metadata.path
            ))),
        }
    }

    async fn fork(
        &self,
        source: JsonlSessionMetadata,
        options: JsonlSessionCreateOptions,
        fork: SessionForkOptions,
    ) -> Result<Session<JsonlSessionStorage>, SessionError> {
        let source_path = source.path.clone();
        let source_session = self.open(source).await?;
        let forked_entries = entries_to_fork(source_session.storage(), &fork).await?;
        let id = options.id.unwrap_or_else(create_session_id);
        let created_at = now_timestamp();
        let session_dir = self.session_dir(&options.cwd);
        tokio::fs::create_dir_all(&session_dir).await.map_err(|e| {
            SessionError::Storage(format!(
                "Failed to create session directory {}: {e}",
                session_dir.display()
            ))
        })?;
        let file_path = self.session_file_path(&options.cwd, &id, &created_at);
        let storage = JsonlSessionStorage::create(
            file_path,
            options.cwd,
            id,
            // Default the parent to the source path (mirrors TS).
            options.parent_session_path.or(Some(source_path)),
        )
        .await?;
        for entry in forked_entries {
            storage.append_entry(entry).await?;
        }
        Ok(Session::new(storage))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::AgentMessage;
    use tempfile::tempdir;

    // ── memory repo ─────────────────────────────────────────────────────────

    #[tokio::test]
    async fn memory_repo_create_open_list_delete() {
        let repo = MemorySessionRepo::new();
        let session = repo
            .create(MemorySessionCreateOptions {
                id: Some("s1".to_string()),
            })
            .await
            .unwrap();
        session
            .append_message(AgentMessage::user_text("hello"))
            .await
            .unwrap();
        let meta = session.get_metadata().await;
        assert_eq!(meta.id, "s1");

        let list = repo.list(()).await.unwrap();
        assert_eq!(list.len(), 1);

        // open shares the live backing storage, so it sees entries appended after create.
        let reopened = repo.open(meta.clone()).await.unwrap();
        assert_eq!(reopened.get_metadata().await.id, "s1");
        assert_eq!(reopened.get_entries().await.unwrap().len(), 1);

        repo.delete(meta).await.unwrap();
        assert_eq!(repo.list(()).await.unwrap().len(), 0);
    }

    #[tokio::test]
    async fn memory_repo_fork_at_copies_path() {
        let repo = MemorySessionRepo::new();
        let session = repo
            .create(MemorySessionCreateOptions::default())
            .await
            .unwrap();
        let a = session
            .append_message(AgentMessage::user_text("a"))
            .await
            .unwrap();
        session
            .append_message(AgentMessage::user_text("b"))
            .await
            .unwrap();
        let meta = session.get_metadata().await;

        let forked = repo
            .fork(
                meta,
                MemorySessionCreateOptions::default(),
                SessionForkOptions {
                    entry_id: Some(a.clone()),
                    position: ForkPosition::At,
                    id: None,
                },
            )
            .await
            .unwrap();
        let branch = forked.get_branch(None).await.unwrap();
        assert_eq!(branch.len(), 1);
        assert_eq!(branch[0].base.id, a);
    }

    // ── jsonl repo ──────────────────────────────────────────────────────────

    #[tokio::test]
    async fn jsonl_repo_create_list_delete() {
        let dir = tempdir().unwrap();
        let repo = JsonlSessionRepo::new(dir.path());

        let session = repo
            .create(JsonlSessionCreateOptions {
                cwd: "/work/proj".to_string(),
                id: Some("sess1".to_string()),
                parent_session_path: None,
            })
            .await
            .unwrap();
        session
            .append_message(AgentMessage::user_text("hi"))
            .await
            .unwrap();
        let meta = session.get_metadata().await;

        // list (filtered by cwd)
        let listed = repo
            .list(JsonlSessionListOptions {
                cwd: Some("/work/proj".to_string()),
            })
            .await
            .unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].id, "sess1");

        // list (no filter — enumerate dirs)
        let all = repo.list(JsonlSessionListOptions::default()).await.unwrap();
        assert_eq!(all.len(), 1);

        // delete
        repo.delete(meta).await.unwrap();
        assert_eq!(
            repo.list(JsonlSessionListOptions::default())
                .await
                .unwrap()
                .len(),
            0
        );
    }

    #[tokio::test]
    async fn jsonl_repo_fork_before_truncates_and_leaves_source_untouched() {
        let dir = tempdir().unwrap();
        let repo = JsonlSessionRepo::new(dir.path());

        let session = repo
            .create(JsonlSessionCreateOptions {
                cwd: "/work".to_string(),
                id: Some("src".to_string()),
                parent_session_path: None,
            })
            .await
            .unwrap();
        // Build: u1 (user) -> a1 (assistant) -> u2 (user)
        let _u1 = session
            .append_message(AgentMessage::user_text("u1"))
            .await
            .unwrap();
        let _a1 = session
            .append_message(AgentMessage::Assistant(pi_ai::AssistantMessage::text("a1")))
            .await
            .unwrap();
        let u2 = session
            .append_message(AgentMessage::user_text("u2"))
            .await
            .unwrap();

        let source_meta = session.get_metadata().await;

        // Fork BEFORE u2 → keep path up to a1 (u2's parent).
        let forked = repo
            .fork(
                source_meta.clone(),
                JsonlSessionCreateOptions {
                    cwd: "/work".to_string(),
                    id: Some("fork".to_string()),
                    parent_session_path: None,
                },
                SessionForkOptions {
                    entry_id: Some(u2.clone()),
                    position: ForkPosition::Before,
                    id: None,
                },
            )
            .await
            .unwrap();

        let branch = forked.get_branch(None).await.unwrap();
        // Branch is u1, a1 (u2 excluded since we forked before it).
        assert_eq!(branch.len(), 2);
        assert_eq!(branch[0].base.id, _u1);
        assert_eq!(branch[1].base.id, _a1);

        // The fork records the source path as parent.
        assert_eq!(
            forked.get_metadata().await.parent_session_path,
            Some(source_meta.path.clone())
        );

        // Source is untouched: reopen it and confirm all three entries remain.
        let reopened = repo.open(source_meta).await.unwrap();
        let src_entries = reopened.get_entries().await.unwrap();
        assert_eq!(src_entries.len(), 3);
    }

    #[tokio::test]
    async fn jsonl_repo_fork_before_non_user_message_errors() {
        let dir = tempdir().unwrap();
        let repo = JsonlSessionRepo::new(dir.path());
        let session = repo
            .create(JsonlSessionCreateOptions {
                cwd: "/work".to_string(),
                id: Some("src2".to_string()),
                parent_session_path: None,
            })
            .await
            .unwrap();
        let a1 = session
            .append_message(AgentMessage::Assistant(pi_ai::AssistantMessage::text("a1")))
            .await
            .unwrap();
        let meta = session.get_metadata().await;
        let err = repo
            .fork(
                meta,
                JsonlSessionCreateOptions {
                    cwd: "/work".to_string(),
                    id: None,
                    parent_session_path: None,
                },
                SessionForkOptions {
                    entry_id: Some(a1),
                    position: ForkPosition::Before,
                    id: None,
                },
            )
            .await;
        assert!(matches!(err, Err(SessionError::InvalidForkTarget(_))));
    }
}
