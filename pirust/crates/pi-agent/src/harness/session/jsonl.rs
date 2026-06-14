//! Append-only JSONL session storage backend.
//! Faithfully ports `JsonlSessionStorage` from `jsonl-storage.ts`.
//!
//! File format (one JSON object per line):
//!   Line 0: session header  `{"type":"session","version":3,"id":"...","timestamp":"...","cwd":"...[,"parentSession":"..."]}`
//!   Lines 1+: session tree entries (as `SessionEntry` flat JSON)
//!
//! Leaf semantics: the current leaf is the last "effective" leaf seen when replaying the file.
//! For non-leaf entries it equals the entry's own `id`; for `leaf` entries it equals `targetId`.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Mutex;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use super::entry::{
    generate_entry_id, now_timestamp, EntryBase, EntryKind, JsonlSessionMetadata, SessionEntry,
    SessionError,
};
use super::storage::SessionStorage;

// ── session header ─────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SessionHeader {
    #[serde(rename = "type")]
    type_: String, // always "session"
    version: u32, // must be 3
    id: String,
    timestamp: String,
    cwd: String,
    #[serde(
        rename = "parentSession",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    parent_session: Option<String>,
}

fn header_to_metadata(header: &SessionHeader, path: &str) -> JsonlSessionMetadata {
    JsonlSessionMetadata {
        id: header.id.clone(),
        created_at: header.timestamp.clone(),
        cwd: header.cwd.clone(),
        path: path.to_string(),
        parent_session_path: header.parent_session.clone(),
    }
}

fn parse_header(line: &str, file_path: &str) -> Result<SessionHeader, SessionError> {
    let v: serde_json::Value = serde_json::from_str(line).map_err(|e| {
        SessionError::InvalidSession(format!(
            "Invalid JSONL session file {file_path}: first line is not valid JSON: {e}"
        ))
    })?;
    if v.get("type").and_then(|t| t.as_str()) != Some("session") {
        return Err(SessionError::InvalidSession(format!(
            "Invalid JSONL session file {file_path}: first line is not a valid session header"
        )));
    }
    if v.get("version").and_then(|t| t.as_u64()) != Some(3) {
        return Err(SessionError::InvalidSession(format!(
            "Invalid JSONL session file {file_path}: unsupported session version"
        )));
    }
    serde_json::from_value(v).map_err(|e| {
        SessionError::InvalidSession(format!(
            "Invalid JSONL session file {file_path}: malformed header: {e}"
        ))
    })
}

fn parse_entry_line(
    line: &str,
    file_path: &str,
    line_number: usize,
) -> Result<SessionEntry, SessionError> {
    serde_json::from_str(line).map_err(|e| {
        SessionError::InvalidEntry(format!(
            "Invalid JSONL session file {file_path}: line {line_number} is not a valid entry: {e}"
        ))
    })
}

fn leaf_id_after_entry(entry: &SessionEntry) -> Option<String> {
    match &entry.kind {
        EntryKind::Leaf { target_id } => target_id.clone(),
        _ => Some(entry.base.id.clone()),
    }
}

fn update_label_cache(labels: &mut HashMap<String, String>, entry: &SessionEntry) {
    if let EntryKind::Label { target_id, label } = &entry.kind {
        match label.as_deref().map(str::trim) {
            Some(l) if !l.is_empty() => {
                labels.insert(target_id.clone(), l.to_string());
            }
            _ => {
                labels.remove(target_id);
            }
        }
    }
}

// ── storage inner state ────────────────────────────────────────────────────────

struct Inner {
    entries: Vec<SessionEntry>,
    by_id: HashMap<String, SessionEntry>,
    labels_by_id: HashMap<String, String>,
    current_leaf_id: Option<String>,
}

impl Inner {
    fn build(entries: Vec<SessionEntry>, leaf_id: Option<String>) -> Self {
        let by_id: HashMap<_, _> = entries
            .iter()
            .map(|e| (e.base.id.clone(), e.clone()))
            .collect();
        let mut labels = HashMap::new();
        for e in &entries {
            update_label_cache(&mut labels, e);
        }
        Inner {
            entries,
            by_id,
            labels_by_id: labels,
            current_leaf_id: leaf_id,
        }
    }

    fn existing_ids(&self) -> HashSet<String> {
        self.by_id.keys().cloned().collect()
    }
}

// ── public storage ─────────────────────────────────────────────────────────────

/// Append-only JSONL-backed session storage.
pub struct JsonlSessionStorage {
    path: PathBuf,
    metadata: JsonlSessionMetadata,
    inner: Mutex<Inner>,
}

impl JsonlSessionStorage {
    /// Open an existing JSONL session file.
    pub async fn open(path: impl Into<PathBuf>) -> Result<Self, SessionError> {
        let path: PathBuf = path.into();
        let path_str = path.to_string_lossy().to_string();
        let content = tokio::fs::read_to_string(&path).await.map_err(|e| {
            SessionError::Storage(format!("Failed to read session {path_str}: {e}"))
        })?;
        let lines: Vec<&str> = content
            .split('\n')
            .filter(|l| !l.trim().is_empty())
            .collect();
        if lines.is_empty() {
            return Err(SessionError::InvalidSession(format!(
                "Invalid JSONL session file {path_str}: missing session header"
            )));
        }
        let header = parse_header(lines[0], &path_str)?;
        let mut entries: Vec<SessionEntry> = Vec::new();
        let mut leaf_id: Option<String> = None;
        for (i, line) in lines[1..].iter().enumerate() {
            // Guard against malformed lines (per pi: skip / log, but here we propagate)
            match parse_entry_line(line, &path_str, i + 2) {
                Ok(entry) => {
                    leaf_id = leaf_id_after_entry(&entry);
                    entries.push(entry);
                }
                Err(e) => {
                    // Match pi behaviour: log and skip malformed lines
                    eprintln!("Warning: {e}");
                }
            }
        }
        let metadata = header_to_metadata(&header, &path_str);
        let inner = Inner::build(entries, leaf_id);
        Ok(Self {
            path,
            metadata,
            inner: Mutex::new(inner),
        })
    }

    /// Create a new JSONL session file at `path`.
    pub async fn create(
        path: impl Into<PathBuf>,
        cwd: String,
        session_id: String,
        parent_session_path: Option<String>,
    ) -> Result<Self, SessionError> {
        let path: PathBuf = path.into();
        let path_str = path.to_string_lossy().to_string();
        let header = SessionHeader {
            type_: "session".to_string(),
            version: 3,
            id: session_id.clone(),
            timestamp: now_timestamp(),
            cwd: cwd.clone(),
            parent_session: parent_session_path.clone(),
        };
        let header_line = format!("{}\n", serde_json::to_string(&header).unwrap());
        tokio::fs::write(&path, &header_line).await.map_err(|e| {
            SessionError::Storage(format!("Failed to create session {path_str}: {e}"))
        })?;
        let metadata = header_to_metadata(&header, &path_str);
        let inner = Inner::build(vec![], None);
        Ok(Self {
            path,
            metadata,
            inner: Mutex::new(inner),
        })
    }

    /// Load only the session header (fast path for listing).
    pub async fn load_metadata(
        path: impl Into<PathBuf>,
    ) -> Result<JsonlSessionMetadata, SessionError> {
        let path: PathBuf = path.into();
        let path_str = path.to_string_lossy().to_string();
        // Read first line only
        use tokio::io::{AsyncBufReadExt, BufReader};
        let file = tokio::fs::File::open(&path).await.map_err(|e| {
            SessionError::Storage(format!("Failed to open session {path_str}: {e}"))
        })?;
        let mut reader = BufReader::new(file);
        let mut line = String::new();
        reader.read_line(&mut line).await.map_err(|e| {
            SessionError::Storage(format!("Failed to read session header {path_str}: {e}"))
        })?;
        let line = line.trim();
        if line.is_empty() {
            return Err(SessionError::InvalidSession(format!(
                "Invalid JSONL session file {path_str}: missing session header"
            )));
        }
        let header = parse_header(line, &path_str)?;
        Ok(header_to_metadata(&header, &path_str))
    }
}

#[async_trait]
impl SessionStorage for JsonlSessionStorage {
    type Metadata = JsonlSessionMetadata;

    fn id(&self) -> &str {
        &self.metadata.id
    }

    async fn get_metadata(&self) -> JsonlSessionMetadata {
        self.metadata.clone()
    }

    async fn get_leaf_id(&self) -> Result<Option<String>, SessionError> {
        let inner = self.inner.lock().unwrap();
        if let Some(ref lid) = inner.current_leaf_id {
            if !inner.by_id.contains_key(lid) {
                return Err(SessionError::InvalidSession(format!(
                    "Entry {lid} not found"
                )));
            }
        }
        Ok(inner.current_leaf_id.clone())
    }

    async fn set_leaf_id(&self, leaf_id: Option<String>) -> Result<(), SessionError> {
        let path_str = self.path.to_string_lossy().to_string();
        let (entry, new_leaf) = {
            let inner = self.inner.lock().unwrap();
            if let Some(ref lid) = leaf_id {
                if !inner.by_id.contains_key(lid) {
                    return Err(SessionError::NotFound(format!("Entry {lid} not found")));
                }
            }
            let new_id = generate_entry_id(&inner.existing_ids());
            let entry = SessionEntry {
                base: EntryBase {
                    id: new_id,
                    parent_id: inner.current_leaf_id.clone(),
                    timestamp: now_timestamp(),
                },
                kind: EntryKind::Leaf {
                    target_id: leaf_id.clone(),
                },
            };
            (entry, leaf_id)
        };
        let line = format!("{}\n", serde_json::to_string(&entry).unwrap());
        use tokio::io::AsyncWriteExt;
        let mut file = tokio::fs::OpenOptions::new()
            .append(true)
            .open(&self.path)
            .await
            .map_err(|e| {
                SessionError::Storage(format!("Failed to open {path_str} for append: {e}"))
            })?;
        file.write_all(line.as_bytes()).await.map_err(|e| {
            SessionError::Storage(format!(
                "Failed to append session leaf {} to {path_str}: {e}",
                entry.base.id
            ))
        })?;
        let mut inner = self.inner.lock().unwrap();
        inner.by_id.insert(entry.base.id.clone(), entry.clone());
        inner.entries.push(entry);
        inner.current_leaf_id = new_leaf;
        Ok(())
    }

    async fn create_entry_id(&self) -> String {
        let inner = self.inner.lock().unwrap();
        generate_entry_id(&inner.existing_ids())
    }

    async fn append_entry(&self, entry: SessionEntry) -> Result<(), SessionError> {
        let path_str = self.path.to_string_lossy().to_string();
        let line = format!("{}\n", serde_json::to_string(&entry).unwrap());
        use tokio::io::AsyncWriteExt;
        let mut file = tokio::fs::OpenOptions::new()
            .append(true)
            .open(&self.path)
            .await
            .map_err(|e| {
                SessionError::Storage(format!("Failed to open {path_str} for append: {e}"))
            })?;
        file.write_all(line.as_bytes()).await.map_err(|e| {
            SessionError::Storage(format!(
                "Failed to append session entry {} to {path_str}: {e}",
                entry.base.id
            ))
        })?;
        let new_leaf = leaf_id_after_entry(&entry);
        let mut inner = self.inner.lock().unwrap();
        update_label_cache(&mut inner.labels_by_id, &entry);
        inner.by_id.insert(entry.base.id.clone(), entry.clone());
        inner.entries.push(entry);
        inner.current_leaf_id = new_leaf;
        Ok(())
    }

    async fn get_entry(&self, id: &str) -> Result<Option<SessionEntry>, SessionError> {
        Ok(self.inner.lock().unwrap().by_id.get(id).cloned())
    }

    async fn find_entries(&self, kind: &str) -> Result<Vec<SessionEntry>, SessionError> {
        let inner = self.inner.lock().unwrap();
        Ok(inner
            .entries
            .iter()
            .filter(|e| e.entry_type() == kind)
            .cloned()
            .collect())
    }

    async fn get_label(&self, id: &str) -> Result<Option<String>, SessionError> {
        Ok(self.inner.lock().unwrap().labels_by_id.get(id).cloned())
    }

    async fn get_path_to_root(
        &self,
        leaf_id: Option<&str>,
    ) -> Result<Vec<SessionEntry>, SessionError> {
        let inner = self.inner.lock().unwrap();
        let lid = match leaf_id {
            None => return Ok(vec![]),
            Some(l) => l,
        };
        let mut path: Vec<SessionEntry> = Vec::new();
        let mut current_id = lid.to_string();
        loop {
            let entry = inner
                .by_id
                .get(&current_id)
                .ok_or_else(|| SessionError::NotFound(format!("Entry {current_id} not found")))?
                .clone();
            let parent_id = entry.base.parent_id.clone();
            path.push(entry);
            match parent_id {
                None => break,
                Some(pid) => {
                    if !inner.by_id.contains_key(&pid) {
                        return Err(SessionError::InvalidSession(format!(
                            "Entry {pid} not found"
                        )));
                    }
                    current_id = pid;
                }
            }
        }
        path.reverse();
        Ok(path)
    }

    async fn get_entries(&self) -> Result<Vec<SessionEntry>, SessionError> {
        Ok(self.inner.lock().unwrap().entries.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::AgentMessage;
    use tempfile::NamedTempFile;

    fn msg_entry(id: &str, parent_id: Option<&str>) -> SessionEntry {
        SessionEntry {
            base: EntryBase {
                id: id.to_string(),
                parent_id: parent_id.map(|s| s.to_string()),
                timestamp: now_timestamp(),
            },
            kind: EntryKind::Message {
                message: AgentMessage::user_text("hello"),
            },
        }
    }

    #[tokio::test]
    async fn create_open_round_trip() {
        let tmp = NamedTempFile::new().unwrap();
        let path = tmp.path().to_path_buf();

        // Create
        let storage = JsonlSessionStorage::create(
            path.clone(),
            "/cwd".to_string(),
            "sess1".to_string(),
            None,
        )
        .await
        .unwrap();
        storage.append_entry(msg_entry("a", None)).await.unwrap();
        storage
            .append_entry(msg_entry("b", Some("a")))
            .await
            .unwrap();
        storage
            .append_entry(msg_entry("c", Some("b")))
            .await
            .unwrap();

        assert_eq!(storage.get_leaf_id().await.unwrap(), Some("c".to_string()));

        // Reopen (new storage instance)
        let storage2 = JsonlSessionStorage::open(path.clone()).await.unwrap();
        assert_eq!(storage2.get_leaf_id().await.unwrap(), Some("c".to_string()));
        let entries = storage2.get_entries().await.unwrap();
        assert_eq!(entries.len(), 3);
    }

    #[tokio::test]
    async fn set_leaf_id_persists_across_reopen() {
        let tmp = NamedTempFile::new().unwrap();
        let path = tmp.path().to_path_buf();

        let storage = JsonlSessionStorage::create(
            path.clone(),
            "/cwd".to_string(),
            "sess2".to_string(),
            None,
        )
        .await
        .unwrap();
        storage.append_entry(msg_entry("a", None)).await.unwrap();
        storage
            .append_entry(msg_entry("b", Some("a")))
            .await
            .unwrap();
        storage
            .append_entry(msg_entry("c", Some("b")))
            .await
            .unwrap();

        // Move leaf back to "b"
        storage.set_leaf_id(Some("b".to_string())).await.unwrap();
        assert_eq!(storage.get_leaf_id().await.unwrap(), Some("b".to_string()));

        // Reopen and confirm leaf persisted
        let storage2 = JsonlSessionStorage::open(path.clone()).await.unwrap();
        assert_eq!(storage2.get_leaf_id().await.unwrap(), Some("b".to_string()));
    }

    #[tokio::test]
    async fn append_after_reopen_continues_file() {
        let tmp = NamedTempFile::new().unwrap();
        let path = tmp.path().to_path_buf();

        let storage = JsonlSessionStorage::create(
            path.clone(),
            "/cwd".to_string(),
            "sess3".to_string(),
            None,
        )
        .await
        .unwrap();
        storage.append_entry(msg_entry("a", None)).await.unwrap();

        // Reopen and append more
        let storage2 = JsonlSessionStorage::open(path.clone()).await.unwrap();
        storage2
            .append_entry(msg_entry("b", Some("a")))
            .await
            .unwrap();

        // Reopen again and verify both entries are there
        let storage3 = JsonlSessionStorage::open(path.clone()).await.unwrap();
        let entries = storage3.get_entries().await.unwrap();
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].base.id, "a");
        assert_eq!(entries[1].base.id, "b");
        assert_eq!(storage3.get_leaf_id().await.unwrap(), Some("b".to_string()));
    }

    #[tokio::test]
    async fn path_to_root_after_reopen() {
        let tmp = NamedTempFile::new().unwrap();
        let path = tmp.path().to_path_buf();

        let storage = JsonlSessionStorage::create(
            path.clone(),
            "/cwd".to_string(),
            "sess4".to_string(),
            None,
        )
        .await
        .unwrap();
        storage.append_entry(msg_entry("a", None)).await.unwrap();
        storage
            .append_entry(msg_entry("b", Some("a")))
            .await
            .unwrap();
        storage
            .append_entry(msg_entry("c", Some("b")))
            .await
            .unwrap();

        let storage2 = JsonlSessionStorage::open(path.clone()).await.unwrap();
        let path_entries = storage2.get_path_to_root(Some("c")).await.unwrap();
        assert_eq!(path_entries.len(), 3);
        assert_eq!(path_entries[0].base.id, "a");
        assert_eq!(path_entries[2].base.id, "c");
    }

    #[tokio::test]
    async fn open_skips_malformed_lines_and_loads_valid_entries() {
        // A file with a valid header + a valid entry + one garbage line + another
        // valid entry. On reopen the two valid entries must load and the garbage
        // line must be skipped (per pi: log + skip malformed lines).
        let tmp = NamedTempFile::new().unwrap();
        let path = tmp.path().to_path_buf();

        // Build the file by hand so we control the exact (malformed) middle line.
        let header = SessionHeader {
            type_: "session".to_string(),
            version: 3,
            id: "sess_malformed".to_string(),
            timestamp: now_timestamp(),
            cwd: "/cwd".to_string(),
            parent_session: None,
        };
        let entry_a = msg_entry("a", None);
        let entry_b = msg_entry("b", Some("a"));
        let contents = format!(
            "{}\n{}\n{}\n{}\n",
            serde_json::to_string(&header).unwrap(),
            serde_json::to_string(&entry_a).unwrap(),
            "this is not valid json at all }{",
            serde_json::to_string(&entry_b).unwrap(),
        );
        tokio::fs::write(&path, contents).await.unwrap();

        let storage = JsonlSessionStorage::open(path.clone()).await.unwrap();
        let entries = storage.get_entries().await.unwrap();
        // Only the two valid entries survive; the garbage line was skipped.
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].base.id, "a");
        assert_eq!(entries[1].base.id, "b");
        // Leaf tracks the last valid entry seen.
        assert_eq!(storage.get_leaf_id().await.unwrap(), Some("b".to_string()));
    }

    #[tokio::test]
    async fn load_metadata_reads_header_only() {
        let tmp = NamedTempFile::new().unwrap();
        let path = tmp.path().to_path_buf();

        JsonlSessionStorage::create(
            path.clone(),
            "/my/cwd".to_string(),
            "meta_sess".to_string(),
            None,
        )
        .await
        .unwrap();

        let meta = JsonlSessionStorage::load_metadata(path.clone())
            .await
            .unwrap();
        assert_eq!(meta.id, "meta_sess");
        assert_eq!(meta.cwd, "/my/cwd");
    }
}
