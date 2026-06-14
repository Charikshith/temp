//! In-memory session storage backend.
//! Faithfully ports `InMemorySessionStorage` from `memory-storage.ts`.

use std::collections::{HashMap, HashSet};
use std::sync::Mutex;

use async_trait::async_trait;

use super::entry::{
    generate_entry_id, now_timestamp, EntryBase, EntryKind, SessionEntry, SessionError,
    SessionMetadata,
};
use super::storage::SessionStorage;

struct Inner {
    entries: Vec<SessionEntry>,
    by_id: HashMap<String, SessionEntry>,
    /// Latest non-None label per target-id (mirrors `labelsById` in TS).
    labels_by_id: HashMap<String, String>,
    /// The current leaf (the id of the latest non-leaf entry, or the target of the latest leaf entry).
    leaf_id: Option<String>,
}

impl Inner {
    fn new(entries: Vec<SessionEntry>) -> Self {
        let by_id: HashMap<String, SessionEntry> = entries
            .iter()
            .map(|e| (e.base.id.clone(), e.clone()))
            .collect();
        let mut labels_by_id = HashMap::new();
        let mut leaf_id: Option<String> = None;
        for e in &entries {
            update_label_cache(&mut labels_by_id, e);
            leaf_id = leaf_id_after_entry(e);
        }
        Inner {
            entries,
            by_id,
            labels_by_id,
            leaf_id,
        }
    }

    fn existing_ids(&self) -> HashSet<String> {
        self.by_id.keys().cloned().collect()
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

/// Returns the leaf pointer after appending `entry`.
/// Mirrors `leafIdAfterEntry` in TS: if it's a `leaf`, return its `targetId`; otherwise return the entry's own id.
fn leaf_id_after_entry(entry: &SessionEntry) -> Option<String> {
    match &entry.kind {
        EntryKind::Leaf { target_id } => target_id.clone(),
        _ => Some(entry.base.id.clone()),
    }
}

/// In-memory `SessionStorage` — no persistence.
pub struct MemorySessionStorage {
    inner: Mutex<Inner>,
    metadata: SessionMetadata,
}

impl MemorySessionStorage {
    /// Create with optional initial entries and optional metadata override.
    pub fn new(
        entries: Option<Vec<SessionEntry>>,
        metadata: Option<SessionMetadata>,
    ) -> Result<Self, SessionError> {
        let entries = entries.unwrap_or_default();
        let inner = Inner::new(entries);
        // Validate: if we ended up with a non-None leaf, it must be in by_id
        if let Some(ref lid) = inner.leaf_id {
            if !inner.by_id.contains_key(lid) {
                return Err(SessionError::InvalidSession(format!(
                    "Entry {} not found",
                    lid
                )));
            }
        }
        let metadata = metadata.unwrap_or_else(|| SessionMetadata {
            id: uuid::Uuid::new_v4().to_string(),
            created_at: now_timestamp(),
        });
        Ok(Self {
            inner: Mutex::new(inner),
            metadata,
        })
    }
}

#[async_trait]
impl SessionStorage for MemorySessionStorage {
    type Metadata = SessionMetadata;

    fn id(&self) -> &str {
        &self.metadata.id
    }

    async fn get_metadata(&self) -> SessionMetadata {
        self.metadata.clone()
    }

    async fn get_leaf_id(&self) -> Result<Option<String>, SessionError> {
        let inner = self.inner.lock().unwrap();
        if let Some(ref lid) = inner.leaf_id {
            if !inner.by_id.contains_key(lid) {
                return Err(SessionError::InvalidSession(format!(
                    "Entry {} not found",
                    lid
                )));
            }
        }
        Ok(inner.leaf_id.clone())
    }

    async fn set_leaf_id(&self, leaf_id: Option<String>) -> Result<(), SessionError> {
        let mut inner = self.inner.lock().unwrap();
        if let Some(ref lid) = leaf_id {
            if !inner.by_id.contains_key(lid) {
                return Err(SessionError::NotFound(format!("Entry {} not found", lid)));
            }
        }
        let new_id = generate_entry_id(&inner.existing_ids());
        let entry = SessionEntry {
            base: EntryBase {
                id: new_id.clone(),
                parent_id: inner.leaf_id.clone(),
                timestamp: now_timestamp(),
            },
            kind: EntryKind::Leaf {
                target_id: leaf_id.clone(),
            },
        };
        inner.entries.push(entry.clone());
        inner.by_id.insert(new_id, entry);
        inner.leaf_id = leaf_id;
        Ok(())
    }

    async fn create_entry_id(&self) -> String {
        let inner = self.inner.lock().unwrap();
        generate_entry_id(&inner.existing_ids())
    }

    async fn append_entry(&self, entry: SessionEntry) -> Result<(), SessionError> {
        let mut inner = self.inner.lock().unwrap();
        update_label_cache(&mut inner.labels_by_id, &entry);
        inner.leaf_id = leaf_id_after_entry(&entry);
        inner.by_id.insert(entry.base.id.clone(), entry.clone());
        inner.entries.push(entry);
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
                .ok_or_else(|| SessionError::NotFound(format!("Entry {} not found", current_id)))?
                .clone();
            let parent_id = entry.base.parent_id.clone();
            path.push(entry);
            match parent_id {
                None => break,
                Some(pid) => {
                    if !inner.by_id.contains_key(&pid) {
                        return Err(SessionError::InvalidSession(format!(
                            "Entry {} not found",
                            pid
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

    fn make_entry(id: &str, parent_id: Option<&str>, kind: EntryKind) -> SessionEntry {
        SessionEntry {
            base: EntryBase {
                id: id.to_string(),
                parent_id: parent_id.map(|s| s.to_string()),
                timestamp: now_timestamp(),
            },
            kind,
        }
    }

    fn msg_entry(id: &str, parent_id: Option<&str>) -> SessionEntry {
        make_entry(
            id,
            parent_id,
            EntryKind::Message {
                message: AgentMessage::user_text("hi"),
            },
        )
    }

    #[tokio::test]
    async fn append_chain_and_get_path_to_root() {
        let storage = MemorySessionStorage::new(None, None).unwrap();

        let a = msg_entry("a", None);
        let b = msg_entry("b", Some("a"));
        let c = msg_entry("c", Some("b"));

        storage.append_entry(a.clone()).await.unwrap();
        storage.append_entry(b.clone()).await.unwrap();
        storage.append_entry(c.clone()).await.unwrap();

        // leaf_id should be "c" (latest appended non-leaf)
        assert_eq!(storage.get_leaf_id().await.unwrap(), Some("c".to_string()));

        let path = storage.get_path_to_root(Some("c")).await.unwrap();
        assert_eq!(path.len(), 3);
        assert_eq!(path[0].base.id, "a");
        assert_eq!(path[1].base.id, "b");
        assert_eq!(path[2].base.id, "c");
    }

    #[tokio::test]
    async fn set_leaf_id_changes_leaf() {
        let storage = MemorySessionStorage::new(None, None).unwrap();
        let a = msg_entry("a", None);
        let b = msg_entry("b", Some("a"));
        let c = msg_entry("c", Some("b"));
        storage.append_entry(a).await.unwrap();
        storage.append_entry(b).await.unwrap();
        storage.append_entry(c).await.unwrap();

        // Move leaf back to "b"
        storage.set_leaf_id(Some("b".to_string())).await.unwrap();
        assert_eq!(storage.get_leaf_id().await.unwrap(), Some("b".to_string()));

        // Path to root from current leaf
        let path = storage.get_path_to_root(Some("b")).await.unwrap();
        assert_eq!(path.len(), 2);
        assert_eq!(path[0].base.id, "a");
        assert_eq!(path[1].base.id, "b");
    }

    #[tokio::test]
    async fn find_entries_filters_by_type() {
        let storage = MemorySessionStorage::new(None, None).unwrap();
        storage.append_entry(msg_entry("a", None)).await.unwrap();
        storage
            .append_entry(make_entry(
                "m",
                Some("a"),
                EntryKind::ModelChange {
                    provider: "anthropic".to_string(),
                    model_id: "claude-3".to_string(),
                },
            ))
            .await
            .unwrap();
        storage
            .append_entry(msg_entry("b", Some("m")))
            .await
            .unwrap();

        let messages = storage.find_entries("message").await.unwrap();
        assert_eq!(messages.len(), 2);
        let model_changes = storage.find_entries("model_change").await.unwrap();
        assert_eq!(model_changes.len(), 1);
    }

    #[tokio::test]
    async fn get_label_reflects_latest_label_entry() {
        let storage = MemorySessionStorage::new(None, None).unwrap();
        storage.append_entry(msg_entry("a", None)).await.unwrap();

        // Set label
        storage
            .append_entry(make_entry(
                "lbl1",
                Some("a"),
                EntryKind::Label {
                    target_id: "a".to_string(),
                    label: Some("first".to_string()),
                },
            ))
            .await
            .unwrap();
        assert_eq!(
            storage.get_label("a").await.unwrap(),
            Some("first".to_string())
        );

        // Override label
        storage
            .append_entry(make_entry(
                "lbl2",
                Some("lbl1"),
                EntryKind::Label {
                    target_id: "a".to_string(),
                    label: Some("second".to_string()),
                },
            ))
            .await
            .unwrap();
        assert_eq!(
            storage.get_label("a").await.unwrap(),
            Some("second".to_string())
        );

        // Clear label
        storage
            .append_entry(make_entry(
                "lbl3",
                Some("lbl2"),
                EntryKind::Label {
                    target_id: "a".to_string(),
                    label: None,
                },
            ))
            .await
            .unwrap();
        assert_eq!(storage.get_label("a").await.unwrap(), None);
    }

    #[tokio::test]
    async fn get_entry_by_id() {
        let storage = MemorySessionStorage::new(None, None).unwrap();
        storage.append_entry(msg_entry("a", None)).await.unwrap();
        let e = storage.get_entry("a").await.unwrap();
        assert!(e.is_some());
        assert_eq!(e.unwrap().base.id, "a");
        assert!(storage.get_entry("missing").await.unwrap().is_none());
    }
}
