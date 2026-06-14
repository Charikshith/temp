//! `SessionStorage` trait — async, object-safe via associated `Metadata` type.

use std::sync::Arc;

use async_trait::async_trait;

use super::entry::{SessionEntry, SessionError};

/// Async storage backend for a single session.
///
/// Implementors: `MemorySessionStorage`, `JsonlSessionStorage`.
#[async_trait]
pub trait SessionStorage: Send + Sync {
    type Metadata: Clone + Send + Sync;

    /// The stable session id. Mirrors `SessionMetadata.id` (TS `metadata.id`),
    /// exposed directly so callers need not downcast the opaque `Metadata` type.
    fn id(&self) -> &str;

    async fn get_metadata(&self) -> Self::Metadata;
    async fn get_leaf_id(&self) -> Result<Option<String>, SessionError>;
    /// Persist a `leaf` entry recording the new active leaf (or `None` for root).
    async fn set_leaf_id(&self, leaf_id: Option<String>) -> Result<(), SessionError>;
    async fn create_entry_id(&self) -> String;
    async fn append_entry(&self, entry: SessionEntry) -> Result<(), SessionError>;
    async fn get_entry(&self, id: &str) -> Result<Option<SessionEntry>, SessionError>;
    async fn find_entries(&self, kind: &str) -> Result<Vec<SessionEntry>, SessionError>;
    async fn get_label(&self, id: &str) -> Result<Option<String>, SessionError>;
    /// Walk `parent_id` from `leaf_id` to root, return root→leaf order.
    /// `leaf_id = None` → empty vec.
    async fn get_path_to_root(
        &self,
        leaf_id: Option<&str>,
    ) -> Result<Vec<SessionEntry>, SessionError>;
    async fn get_entries(&self) -> Result<Vec<SessionEntry>, SessionError>;
}

/// Allow `Arc<S>` to be used wherever a `SessionStorage` is expected. This lets a
/// repository share a single backing store between the session it created and any
/// later `open`/`fork` of the same session (mirroring TS where the repo holds the
/// live `Session` instance).
#[async_trait]
impl<S: SessionStorage> SessionStorage for Arc<S> {
    type Metadata = S::Metadata;

    fn id(&self) -> &str {
        (**self).id()
    }
    async fn get_metadata(&self) -> Self::Metadata {
        (**self).get_metadata().await
    }
    async fn get_leaf_id(&self) -> Result<Option<String>, SessionError> {
        (**self).get_leaf_id().await
    }
    async fn set_leaf_id(&self, leaf_id: Option<String>) -> Result<(), SessionError> {
        (**self).set_leaf_id(leaf_id).await
    }
    async fn create_entry_id(&self) -> String {
        (**self).create_entry_id().await
    }
    async fn append_entry(&self, entry: SessionEntry) -> Result<(), SessionError> {
        (**self).append_entry(entry).await
    }
    async fn get_entry(&self, id: &str) -> Result<Option<SessionEntry>, SessionError> {
        (**self).get_entry(id).await
    }
    async fn find_entries(&self, kind: &str) -> Result<Vec<SessionEntry>, SessionError> {
        (**self).find_entries(kind).await
    }
    async fn get_label(&self, id: &str) -> Result<Option<String>, SessionError> {
        (**self).get_label(id).await
    }
    async fn get_path_to_root(
        &self,
        leaf_id: Option<&str>,
    ) -> Result<Vec<SessionEntry>, SessionError> {
        (**self).get_path_to_root(leaf_id).await
    }
    async fn get_entries(&self) -> Result<Vec<SessionEntry>, SessionError> {
        (**self).get_entries().await
    }
}
