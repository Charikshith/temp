//! Session entry types: the flat tagged enum that maps to pi's on-disk JSONL wire format.
//!
//! Wire format rules (matching TypeScript pi):
//!   - `type` tag is snake_case  (e.g. `"model_change"`, `"thinking_level_change"`)
//!   - non-tag fields are camelCase (e.g. `"parentId"`, `"modelId"`, `"firstKeptEntryId"`)
//!
//! We achieve this with:
//!   - `EntryBase` (camelCase via `rename_all = "camelCase"`) flattened into `SessionEntry`
//!   - `EntryKind` (`tag = "type"`, `rename_all = "snake_case"`) + per-variant field renames
//!     because serde < 1.0.217 does not support `rename_all_fields` on internally-tagged enums;
//!     we use `#[serde(rename = "camelCase")]` per field instead.

use serde::{Deserialize, Serialize};

use crate::types::AgentMessage;

/// Common header shared by every session tree entry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EntryBase {
    pub id: String,
    /// `null` for root entries.
    pub parent_id: Option<String>,
    pub timestamp: String,
}

/// Discriminated variant payload.  The `type` tag is serialized as snake_case.
/// Field names use explicit `#[serde(rename)]` to produce camelCase in JSON,
/// because `rename_all_fields` is not yet available on internally-tagged enums.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum EntryKind {
    Message {
        message: AgentMessage,
    },
    ThinkingLevelChange {
        #[serde(rename = "thinkingLevel")]
        thinking_level: String,
    },
    ModelChange {
        provider: String,
        #[serde(rename = "modelId")]
        model_id: String,
    },
    ActiveToolsChange {
        #[serde(rename = "activeToolNames")]
        active_tool_names: Vec<String>,
    },
    Compaction {
        summary: String,
        #[serde(rename = "firstKeptEntryId")]
        first_kept_entry_id: String,
        #[serde(rename = "tokensBefore")]
        tokens_before: u64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        details: Option<serde_json::Value>,
        #[serde(rename = "fromHook", default, skip_serializing_if = "Option::is_none")]
        from_hook: Option<bool>,
    },
    BranchSummary {
        #[serde(rename = "fromId")]
        from_id: String,
        summary: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        details: Option<serde_json::Value>,
        #[serde(rename = "fromHook", default, skip_serializing_if = "Option::is_none")]
        from_hook: Option<bool>,
    },
    Custom {
        #[serde(rename = "customType")]
        custom_type: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        data: Option<serde_json::Value>,
    },
    CustomMessage {
        #[serde(rename = "customType")]
        custom_type: String,
        content: serde_json::Value,
        display: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        details: Option<serde_json::Value>,
    },
    Label {
        #[serde(rename = "targetId")]
        target_id: String,
        label: Option<String>,
    },
    SessionInfo {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        name: Option<String>,
    },
    /// Records the active leaf of the session tree.
    Leaf {
        #[serde(rename = "targetId")]
        target_id: Option<String>,
    },
}

/// A flattened session entry: `base` fields + `kind` variant tag+fields all in the same JSON object.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionEntry {
    #[serde(flatten)]
    pub base: EntryBase,
    #[serde(flatten)]
    pub kind: EntryKind,
}

impl SessionEntry {
    /// Convenience: the entry's `type` tag string (mirrors TS `entry.type`).
    pub fn entry_type(&self) -> &'static str {
        match &self.kind {
            EntryKind::Message { .. } => "message",
            EntryKind::ThinkingLevelChange { .. } => "thinking_level_change",
            EntryKind::ModelChange { .. } => "model_change",
            EntryKind::ActiveToolsChange { .. } => "active_tools_change",
            EntryKind::Compaction { .. } => "compaction",
            EntryKind::BranchSummary { .. } => "branch_summary",
            EntryKind::Custom { .. } => "custom",
            EntryKind::CustomMessage { .. } => "custom_message",
            EntryKind::Label { .. } => "label",
            EntryKind::SessionInfo { .. } => "session_info",
            EntryKind::Leaf { .. } => "leaf",
        }
    }
}

// ── value types ──────────────────────────────────────────────────────────────

/// The reduced live context derived from a session branch.
pub struct SessionContext {
    pub messages: Vec<AgentMessage>,
    /// Default: `"off"`.
    pub thinking_level: String,
    pub model: Option<ModelRef>,
    pub active_tool_names: Option<Vec<String>>,
}

/// A provider + model pair extracted from a `model_change` entry or an assistant message.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelRef {
    pub provider: String,
    pub model_id: String,
}

/// Base session metadata (in-memory).
#[derive(Debug, Clone, PartialEq)]
pub struct SessionMetadata {
    pub id: String,
    pub created_at: String,
}

/// Extended metadata for JSONL-backed sessions.
#[derive(Debug, Clone, PartialEq)]
pub struct JsonlSessionMetadata {
    pub id: String,
    pub created_at: String,
    pub cwd: String,
    pub path: String,
    pub parent_session_path: Option<String>,
}

// ── error ─────────────────────────────────────────────────────────────────────

#[derive(Debug, thiserror::Error)]
pub enum SessionError {
    #[error("not found: {0}")]
    NotFound(String),
    #[error("invalid session: {0}")]
    InvalidSession(String),
    #[error("invalid entry: {0}")]
    InvalidEntry(String),
    #[error("invalid fork target: {0}")]
    InvalidForkTarget(String),
    #[error("storage error: {0}")]
    Storage(String),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
}

// ── helpers to build a current timestamp string ───────────────────────────────

/// Returns an ISO-8601-ish UTC timestamp string (millisecond precision).
/// Format: `YYYY-MM-DDTHH:MM:SS.mmmZ`  — matches `new Date().toISOString()`.
pub fn now_timestamp() -> String {
    use std::time::{SystemTime, UNIX_EPOCH};
    let ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis();
    let secs = ms / 1000;
    let millis = ms % 1000;
    // convert epoch seconds → date/time components (no external dep)
    let s = secs as u64;
    let days = s / 86400;
    let rem = s % 86400;
    let h = rem / 3600;
    let m = (rem % 3600) / 60;
    let sec = rem % 60;
    // Gregorian calendar from epoch days (Jan 1 1970)
    let (year, month, day) = days_to_ymd(days);
    format!(
        "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}.{:03}Z",
        year, month, day, h, m, sec, millis
    )
}

fn days_to_ymd(mut days: u64) -> (u64, u64, u64) {
    // Shift to 1 Mar 0000 era to simplify leap-year arithmetic
    days += 719468;
    let era = days / 146097;
    let doe = days % 146097; // day of era [0, 146096]
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365; // year of era
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // day of year starting from March 1
    let mp = (5 * doy + 2) / 153; // month (March=0)
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    (y, m, d)
}

// ── generate short entry id (mirroring TS: uuidv7 sliced to 8 chars) ─────────

/// Generate an 8-char entry id that is not yet in `existing`.
pub fn generate_entry_id(existing: &std::collections::HashSet<String>) -> String {
    for _ in 0..100 {
        let full = uuid::Uuid::new_v4().to_string().replace('-', "");
        let id = full[..8].to_string();
        if !existing.contains(&id) {
            return id;
        }
    }
    uuid::Uuid::new_v4().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::AgentMessage;

    fn make_base(id: &str, parent_id: Option<&str>) -> EntryBase {
        EntryBase {
            id: id.to_string(),
            parent_id: parent_id.map(|s| s.to_string()),
            timestamp: "2024-01-01T00:00:00.000Z".to_string(),
        }
    }

    fn make_entry(id: &str, parent_id: Option<&str>, kind: EntryKind) -> SessionEntry {
        SessionEntry {
            base: make_base(id, parent_id),
            kind,
        }
    }

    // ── wire format tests ────────────────────────────────────────────────────

    #[test]
    fn message_entry_round_trips_and_has_correct_wire_shape() {
        let msg = AgentMessage::user_text("hello");
        let entry = make_entry(
            "abc12345",
            None,
            EntryKind::Message {
                message: msg.clone(),
            },
        );
        let json = serde_json::to_string(&entry).unwrap();
        // type tag
        assert!(json.contains("\"type\":\"message\""), "json={json}");
        // base fields camelCase
        assert!(json.contains("\"id\":\"abc12345\""), "json={json}");
        assert!(json.contains("\"parentId\":null"), "json={json}");
        assert!(json.contains("\"timestamp\":"), "json={json}");
        // round-trip
        let back: SessionEntry = serde_json::from_str(&json).unwrap();
        assert_eq!(back, entry);
    }

    #[test]
    fn model_change_has_snake_case_type_and_camel_case_fields() {
        let entry = make_entry(
            "id001",
            Some("id000"),
            EntryKind::ModelChange {
                provider: "anthropic".to_string(),
                model_id: "claude-3-5-sonnet".to_string(),
            },
        );
        let json = serde_json::to_string(&entry).unwrap();
        assert!(json.contains("\"type\":\"model_change\""), "json={json}");
        assert!(json.contains("\"parentId\":\"id000\""), "json={json}");
        assert!(
            json.contains("\"modelId\":\"claude-3-5-sonnet\""),
            "json={json}"
        );
        // round-trip
        let back: SessionEntry = serde_json::from_str(&json).unwrap();
        assert_eq!(back, entry);
    }

    #[test]
    fn compaction_entry_has_correct_wire_fields() {
        let entry = make_entry(
            "cid1",
            Some("prev"),
            EntryKind::Compaction {
                summary: "summarized".to_string(),
                first_kept_entry_id: "kept1".to_string(),
                tokens_before: 1234,
                details: None,
                from_hook: Some(true),
            },
        );
        let json = serde_json::to_string(&entry).unwrap();
        assert!(json.contains("\"type\":\"compaction\""), "json={json}");
        assert!(
            json.contains("\"firstKeptEntryId\":\"kept1\""),
            "json={json}"
        );
        assert!(json.contains("\"tokensBefore\":1234"), "json={json}");
        assert!(json.contains("\"fromHook\":true"), "json={json}");
        // details:None is omitted
        assert!(
            !json.contains("\"details\""),
            "details should be absent: {json}"
        );
        let back: SessionEntry = serde_json::from_str(&json).unwrap();
        assert_eq!(back, entry);
    }

    #[test]
    fn leaf_entry_serializes_with_target_id() {
        let entry = make_entry(
            "leaf1",
            Some("prev"),
            EntryKind::Leaf {
                target_id: Some("node5".to_string()),
            },
        );
        let json = serde_json::to_string(&entry).unwrap();
        assert!(json.contains("\"type\":\"leaf\""), "json={json}");
        assert!(json.contains("\"targetId\":\"node5\""), "json={json}");
        let back: SessionEntry = serde_json::from_str(&json).unwrap();
        assert_eq!(back, entry);
    }

    #[test]
    fn leaf_entry_null_target_id_round_trips() {
        let entry = make_entry("leaf0", None, EntryKind::Leaf { target_id: None });
        let json = serde_json::to_string(&entry).unwrap();
        assert!(json.contains("\"targetId\":null"), "json={json}");
        let back: SessionEntry = serde_json::from_str(&json).unwrap();
        assert_eq!(back, entry);
    }

    #[test]
    fn thinking_level_change_wire_shape() {
        let entry = make_entry(
            "t1",
            None,
            EntryKind::ThinkingLevelChange {
                thinking_level: "high".to_string(),
            },
        );
        let json = serde_json::to_string(&entry).unwrap();
        assert!(
            json.contains("\"type\":\"thinking_level_change\""),
            "json={json}"
        );
        assert!(json.contains("\"thinkingLevel\":\"high\""), "json={json}");
        let back: SessionEntry = serde_json::from_str(&json).unwrap();
        assert_eq!(back, entry);
    }

    #[test]
    fn parent_id_none_serializes_as_null() {
        let entry = make_entry("x1", None, EntryKind::SessionInfo { name: None });
        let json = serde_json::to_string(&entry).unwrap();
        assert!(json.contains("\"parentId\":null"), "json={json}");
    }
}
