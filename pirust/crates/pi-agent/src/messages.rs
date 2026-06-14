//! Agent transcript message types, ported from pi-agent-core's
//! `harness/messages.ts` + `types.ts` (`AgentMessage` / `CustomAgentMessages`).
//!
//! Until Phase 8 `AgentMessage` was a type alias for [`pi_ai::Message`]. pi's real
//! `AgentMessage` is the union of the three LLM messages (`user`/`assistant`/
//! `toolResult`) PLUS app-defined custom messages. pi-agent-core's harness defines
//! four such custom messages (`bashExecution`/`custom`/`branchSummary`/
//! `compactionSummary`) used by compaction and branch summaries.
//!
//! Wire format: a single role-tagged enum (`#[serde(tag = "role")]`). The three LLM
//! variants wrap the exact same `pi_ai` structs and serialize byte-for-byte the same
//! as [`pi_ai::Message`], so existing on-disk session JSONL stays compatible. The
//! four custom variants serialize with camelCase fields, matching `messages.ts`.

use pi_ai::{AssistantMessage, Content, Message, ToolResultMessage, UserMessage};
use serde::{Deserialize, Serialize};
use serde_json::Value;

// ---------------------------------------------------------------------------
// Summary prefix/suffix constants (ports of messages.ts:4–17)
// ---------------------------------------------------------------------------

/// Wraps a compaction summary when converted to an LLM user message.
pub const COMPACTION_SUMMARY_PREFIX: &str =
    "The conversation history before this point was compacted into the following summary:\n\n<summary>\n";

/// Closes the compaction-summary `<summary>` block.
pub const COMPACTION_SUMMARY_SUFFIX: &str = "\n</summary>";

/// Wraps a branch summary when converted to an LLM user message.
pub const BRANCH_SUMMARY_PREFIX: &str =
    "The following is a summary of a branch that this conversation came back from:\n\n<summary>\n";

/// Closes the branch-summary `<summary>` block.
pub const BRANCH_SUMMARY_SUFFIX: &str = "</summary>";

// ---------------------------------------------------------------------------
// content: string | (TextContent | ImageContent)[]
// ---------------------------------------------------------------------------

/// A custom message's content: either a bare string or a list of content blocks.
///
/// Ports the TS `string | (TextContent | ImageContent)[]` union. Serialized
/// untagged so a JSON string round-trips to [`MessageContent::Text`] and a JSON
/// array to [`MessageContent::Blocks`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum MessageContent {
    Text(String),
    Blocks(Vec<Content>),
}

impl MessageContent {
    /// Normalize to content blocks (a bare string becomes a single text block).
    /// Mirrors `typeof m.content === "string" ? [{...}] : m.content` in `convertToLlm`.
    pub fn to_blocks(&self) -> Vec<Content> {
        match self {
            MessageContent::Text(s) => vec![Content::text(s.clone())],
            MessageContent::Blocks(b) => b.clone(),
        }
    }
}

// ---------------------------------------------------------------------------
// Custom message structs (ports of messages.ts:19–52)
// ---------------------------------------------------------------------------

/// A recorded shell execution shown to the model as a user message.
/// Ports `BashExecutionMessage`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BashExecutionMessage {
    pub command: String,
    pub output: String,
    /// `null`/absent when the command produced no exit code (e.g. cancelled).
    pub exit_code: Option<i64>,
    pub cancelled: bool,
    pub truncated: bool,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub full_output_path: Option<String>,
    pub timestamp: i64,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub exclude_from_context: Option<bool>,
}

/// An app-defined custom message. Ports `CustomMessage<T>`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CustomMessage {
    pub custom_type: String,
    pub content: MessageContent,
    pub display: bool,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub details: Option<Value>,
    pub timestamp: i64,
}

/// A summary of a branch the conversation came back from. Ports `BranchSummaryMessage`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BranchSummaryMessage {
    pub summary: String,
    pub from_id: String,
    pub timestamp: i64,
}

/// A summary of the conversation history compacted away. Ports `CompactionSummaryMessage`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CompactionSummaryMessage {
    pub summary: String,
    pub tokens_before: u64,
    pub timestamp: i64,
}

// ---------------------------------------------------------------------------
// AgentMessage: union of LLM + custom messages
// ---------------------------------------------------------------------------

/// A message in the agent transcript: the three LLM roles plus pi's four custom
/// roles. Ports pi's `AgentMessage` (`Message | CustomAgentMessages[...]`).
///
/// Role-tagged (`#[serde(tag = "role")]`). The `User`/`Assistant`/`ToolResult`
/// variants wrap the identical `pi_ai` structs and serialize exactly like
/// [`pi_ai::Message`], so session JSONL written before Phase 8 still parses.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "role", rename_all = "camelCase")]
pub enum AgentMessage {
    User(UserMessage),
    Assistant(AssistantMessage),
    ToolResult(ToolResultMessage),
    BashExecution(BashExecutionMessage),
    Custom(CustomMessage),
    BranchSummary(BranchSummaryMessage),
    CompactionSummary(CompactionSummaryMessage),
}

impl AgentMessage {
    /// Convenience constructor for a plain user-text message.
    /// Mirrors [`pi_ai::Message::user_text`].
    pub fn user_text(s: impl Into<String>) -> Self {
        AgentMessage::User(UserMessage {
            content: vec![Content::text(s)],
            timestamp: None,
        })
    }

    /// Borrow the underlying LLM [`Message`] for an LLM-role variant; `None` for
    /// custom variants. Used where only the three LLM roles are meaningful.
    pub fn as_llm(&self) -> Option<Message> {
        match self {
            AgentMessage::User(u) => Some(Message::User(u.clone())),
            AgentMessage::Assistant(a) => Some(Message::Assistant(a.clone())),
            AgentMessage::ToolResult(t) => Some(Message::ToolResult(t.clone())),
            _ => None,
        }
    }
}

impl From<Message> for AgentMessage {
    fn from(m: Message) -> Self {
        match m {
            Message::User(u) => AgentMessage::User(u),
            Message::Assistant(a) => AgentMessage::Assistant(a),
            Message::ToolResult(t) => AgentMessage::ToolResult(t),
        }
    }
}

impl From<&Message> for AgentMessage {
    fn from(m: &Message) -> Self {
        AgentMessage::from(m.clone())
    }
}

// ---------------------------------------------------------------------------
// Constructors (ports of messages.ts:81–118)
// ---------------------------------------------------------------------------

/// Parse an ISO-8601 timestamp string to epoch milliseconds, mirroring TS's
/// `new Date(timestamp).getTime()`. Falls back to 0 on parse failure (matching
/// JS `NaN` coercions being treated as absent by callers is impractical here; pi
/// always feeds valid `toISOString()` output).
pub fn iso_to_epoch_millis(timestamp: &str) -> i64 {
    parse_iso_millis(timestamp).unwrap_or(0)
}

/// Build a [`BranchSummaryMessage`]. Ports `createBranchSummaryMessage`.
pub fn create_branch_summary_message(
    summary: impl Into<String>,
    from_id: impl Into<String>,
    timestamp: &str,
) -> BranchSummaryMessage {
    BranchSummaryMessage {
        summary: summary.into(),
        from_id: from_id.into(),
        timestamp: iso_to_epoch_millis(timestamp),
    }
}

/// Build a [`CompactionSummaryMessage`]. Ports `createCompactionSummaryMessage`.
pub fn create_compaction_summary_message(
    summary: impl Into<String>,
    tokens_before: u64,
    timestamp: &str,
) -> CompactionSummaryMessage {
    CompactionSummaryMessage {
        summary: summary.into(),
        tokens_before,
        timestamp: iso_to_epoch_millis(timestamp),
    }
}

/// Build a [`CustomMessage`]. Ports `createCustomMessage`.
pub fn create_custom_message(
    custom_type: impl Into<String>,
    content: MessageContent,
    display: bool,
    details: Option<Value>,
    timestamp: &str,
) -> CustomMessage {
    CustomMessage {
        custom_type: custom_type.into(),
        content,
        display,
        details,
        timestamp: iso_to_epoch_millis(timestamp),
    }
}

/// Render a [`BashExecutionMessage`] as the user-facing text shown to the model.
/// Ports `bashExecutionToText` (messages.ts:63–79).
pub fn bash_execution_to_text(msg: &BashExecutionMessage) -> String {
    let mut text = format!("Ran `{}`\n", msg.command);
    if !msg.output.is_empty() {
        text.push_str(&format!("```\n{}\n```", msg.output));
    } else {
        text.push_str("(no output)");
    }
    if msg.cancelled {
        text.push_str("\n\n(command cancelled)");
    } else if let Some(code) = msg.exit_code {
        if code != 0 {
            text.push_str(&format!("\n\nCommand exited with code {code}"));
        }
    }
    if msg.truncated {
        if let Some(path) = &msg.full_output_path {
            text.push_str(&format!("\n\n[Output truncated. Full output: {path}]"));
        }
    }
    text
}

// ---------------------------------------------------------------------------
// Minimal ISO-8601 → epoch millis parser (no chrono dependency)
// ---------------------------------------------------------------------------

/// Parse `YYYY-MM-DDTHH:MM:SS(.mmm)?Z` to epoch milliseconds. Returns `None` on a
/// malformed string. Only supports the UTC `Z` form emitted by `now_timestamp()`
/// / JS `toISOString()`.
fn parse_iso_millis(s: &str) -> Option<i64> {
    let bytes = s.as_bytes();
    if bytes.len() < 20 || bytes[4] != b'-' || bytes[7] != b'-' || bytes[10] != b'T' {
        return None;
    }
    let year: i64 = s.get(0..4)?.parse().ok()?;
    let month: i64 = s.get(5..7)?.parse().ok()?;
    let day: i64 = s.get(8..10)?.parse().ok()?;
    let hour: i64 = s.get(11..13)?.parse().ok()?;
    let min: i64 = s.get(14..16)?.parse().ok()?;
    let sec: i64 = s.get(17..19)?.parse().ok()?;
    // Optional ".mmm" fractional seconds.
    let mut millis: i64 = 0;
    if bytes.get(19) == Some(&b'.') {
        let frac = s.get(20..23)?;
        millis = frac.parse().ok()?;
    }
    let days = days_from_civil(year, month, day);
    let total_secs = days * 86400 + hour * 3600 + min * 60 + sec;
    Some(total_secs * 1000 + millis)
}

/// Days since the Unix epoch for a civil (proleptic Gregorian) date.
/// Inverse of `days_to_ymd` in the session entry module (Howard Hinnant's algorithm).
fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let mp = if m > 2 { m - 3 } else { m + 9 };
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146097 + doe - 719468
}

#[cfg(test)]
mod tests {
    use super::*;
    use pi_ai::AssistantMessage;
    use serde_json::json;

    // ── LLM-variant wire compatibility with pi_ai::Message ───────────────────

    #[test]
    fn user_variant_serializes_identically_to_pi_ai_message() {
        let am = AgentMessage::user_text("hello");
        let llm = Message::user_text("hello");
        assert_eq!(
            serde_json::to_value(&am).unwrap(),
            serde_json::to_value(&llm).unwrap()
        );
    }

    #[test]
    fn assistant_variant_round_trips() {
        let am = AgentMessage::Assistant(AssistantMessage::text("hi"));
        let json = serde_json::to_string(&am).unwrap();
        assert!(json.contains("\"role\":\"assistant\""), "json={json}");
        let back: AgentMessage = serde_json::from_str(&json).unwrap();
        assert_eq!(back, am);
    }

    #[test]
    fn from_message_maps_llm_roles() {
        assert_eq!(
            AgentMessage::from(Message::user_text("x")),
            AgentMessage::user_text("x")
        );
    }

    #[test]
    fn as_llm_is_some_for_llm_roles_none_for_custom() {
        assert!(AgentMessage::user_text("x").as_llm().is_some());
        let custom = AgentMessage::Custom(create_custom_message(
            "note",
            MessageContent::Text("hi".into()),
            true,
            None,
            "2024-01-01T00:00:00.000Z",
        ));
        assert!(custom.as_llm().is_none());
    }

    // ── custom-variant round trips with the right role tag ───────────────────

    #[test]
    fn bash_execution_round_trips_with_role_tag() {
        let msg = AgentMessage::BashExecution(BashExecutionMessage {
            command: "ls".into(),
            output: "file.txt".into(),
            exit_code: Some(0),
            cancelled: false,
            truncated: false,
            full_output_path: None,
            timestamp: 1700000000000,
            exclude_from_context: None,
        });
        let value = serde_json::to_value(&msg).unwrap();
        assert_eq!(value["role"], "bashExecution");
        assert_eq!(value["command"], "ls");
        assert_eq!(value["exitCode"], 0);
        // optional fields absent
        assert!(value.get("fullOutputPath").is_none());
        assert!(value.get("excludeFromContext").is_none());
        let back: AgentMessage = serde_json::from_value(value).unwrap();
        assert_eq!(back, msg);
    }

    #[test]
    fn custom_message_round_trips_with_string_content() {
        let msg = AgentMessage::Custom(create_custom_message(
            "artifact",
            MessageContent::Text("body".into()),
            true,
            Some(json!({ "k": 1 })),
            "2024-01-02T03:04:05.678Z",
        ));
        let value = serde_json::to_value(&msg).unwrap();
        assert_eq!(value["role"], "custom");
        assert_eq!(value["customType"], "artifact");
        assert_eq!(value["content"], "body");
        assert_eq!(value["display"], true);
        let back: AgentMessage = serde_json::from_value(value).unwrap();
        assert_eq!(back, msg);
    }

    #[test]
    fn custom_message_round_trips_with_block_content() {
        let msg = AgentMessage::Custom(CustomMessage {
            custom_type: "art".into(),
            content: MessageContent::Blocks(vec![Content::text("a")]),
            display: false,
            details: None,
            timestamp: 1,
        });
        let value = serde_json::to_value(&msg).unwrap();
        assert!(value["content"].is_array(), "value={value}");
        let back: AgentMessage = serde_json::from_value(value).unwrap();
        assert_eq!(back, msg);
    }

    #[test]
    fn branch_summary_round_trips_with_role_tag() {
        let msg = AgentMessage::BranchSummary(create_branch_summary_message(
            "did x",
            "abc12345",
            "2024-01-01T00:00:00.000Z",
        ));
        let value = serde_json::to_value(&msg).unwrap();
        assert_eq!(value["role"], "branchSummary");
        assert_eq!(value["fromId"], "abc12345");
        assert_eq!(value["summary"], "did x");
        let back: AgentMessage = serde_json::from_value(value).unwrap();
        assert_eq!(back, msg);
    }

    #[test]
    fn compaction_summary_round_trips_with_role_tag() {
        let msg = AgentMessage::CompactionSummary(create_compaction_summary_message(
            "compacted",
            4321,
            "2024-01-01T00:00:00.000Z",
        ));
        let value = serde_json::to_value(&msg).unwrap();
        assert_eq!(value["role"], "compactionSummary");
        assert_eq!(value["tokensBefore"], 4321);
        let back: AgentMessage = serde_json::from_value(value).unwrap();
        assert_eq!(back, msg);
    }

    // ── timestamp conversion ─────────────────────────────────────────────────

    #[test]
    fn iso_to_epoch_millis_matches_known_value() {
        // 2024-01-01T00:00:00.000Z == 1704067200000 ms
        assert_eq!(
            iso_to_epoch_millis("2024-01-01T00:00:00.000Z"),
            1704067200000
        );
        // epoch
        assert_eq!(iso_to_epoch_millis("1970-01-01T00:00:00.000Z"), 0);
        // with fractional millis
        assert_eq!(iso_to_epoch_millis("1970-01-01T00:00:01.500Z"), 1500);
    }

    // ── bash_execution_to_text fidelity ──────────────────────────────────────

    #[test]
    fn bash_execution_to_text_with_output_and_nonzero_exit() {
        let msg = BashExecutionMessage {
            command: "false".into(),
            output: "oops".into(),
            exit_code: Some(1),
            cancelled: false,
            truncated: false,
            full_output_path: None,
            timestamp: 0,
            exclude_from_context: None,
        };
        let text = bash_execution_to_text(&msg);
        assert_eq!(
            text,
            "Ran `false`\n```\noops\n```\n\nCommand exited with code 1"
        );
    }

    #[test]
    fn bash_execution_to_text_no_output_and_cancelled_and_truncated() {
        let msg = BashExecutionMessage {
            command: "sleep".into(),
            output: String::new(),
            exit_code: None,
            cancelled: true,
            truncated: true,
            full_output_path: Some("/tmp/out".into()),
            timestamp: 0,
            exclude_from_context: None,
        };
        let text = bash_execution_to_text(&msg);
        assert_eq!(
            text,
            "Ran `sleep`\n(no output)\n\n(command cancelled)\n\n[Output truncated. Full output: /tmp/out]"
        );
    }
}
