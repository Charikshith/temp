//! Core LLM data types, ported from pi-ai's `types.ts`.
//! Field names serialize as camelCase to stay close to pi's on-the-wire shapes.

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Normalized reasoning effort level (pi's thinking ladder).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum ThinkingLevel {
    #[default]
    Off,
    Minimal,
    Low,
    Medium,
    High,
    XHigh,
}

/// Why the model stopped generating.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum StopReason {
    EndTurn,
    MaxTokens,
    ToolUse,
    StopSequence,
    Aborted,
    Error,
}

/// Token accounting for one assistant turn.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Usage {
    #[serde(default)]
    pub input: u64,
    #[serde(default)]
    pub output: u64,
    #[serde(default)]
    pub cache_read: u64,
    #[serde(default)]
    pub cache_write: u64,
}

/// A model's request to call a tool.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments: Value,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub thought_signature: Option<String>,
}

/// A single content block within a message.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "camelCase")]
pub enum Content {
    Text {
        text: String,
        #[serde(skip_serializing_if = "Option::is_none", default)]
        text_signature: Option<String>,
    },
    Image {
        data: String,
        mime_type: String,
    },
    Thinking {
        thinking: String,
        #[serde(skip_serializing_if = "Option::is_none", default)]
        thinking_signature: Option<String>,
        #[serde(default)]
        redacted: bool,
    },
    ToolCall(ToolCall),
}

impl Content {
    pub fn text(s: impl Into<String>) -> Self {
        Content::Text {
            text: s.into(),
            text_signature: None,
        }
    }
}

/// A message in the conversation. Internally tagged by `role`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "role", rename_all = "camelCase")]
pub enum Message {
    User(UserMessage),
    Assistant(AssistantMessage),
    ToolResult(ToolResultMessage),
}

impl Message {
    /// Convenience constructor for a plain user-text message.
    pub fn user_text(s: impl Into<String>) -> Self {
        Message::User(UserMessage {
            content: vec![Content::text(s)],
            timestamp: None,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UserMessage {
    pub content: Vec<Content>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub timestamp: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AssistantMessage {
    pub content: Vec<Content>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub model: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub provider: Option<String>,
    #[serde(default)]
    pub usage: Usage,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub stop_reason: Option<StopReason>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub timestamp: Option<String>,
}

impl AssistantMessage {
    /// Convenience constructor for a plain assistant-text message.
    pub fn text(s: impl Into<String>) -> Self {
        AssistantMessage {
            content: vec![Content::text(s)],
            model: None,
            provider: None,
            usage: Usage::default(),
            stop_reason: Some(StopReason::EndTurn),
            timestamp: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ToolResultMessage {
    pub tool_call_id: String,
    pub tool_name: String,
    pub content: Vec<Content>,
    #[serde(default)]
    pub is_error: bool,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub timestamp: Option<String>,
}

/// A slim model descriptor. Expanded when the real `ai` package is ported.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Model {
    pub id: String,
    pub provider: String,
    #[serde(default)]
    pub context_window: u32,
    #[serde(default)]
    pub max_tokens: u32,
    #[serde(default)]
    pub supports_thinking: bool,
    #[serde(default)]
    pub supports_images: bool,
}

/// The JSON-schema description of a tool that the provider sends to the model.
/// (Distinct from the agent's executable tool, which is defined in `pi-agent`.)
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolSchema {
    pub name: String,
    pub description: String,
    pub parameters: Value,
}

/// Everything the provider needs about the conversation for one request.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Context {
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub system: Option<String>,
    pub messages: Vec<Message>,
    #[serde(default)]
    pub tools: Vec<ToolSchema>,
}

/// Runtime knobs for a stream request. Not serialized (runtime-only).
#[derive(Debug, Clone)]
pub struct StreamOptions {
    pub max_tokens: u32,
    pub thinking_level: ThinkingLevel,
    pub temperature: Option<f32>,
}

impl Default for StreamOptions {
    fn default() -> Self {
        StreamOptions {
            max_tokens: 4096,
            thinking_level: ThinkingLevel::Off,
            temperature: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn user_message_serializes_with_role_and_type_tags() {
        let msg = Message::user_text("hello");
        let value = serde_json::to_value(&msg).unwrap();
        assert_eq!(
            value,
            json!({
                "role": "user",
                "content": [{ "type": "text", "text": "hello" }]
            })
        );
    }

    #[test]
    fn message_round_trips_through_json() {
        let msg = Message::user_text("round trip");
        let encoded = serde_json::to_string(&msg).unwrap();
        let decoded: Message = serde_json::from_str(&encoded).unwrap();
        assert_eq!(msg, decoded);
    }

    #[test]
    fn tool_call_content_carries_type_tag() {
        let content = Content::ToolCall(ToolCall {
            id: "call_1".into(),
            name: "read".into(),
            arguments: json!({ "path": "a.txt" }),
            thought_signature: None,
        });
        let value = serde_json::to_value(&content).unwrap();
        assert_eq!(value["type"], "toolCall");
        assert_eq!(value["name"], "read");
        assert_eq!(value["arguments"]["path"], "a.txt");
    }

    #[test]
    fn thinking_level_serializes_camel_case() {
        assert_eq!(
            serde_json::to_string(&ThinkingLevel::XHigh).unwrap(),
            "\"xHigh\""
        );
    }

    #[test]
    fn assistant_message_omits_none_fields() {
        // Wrap in Message to pick up the "role" tag from the internally-tagged enum.
        let msg = Message::Assistant(AssistantMessage::text("hi"));
        let value = serde_json::to_value(&msg).unwrap();
        assert_eq!(value["role"], "assistant");
        assert!(value.get("model").is_none(), "None model must be omitted");
        assert_eq!(value["stopReason"], "endTurn");
    }
}
