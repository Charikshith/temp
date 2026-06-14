//! Message transformation: our pi-ai `Message`/`Context` → provider wire shapes.
//!
//! Port of `packages/ai/src/providers/transform-messages.ts` (image downgrade,
//! orphaned-tool-call synthetic results) and the per-provider conversion logic in
//! `anthropic.ts` / `openai-completions.ts`.

use pi_ai::{Content, Context, Message, ToolResultMessage};
use serde_json::{json, Value};

// ---------------------------------------------------------------------------
// Anthropic wire types (serde-serialisable)
// ---------------------------------------------------------------------------

/// One Anthropic `messages[]` entry.
#[derive(Debug, Clone, serde::Serialize)]
pub struct AnthropicMessage {
    pub role: &'static str,
    pub content: AnthropicContent,
}

#[derive(Debug, Clone, serde::Serialize)]
#[serde(untagged)]
pub enum AnthropicContent {
    Text(String),
    Blocks(Vec<AnthropicBlock>),
}

/// One Anthropic content block inside a message.
#[derive(Debug, Clone, serde::Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AnthropicBlock {
    Text {
        text: String,
    },
    Image {
        source: AnthropicImageSource,
    },
    Thinking {
        thinking: String,
        signature: String,
    },
    RedactedThinking {
        data: String,
    },
    ToolUse {
        id: String,
        name: String,
        input: Value,
    },
    ToolResult {
        tool_use_id: String,
        content: AnthropicToolResultContent,
        #[serde(skip_serializing_if = "Option::is_none")]
        is_error: Option<bool>,
    },
}

#[derive(Debug, Clone, serde::Serialize)]
#[serde(untagged)]
pub enum AnthropicToolResultContent {
    Text(String),
    Blocks(Vec<AnthropicBlock>),
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct AnthropicImageSource {
    #[serde(rename = "type")]
    pub source_type: &'static str,
    pub media_type: String,
    pub data: String,
}

/// One Anthropic tool definition sent in `params.tools`.
#[derive(Debug, Clone, serde::Serialize)]
pub struct AnthropicTool {
    pub name: String,
    pub description: String,
    pub input_schema: Value,
}

// ---------------------------------------------------------------------------
// OpenAI wire types
// ---------------------------------------------------------------------------

/// One OpenAI `messages[]` entry (serializes as a flat object with `role`).
#[derive(Debug, Clone, serde::Serialize)]
pub struct OpenAiMessage {
    pub role: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<OpenAiContent>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<OpenAiToolCall>>,
    /// Only for role="tool" messages.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    /// Only for role="tool" messages (some providers want the tool name).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

#[derive(Debug, Clone, serde::Serialize)]
#[serde(untagged)]
pub enum OpenAiContent {
    Text(String),
    Parts(Vec<OpenAiContentPart>),
}

#[derive(Debug, Clone, serde::Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum OpenAiContentPart {
    Text { text: String },
    ImageUrl { image_url: OpenAiImageUrl },
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct OpenAiImageUrl {
    pub url: String,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct OpenAiToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: &'static str,
    pub function: OpenAiFunctionCall,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct OpenAiFunctionCall {
    pub name: String,
    pub arguments: String,
}

/// One OpenAI tool definition sent in `params.tools`.
#[derive(Debug, Clone, serde::Serialize)]
pub struct OpenAiTool {
    #[serde(rename = "type")]
    pub kind: &'static str,
    pub function: OpenAiFunction,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct OpenAiFunction {
    pub name: String,
    pub description: String,
    pub parameters: Value,
    pub strict: bool,
}

// ---------------------------------------------------------------------------
// Common helper: collect consecutive toolResult messages
// ---------------------------------------------------------------------------

/// True if the message is a tool-result.
fn is_tool_result(m: &Message) -> bool {
    matches!(m, Message::ToolResult(_))
}

/// Returns the tool-result payload, panicking if the message is not a ToolResult.
fn as_tool_result(m: &Message) -> &ToolResultMessage {
    match m {
        Message::ToolResult(tr) => tr,
        _ => panic!("expected ToolResult"),
    }
}

// ---------------------------------------------------------------------------
// Content-block helpers
// ---------------------------------------------------------------------------

/// Convert a pi-ai `Content` block to an Anthropic block.
/// Images are converted inline; thinking blocks that have no signature are
/// converted to plain text (mirrors the TS behaviour for cross-model replay).
fn content_to_anthropic_block(block: &Content) -> Option<AnthropicBlock> {
    match block {
        Content::Text { text, .. } => {
            if text.trim().is_empty() {
                None
            } else {
                Some(AnthropicBlock::Text { text: text.clone() })
            }
        }
        Content::Image { data, mime_type } => Some(AnthropicBlock::Image {
            source: AnthropicImageSource {
                source_type: "base64",
                media_type: mime_type.clone(),
                data: data.clone(),
            },
        }),
        Content::Thinking {
            thinking,
            thinking_signature,
            redacted,
        } => {
            if *redacted {
                Some(AnthropicBlock::RedactedThinking {
                    data: thinking_signature.clone().unwrap_or_default(),
                })
            } else if thinking.trim().is_empty() {
                None
            } else {
                let sig = thinking_signature.clone().unwrap_or_default();
                if sig.trim().is_empty() {
                    // No signature -> downgrade to text block
                    Some(AnthropicBlock::Text {
                        text: thinking.clone(),
                    })
                } else {
                    Some(AnthropicBlock::Thinking {
                        thinking: thinking.clone(),
                        signature: sig,
                    })
                }
            }
        }
        Content::ToolCall(tc) => Some(AnthropicBlock::ToolUse {
            id: tc.id.clone(),
            name: tc.name.clone(),
            input: tc.arguments.clone(),
        }),
    }
}

/// Convert a tool-result content block for Anthropic `tool_result.content`.
fn tool_result_content_to_anthropic(content: &[Content]) -> AnthropicToolResultContent {
    let has_images = content.iter().any(|c| matches!(c, Content::Image { .. }));
    if !has_images {
        // All-text: join as string
        let text: String = content
            .iter()
            .filter_map(|c| match c {
                Content::Text { text, .. } => Some(text.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("\n");
        AnthropicToolResultContent::Text(text)
    } else {
        let mut blocks: Vec<AnthropicBlock> = Vec::new();
        let has_text = content.iter().any(|c| matches!(c, Content::Text { .. }));
        if !has_text {
            blocks.push(AnthropicBlock::Text {
                text: "(see attached image)".into(),
            });
        }
        for block in content {
            match block {
                Content::Text { text, .. } => {
                    blocks.push(AnthropicBlock::Text { text: text.clone() });
                }
                Content::Image { data, mime_type } => {
                    blocks.push(AnthropicBlock::Image {
                        source: AnthropicImageSource {
                            source_type: "base64",
                            media_type: mime_type.clone(),
                            data: data.clone(),
                        },
                    });
                }
                _ => {}
            }
        }
        AnthropicToolResultContent::Blocks(blocks)
    }
}

// ---------------------------------------------------------------------------
// Public: build Anthropic messages array
// ---------------------------------------------------------------------------

/// One orphaned tool-call awaiting a synthetic result.
struct PendingToolCall {
    id: String,
}

/// Build a synthetic Anthropic `tool_result` block for an orphaned tool call.
/// Mirrors the `{ text: "No result provided", isError: true }` payload that
/// `transformMessages` injects in `transform-messages.ts`.
fn synthetic_tool_result_block(id: &str) -> AnthropicBlock {
    AnthropicBlock::ToolResult {
        tool_use_id: id.to_string(),
        content: AnthropicToolResultContent::Text("No result provided".to_string()),
        is_error: Some(true),
    }
}

/// Build the `messages` array for an Anthropic Messages API request.
/// Mirrors `convertMessages` in `anthropic.ts` (without cache_control or OAuth
/// tool-name rewriting, which are provider-level concerns deferred for now).
///
/// Also ports the orphaned-tool-call handling from `transform-messages.ts`: any
/// assistant `tool_use` block without a matching `tool_result` later in the
/// conversation gets a synthetic `tool_result` ("No result provided", is_error)
/// so Anthropic does not 400 on aborted-turn recovery.
pub fn build_anthropic_messages(messages: &[Message]) -> Vec<AnthropicMessage> {
    let mut result: Vec<AnthropicMessage> = Vec::new();
    // Tool calls from the most recent assistant message that are still awaiting
    // a result, plus the set of result ids already seen for them.
    let mut pending_tool_calls: Vec<PendingToolCall> = Vec::new();
    let mut seen_result_ids: std::collections::HashSet<String> = std::collections::HashSet::new();

    // Emit synthetic results for any orphaned pending tool calls, appended to
    // `blocks`. Returns true if at least one synthetic result was emitted.
    fn flush_orphans(
        pending: &mut Vec<PendingToolCall>,
        seen: &mut std::collections::HashSet<String>,
        blocks: &mut Vec<AnthropicBlock>,
    ) {
        for tc in pending.iter() {
            if !seen.contains(&tc.id) {
                blocks.push(synthetic_tool_result_block(&tc.id));
            }
        }
        pending.clear();
        seen.clear();
    }

    let mut i = 0;
    while i < messages.len() {
        match &messages[i] {
            Message::User(u) => {
                // A user message interrupts any pending tool flow: synthesize
                // results for orphaned calls before emitting the user message.
                if !pending_tool_calls.is_empty() {
                    let mut orphan_blocks: Vec<AnthropicBlock> = Vec::new();
                    flush_orphans(
                        &mut pending_tool_calls,
                        &mut seen_result_ids,
                        &mut orphan_blocks,
                    );
                    if !orphan_blocks.is_empty() {
                        result.push(AnthropicMessage {
                            role: "user",
                            content: AnthropicContent::Blocks(orphan_blocks),
                        });
                    }
                }

                // Collect content blocks
                let has_images = u.content.iter().any(|c| matches!(c, Content::Image { .. }));
                if !has_images {
                    // Text-only: concatenate as a plain string
                    let text: String = u
                        .content
                        .iter()
                        .filter_map(|c| match c {
                            Content::Text { text, .. } => Some(text.as_str()),
                            _ => None,
                        })
                        .collect::<Vec<_>>()
                        .join("\n");
                    if !text.trim().is_empty() {
                        result.push(AnthropicMessage {
                            role: "user",
                            content: AnthropicContent::Text(text),
                        });
                    }
                } else {
                    let blocks: Vec<AnthropicBlock> = u
                        .content
                        .iter()
                        .filter_map(content_to_anthropic_block)
                        .collect();
                    if !blocks.is_empty() {
                        result.push(AnthropicMessage {
                            role: "user",
                            content: AnthropicContent::Blocks(blocks),
                        });
                    }
                }
                i += 1;
            }

            Message::Assistant(a) => {
                // A new assistant message interrupts any pending tool flow from
                // a *previous* assistant: synthesize results for orphaned calls.
                if !pending_tool_calls.is_empty() {
                    let mut orphan_blocks: Vec<AnthropicBlock> = Vec::new();
                    flush_orphans(
                        &mut pending_tool_calls,
                        &mut seen_result_ids,
                        &mut orphan_blocks,
                    );
                    if !orphan_blocks.is_empty() {
                        result.push(AnthropicMessage {
                            role: "user",
                            content: AnthropicContent::Blocks(orphan_blocks),
                        });
                    }
                }

                let blocks: Vec<AnthropicBlock> = a
                    .content
                    .iter()
                    .filter_map(content_to_anthropic_block)
                    .collect();
                if !blocks.is_empty() {
                    result.push(AnthropicMessage {
                        role: "assistant",
                        content: AnthropicContent::Blocks(blocks),
                    });
                }

                // Track this assistant message's tool calls as pending.
                pending_tool_calls = a
                    .content
                    .iter()
                    .filter_map(|c| match c {
                        Content::ToolCall(tc) => Some(PendingToolCall { id: tc.id.clone() }),
                        _ => None,
                    })
                    .collect();
                seen_result_ids.clear();
                i += 1;
            }

            Message::ToolResult(_) => {
                // Collect consecutive tool-result messages into one user message.
                let mut tool_blocks: Vec<AnthropicBlock> = Vec::new();
                while i < messages.len() && is_tool_result(&messages[i]) {
                    let tr = as_tool_result(&messages[i]);
                    seen_result_ids.insert(tr.tool_call_id.clone());
                    tool_blocks.push(AnthropicBlock::ToolResult {
                        tool_use_id: tr.tool_call_id.clone(),
                        content: tool_result_content_to_anthropic(&tr.content),
                        is_error: if tr.is_error { Some(true) } else { None },
                    });
                    i += 1;
                }
                // Append synthetic results for any pending calls left orphaned
                // after these real results (e.g. assistant called 2 tools but
                // only 1 returned).
                flush_orphans(
                    &mut pending_tool_calls,
                    &mut seen_result_ids,
                    &mut tool_blocks,
                );
                if !tool_blocks.is_empty() {
                    result.push(AnthropicMessage {
                        role: "user",
                        content: AnthropicContent::Blocks(tool_blocks),
                    });
                }
            }
        }
    }

    // If the conversation ends with unresolved tool calls, synthesize now.
    if !pending_tool_calls.is_empty() {
        let mut orphan_blocks: Vec<AnthropicBlock> = Vec::new();
        flush_orphans(
            &mut pending_tool_calls,
            &mut seen_result_ids,
            &mut orphan_blocks,
        );
        if !orphan_blocks.is_empty() {
            result.push(AnthropicMessage {
                role: "user",
                content: AnthropicContent::Blocks(orphan_blocks),
            });
        }
    }

    result
}

/// Build the Anthropic `tools` array from our `ToolSchema`s.
pub fn build_anthropic_tools(tools: &[pi_ai::ToolSchema]) -> Vec<AnthropicTool> {
    tools
        .iter()
        .map(|t| AnthropicTool {
            name: t.name.clone(),
            description: t.description.clone(),
            input_schema: json!({
                "type": "object",
                "properties": t.parameters.get("properties").cloned().unwrap_or(json!({})),
                "required": t.parameters.get("required").cloned().unwrap_or(json!([])),
            }),
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Public: build OpenAI messages array
// ---------------------------------------------------------------------------

/// Convert a pi-ai assistant `Content` to OpenAI wire format.
fn assistant_content_to_openai(
    blocks: &[Content],
) -> (Option<OpenAiContent>, Option<Vec<OpenAiToolCall>>) {
    let text: String = blocks
        .iter()
        .filter_map(|b| match b {
            Content::Text { text, .. } if !text.trim().is_empty() => Some(text.as_str()),
            Content::Thinking { thinking, .. } if !thinking.trim().is_empty() => {
                Some(thinking.as_str())
            }
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("");

    let tool_calls: Vec<OpenAiToolCall> = blocks
        .iter()
        .filter_map(|b| match b {
            Content::ToolCall(tc) => Some(OpenAiToolCall {
                id: tc.id.clone(),
                kind: "function",
                function: OpenAiFunctionCall {
                    name: tc.name.clone(),
                    arguments: serde_json::to_string(&tc.arguments).unwrap_or_else(|_| "{}".into()),
                },
            }),
            _ => None,
        })
        .collect();

    let content = if text.is_empty() {
        None
    } else {
        Some(OpenAiContent::Text(text))
    };
    let tool_calls = if tool_calls.is_empty() {
        None
    } else {
        Some(tool_calls)
    };

    (content, tool_calls)
}

/// Build the `messages` array for an OpenAI Chat Completions request.
/// Mirrors `convertMessages` in `openai-completions.ts`.
pub fn build_openai_messages(context: &Context) -> Vec<OpenAiMessage> {
    let mut result: Vec<OpenAiMessage> = Vec::new();

    // System prompt goes first as a "system" role message.
    if let Some(sys) = &context.system {
        if !sys.trim().is_empty() {
            result.push(OpenAiMessage {
                role: "system",
                content: Some(OpenAiContent::Text(sys.clone())),
                tool_calls: None,
                tool_call_id: None,
                name: None,
            });
        }
    }

    let mut i = 0;
    while i < context.messages.len() {
        match &context.messages[i] {
            Message::User(u) => {
                let has_images = u.content.iter().any(|c| matches!(c, Content::Image { .. }));
                if !has_images {
                    let text: String = u
                        .content
                        .iter()
                        .filter_map(|c| match c {
                            Content::Text { text, .. } => Some(text.as_str()),
                            _ => None,
                        })
                        .collect::<Vec<_>>()
                        .join("\n");
                    result.push(OpenAiMessage {
                        role: "user",
                        content: Some(OpenAiContent::Text(text)),
                        tool_calls: None,
                        tool_call_id: None,
                        name: None,
                    });
                } else {
                    let parts: Vec<OpenAiContentPart> = u
                        .content
                        .iter()
                        .filter_map(|c| match c {
                            Content::Text { text, .. } => {
                                Some(OpenAiContentPart::Text { text: text.clone() })
                            }
                            Content::Image { data, mime_type } => {
                                Some(OpenAiContentPart::ImageUrl {
                                    image_url: OpenAiImageUrl {
                                        url: format!("data:{};base64,{}", mime_type, data),
                                    },
                                })
                            }
                            _ => None,
                        })
                        .collect();
                    if !parts.is_empty() {
                        result.push(OpenAiMessage {
                            role: "user",
                            content: Some(OpenAiContent::Parts(parts)),
                            tool_calls: None,
                            tool_call_id: None,
                            name: None,
                        });
                    }
                }
                i += 1;
            }

            Message::Assistant(a) => {
                let (content, tool_calls) = assistant_content_to_openai(&a.content);
                // Skip empty assistant messages
                if content.is_some() || tool_calls.is_some() {
                    result.push(OpenAiMessage {
                        role: "assistant",
                        content,
                        tool_calls,
                        tool_call_id: None,
                        name: None,
                    });
                }
                i += 1;
            }

            Message::ToolResult(_) => {
                // Each tool result is its own "tool" role message.
                while i < context.messages.len() && is_tool_result(&context.messages[i]) {
                    let tr = as_tool_result(&context.messages[i]);
                    let text: String = tr
                        .content
                        .iter()
                        .filter_map(|c| match c {
                            Content::Text { text, .. } => Some(text.as_str()),
                            _ => None,
                        })
                        .collect::<Vec<_>>()
                        .join("\n");
                    let has_images = tr
                        .content
                        .iter()
                        .any(|c| matches!(c, Content::Image { .. }));
                    let content_str = if text.is_empty() && has_images {
                        "(see attached image)".into()
                    } else {
                        text
                    };
                    result.push(OpenAiMessage {
                        role: "tool",
                        content: Some(OpenAiContent::Text(content_str)),
                        tool_calls: None,
                        tool_call_id: Some(tr.tool_call_id.clone()),
                        // Vanilla OpenAI only needs tool_call_id, but some
                        // OpenAI-compatible backends (e.g. Groq gpt-oss / the
                        // harmony renderer) require the tool name on the result
                        // message ("Tools should have a name!"). Always include it.
                        name: Some(tr.tool_name.clone()),
                    });
                    i += 1;
                }
            }
        }
    }

    result
}

/// Build the OpenAI `tools` array.
pub fn build_openai_tools(tools: &[pi_ai::ToolSchema]) -> Vec<OpenAiTool> {
    tools
        .iter()
        .map(|t| OpenAiTool {
            kind: "function",
            function: OpenAiFunction {
                name: t.name.clone(),
                description: t.description.clone(),
                parameters: t.parameters.clone(),
                strict: false,
            },
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use pi_ai::{
        AssistantMessage, Content, Context, Message, ToolCall, ToolResultMessage, ToolSchema,
        UserMessage,
    };
    use serde_json::json;

    fn user_text(s: &str) -> Message {
        Message::User(UserMessage {
            content: vec![Content::text(s)],
            timestamp: None,
        })
    }

    fn assistant_text(s: &str) -> Message {
        Message::Assistant(AssistantMessage {
            content: vec![Content::text(s)],
            model: None,
            provider: None,
            usage: pi_ai::Usage::default(),
            stop_reason: Some(pi_ai::StopReason::EndTurn),
            timestamp: None,
        })
    }

    fn tool_result(call_id: &str, tool_name: &str, text: &str) -> Message {
        Message::ToolResult(ToolResultMessage {
            tool_call_id: call_id.into(),
            tool_name: tool_name.into(),
            content: vec![Content::text(text)],
            is_error: false,
            timestamp: None,
        })
    }

    fn tool_call_msg(id: &str, name: &str, args: Value) -> Message {
        Message::Assistant(AssistantMessage {
            content: vec![Content::ToolCall(ToolCall {
                id: id.into(),
                name: name.into(),
                arguments: args,
                thought_signature: None,
            })],
            model: None,
            provider: None,
            usage: pi_ai::Usage::default(),
            stop_reason: Some(pi_ai::StopReason::ToolUse),
            timestamp: None,
        })
    }

    // --- Anthropic message building ---

    #[test]
    fn anthropic_simple_user_assistant() {
        let messages = vec![user_text("hello"), assistant_text("hi there")];
        let built = build_anthropic_messages(&messages);
        assert_eq!(built.len(), 2);
        assert_eq!(built[0].role, "user");
        assert_eq!(built[1].role, "assistant");
        match &built[1].content {
            AnthropicContent::Blocks(blocks) => match &blocks[0] {
                AnthropicBlock::Text { text } => assert_eq!(text, "hi there"),
                _ => panic!("expected text block"),
            },
            _ => panic!("expected blocks"),
        }
    }

    #[test]
    fn anthropic_tool_use_and_result() {
        let messages = vec![
            user_text("use the tool"),
            tool_call_msg("c1", "read", json!({"path": "a.txt"})),
            tool_result("c1", "read", "file contents"),
        ];
        let built = build_anthropic_messages(&messages);
        // user, assistant (tool_use), user (tool_result)
        assert_eq!(built.len(), 3);
        assert_eq!(built[2].role, "user");
        match &built[2].content {
            AnthropicContent::Blocks(blocks) => match &blocks[0] {
                AnthropicBlock::ToolResult { tool_use_id, .. } => {
                    assert_eq!(tool_use_id, "c1");
                }
                _ => panic!("expected tool_result block"),
            },
            _ => panic!("expected blocks"),
        }
    }

    #[test]
    fn anthropic_consecutive_tool_results_merged_into_one_user_message() {
        let messages = vec![
            user_text("go"),
            tool_call_msg("c1", "read", json!({})),
            tool_result("c1", "read", "res1"),
            tool_result("c2", "write", "res2"),
        ];
        let built = build_anthropic_messages(&messages);
        // user, assistant, user (2 tool_results merged)
        assert_eq!(built.len(), 3);
        match &built[2].content {
            AnthropicContent::Blocks(blocks) => {
                assert_eq!(blocks.len(), 2);
            }
            _ => panic!("expected blocks"),
        }
    }

    #[test]
    fn anthropic_tool_schema_builds_correctly() {
        let tools = vec![ToolSchema {
            name: "read".into(),
            description: "Read a file".into(),
            parameters: json!({
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"]
            }),
        }];
        let built = build_anthropic_tools(&tools);
        assert_eq!(built.len(), 1);
        assert_eq!(built[0].name, "read");
        let schema = serde_json::to_value(&built[0].input_schema).unwrap();
        assert_eq!(schema["type"], "object");
        assert!(schema["properties"]["path"].is_object());
    }

    // --- OpenAI message building ---

    #[test]
    fn openai_system_prompt_first() {
        let ctx = Context {
            system: Some("You are helpful.".into()),
            messages: vec![user_text("hello")],
            tools: vec![],
        };
        let built = build_openai_messages(&ctx);
        assert_eq!(built[0].role, "system");
        assert_eq!(built[1].role, "user");
    }

    #[test]
    fn openai_tool_call_and_tool_result() {
        let ctx = Context {
            system: None,
            messages: vec![
                user_text("call it"),
                tool_call_msg("c1", "read", json!({"path": "f.txt"})),
                tool_result("c1", "read", "data"),
            ],
            tools: vec![],
        };
        let built = build_openai_messages(&ctx);
        assert_eq!(built.len(), 3); // user, assistant (tool_calls), tool
        assert_eq!(built[1].role, "assistant");
        assert!(built[1].tool_calls.is_some());
        assert_eq!(built[2].role, "tool");
        assert_eq!(built[2].tool_call_id.as_deref(), Some("c1"));
        // gpt-oss/harmony requires the tool name on the result message.
        assert_eq!(built[2].name.as_deref(), Some("read"));
    }

    #[test]
    fn openai_tool_schema_builds_correctly() {
        let tools = vec![ToolSchema {
            name: "search".into(),
            description: "Search the web".into(),
            parameters: json!({"type": "object", "properties": {"q": {"type": "string"}}}),
        }];
        let built = build_openai_tools(&tools);
        assert_eq!(built[0].function.name, "search");
        assert_eq!(built[0].kind, "function");
    }

    #[test]
    fn anthropic_image_block_in_user_message() {
        let img = Content::Image {
            data: "base64data".into(),
            mime_type: "image/png".into(),
        };
        let messages = vec![Message::User(UserMessage {
            content: vec![Content::text("look"), img],
            timestamp: None,
        })];
        let built = build_anthropic_messages(&messages);
        assert_eq!(built.len(), 1);
        match &built[0].content {
            AnthropicContent::Blocks(blocks) => {
                assert_eq!(blocks.len(), 2);
                assert!(matches!(blocks[1], AnthropicBlock::Image { .. }));
            }
            _ => panic!("expected blocks"),
        }
    }

    #[test]
    fn anthropic_thinking_with_signature() {
        let msg = Message::Assistant(AssistantMessage {
            content: vec![Content::Thinking {
                thinking: "deep thought".into(),
                thinking_signature: Some("sig123".into()),
                redacted: false,
            }],
            model: None,
            provider: None,
            usage: pi_ai::Usage::default(),
            stop_reason: Some(pi_ai::StopReason::EndTurn),
            timestamp: None,
        });
        let built = build_anthropic_messages(&[msg]);
        match &built[0].content {
            AnthropicContent::Blocks(blocks) => match &blocks[0] {
                AnthropicBlock::Thinking {
                    thinking,
                    signature,
                } => {
                    assert_eq!(thinking, "deep thought");
                    assert_eq!(signature, "sig123");
                }
                _ => panic!("expected thinking block"),
            },
            _ => panic!("expected blocks"),
        }
    }

    #[test]
    fn anthropic_orphan_tool_call_gets_synthetic_tool_result() {
        // Assistant emits a tool_use, but the conversation has NO matching
        // tool_result. transformMessages must synthesize one so Anthropic
        // does not 400 on aborted-turn recovery.
        let messages = vec![
            user_text("do it"),
            tool_call_msg("orphan_1", "read", json!({"path": "x"})),
        ];
        let built = build_anthropic_messages(&messages);
        // user, assistant(tool_use), user(synthetic tool_result)
        assert_eq!(built.len(), 3);
        assert_eq!(built[2].role, "user");
        match &built[2].content {
            AnthropicContent::Blocks(blocks) => {
                assert_eq!(blocks.len(), 1);
                match &blocks[0] {
                    AnthropicBlock::ToolResult {
                        tool_use_id,
                        content,
                        is_error,
                    } => {
                        assert_eq!(tool_use_id, "orphan_1");
                        assert_eq!(*is_error, Some(true));
                        match content {
                            AnthropicToolResultContent::Text(t) => {
                                assert_eq!(t, "No result provided")
                            }
                            _ => panic!("expected text content"),
                        }
                    }
                    other => panic!("expected synthetic tool_result, got {other:?}"),
                }
            }
            _ => panic!("expected blocks"),
        }
    }

    #[test]
    fn anthropic_partial_tool_results_only_synthesize_missing_orphans() {
        // Assistant emits two tool_use blocks; only one has a real result.
        // The other must get a synthetic result; the satisfied one must not.
        let messages = vec![
            user_text("go"),
            Message::Assistant(AssistantMessage {
                content: vec![
                    Content::ToolCall(ToolCall {
                        id: "c1".into(),
                        name: "read".into(),
                        arguments: json!({}),
                        thought_signature: None,
                    }),
                    Content::ToolCall(ToolCall {
                        id: "c2".into(),
                        name: "write".into(),
                        arguments: json!({}),
                        thought_signature: None,
                    }),
                ],
                model: None,
                provider: None,
                usage: pi_ai::Usage::default(),
                stop_reason: Some(pi_ai::StopReason::ToolUse),
                timestamp: None,
            }),
            tool_result("c1", "read", "done"),
        ];
        let built = build_anthropic_messages(&messages);
        // user, assistant(2 tool_use), user(real c1 + synthetic c2)
        assert_eq!(built.len(), 3);
        match &built[2].content {
            AnthropicContent::Blocks(blocks) => {
                assert_eq!(blocks.len(), 2);
                // First is the real result for c1
                match &blocks[0] {
                    AnthropicBlock::ToolResult {
                        tool_use_id,
                        is_error,
                        ..
                    } => {
                        assert_eq!(tool_use_id, "c1");
                        assert_eq!(*is_error, None);
                    }
                    other => panic!("expected real tool_result, got {other:?}"),
                }
                // Second is the synthetic result for c2
                match &blocks[1] {
                    AnthropicBlock::ToolResult {
                        tool_use_id,
                        is_error,
                        ..
                    } => {
                        assert_eq!(tool_use_id, "c2");
                        assert_eq!(*is_error, Some(true));
                    }
                    other => panic!("expected synthetic tool_result, got {other:?}"),
                }
            }
            _ => panic!("expected blocks"),
        }
    }

    #[test]
    fn anthropic_satisfied_tool_call_gets_no_synthetic_result() {
        // Regression guard: when every tool_use has a matching result, no
        // synthetic result is appended.
        let messages = vec![
            user_text("go"),
            tool_call_msg("c1", "read", json!({})),
            tool_result("c1", "read", "ok"),
        ];
        let built = build_anthropic_messages(&messages);
        assert_eq!(built.len(), 3);
        match &built[2].content {
            AnthropicContent::Blocks(blocks) => {
                assert_eq!(blocks.len(), 1);
                match &blocks[0] {
                    AnthropicBlock::ToolResult { is_error, .. } => assert_eq!(*is_error, None),
                    other => panic!("expected single real tool_result, got {other:?}"),
                }
            }
            _ => panic!("expected blocks"),
        }
    }

    #[test]
    fn anthropic_thinking_without_signature_downgrades_to_text() {
        let msg = Message::Assistant(AssistantMessage {
            content: vec![Content::Thinking {
                thinking: "my thoughts".into(),
                thinking_signature: None,
                redacted: false,
            }],
            model: None,
            provider: None,
            usage: pi_ai::Usage::default(),
            stop_reason: Some(pi_ai::StopReason::EndTurn),
            timestamp: None,
        });
        let built = build_anthropic_messages(&[msg]);
        match &built[0].content {
            AnthropicContent::Blocks(blocks) => match &blocks[0] {
                AnthropicBlock::Text { text } => assert_eq!(text, "my thoughts"),
                _ => panic!("expected text block downgrade"),
            },
            _ => panic!("expected blocks"),
        }
    }
}
