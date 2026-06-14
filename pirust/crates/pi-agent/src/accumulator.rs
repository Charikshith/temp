//! Reconstructs a partial `AssistantMessage` from `AssistantMessageEvent` deltas.

use pi_ai::{AssistantMessage, AssistantMessageEvent, Content, StopReason, ToolCall};

enum Block {
    Text(String),
    Thinking(String),
    ToolCall {
        id: String,
        name: String,
        args_raw: String,
    },
}

/// Accumulates streamed deltas into content blocks, in index order.
#[derive(Default)]
pub struct MessageAccumulator {
    blocks: Vec<Block>,
}

impl MessageAccumulator {
    pub fn new() -> Self {
        MessageAccumulator { blocks: Vec::new() }
    }

    fn set_block(&mut self, index: usize, block: Block) {
        if index == self.blocks.len() {
            self.blocks.push(block);
        } else if index < self.blocks.len() {
            self.blocks[index] = block;
        }
        // Gaps (index > len) cannot occur with well-formed event streams; ignored.
    }

    /// Apply one delta event. `Start`, `Done`, `Error`, and `*End` are no-ops here.
    pub fn apply(&mut self, event: &AssistantMessageEvent) {
        match event {
            AssistantMessageEvent::TextStart { index } => {
                self.set_block(*index, Block::Text(String::new()))
            }
            AssistantMessageEvent::TextDelta { index, delta } => {
                if let Some(Block::Text(s)) = self.blocks.get_mut(*index) {
                    s.push_str(delta);
                }
            }
            AssistantMessageEvent::ThinkingStart { index } => {
                self.set_block(*index, Block::Thinking(String::new()))
            }
            AssistantMessageEvent::ThinkingDelta { index, delta } => {
                if let Some(Block::Thinking(s)) = self.blocks.get_mut(*index) {
                    s.push_str(delta);
                }
            }
            AssistantMessageEvent::ToolCallStart { index, id, name } => self.set_block(
                *index,
                Block::ToolCall {
                    id: id.clone(),
                    name: name.clone(),
                    args_raw: String::new(),
                },
            ),
            AssistantMessageEvent::ToolCallDelta { index, args_delta } => {
                if let Some(Block::ToolCall { args_raw, .. }) = self.blocks.get_mut(*index) {
                    args_raw.push_str(args_delta);
                }
            }
            _ => {}
        }
    }

    /// Build an `AssistantMessage` from the accumulated blocks so far.
    /// `stop_reason` is left `None` for partials; the final message comes from the `Done` event.
    pub fn snapshot(&self) -> AssistantMessage {
        let content = self
            .blocks
            .iter()
            .map(|b| match b {
                Block::Text(text) => Content::Text {
                    text: text.clone(),
                    text_signature: None,
                },
                Block::Thinking(thinking) => Content::Thinking {
                    thinking: thinking.clone(),
                    thinking_signature: None,
                    redacted: false,
                },
                Block::ToolCall { id, name, args_raw } => Content::ToolCall(ToolCall {
                    id: id.clone(),
                    name: name.clone(),
                    arguments: serde_json::from_str(args_raw).unwrap_or(serde_json::Value::Null),
                    thought_signature: None,
                }),
            })
            .collect();
        AssistantMessage {
            content,
            model: None,
            provider: None,
            usage: Default::default(),
            stop_reason: None,
            timestamp: None,
        }
    }

    /// Convenience for synthesizing an error message from accumulated content.
    pub fn into_error_message(self, text: &str) -> AssistantMessage {
        let mut msg = self.snapshot();
        msg.content.push(Content::text(text));
        msg.stop_reason = Some(StopReason::Error);
        msg
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pi_ai::Content;

    #[test]
    fn accumulates_text_deltas() {
        let mut acc = MessageAccumulator::new();
        acc.apply(&AssistantMessageEvent::TextStart { index: 0 });
        acc.apply(&AssistantMessageEvent::TextDelta {
            index: 0,
            delta: "hel".into(),
        });
        acc.apply(&AssistantMessageEvent::TextDelta {
            index: 0,
            delta: "lo".into(),
        });
        acc.apply(&AssistantMessageEvent::TextEnd { index: 0 });
        assert_eq!(acc.snapshot().content, vec![Content::text("hello")]);
    }

    #[test]
    fn assembles_tool_call_arguments_from_deltas() {
        let mut acc = MessageAccumulator::new();
        acc.apply(&AssistantMessageEvent::ToolCallStart {
            index: 0,
            id: "c1".into(),
            name: "read".into(),
        });
        acc.apply(&AssistantMessageEvent::ToolCallDelta {
            index: 0,
            args_delta: "{\"path\":".into(),
        });
        acc.apply(&AssistantMessageEvent::ToolCallDelta {
            index: 0,
            args_delta: "\"a.txt\"}".into(),
        });
        acc.apply(&AssistantMessageEvent::ToolCallEnd { index: 0 });
        let snap = acc.snapshot();
        match &snap.content[0] {
            Content::ToolCall(tc) => {
                assert_eq!(tc.name, "read");
                assert_eq!(tc.arguments["path"], "a.txt");
            }
            other => panic!("expected tool call, got {other:?}"),
        }
    }

    #[test]
    fn snapshot_partial_has_no_stop_reason() {
        let mut acc = MessageAccumulator::new();
        acc.apply(&AssistantMessageEvent::TextStart { index: 0 });
        assert_eq!(acc.snapshot().stop_reason, None);
    }
}
