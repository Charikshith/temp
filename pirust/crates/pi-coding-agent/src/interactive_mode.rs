//! Interactive TUI mode for pi-coding-agent.
//!
//! # Architecture
//!
//! The logic is split into two layers to keep it headlessly testable:
//!
//! 1. **Pure state reducer** — `TranscriptState::apply_event` + `render_transcript`.
//!    Feed it `AgentEvent`s and ask it for rendered lines; no I/O, no async.
//!    Covered by unit tests using `pi_tui::TestTerminal`.
//!
//! 2. **Thin crossterm pump** — `run_interactive_mode`. Owns the real terminal,
//!    reads crossterm events, calls `harness.prompt`, subscribes to harness events
//!    and drives the pure state. NOT unit-tested (requires a live TTY).

use std::collections::HashMap;
use std::sync::Arc;

use pi_agent::{AgentEvent, AgentHarness, MemorySessionStorage};
use pi_tui::Component;

// ── pi dark-theme palette (truecolor) ─────────────────────────────────────────
const C_TEXT: (u8, u8, u8) = (212, 212, 212);
const C_DIM: (u8, u8, u8) = (102, 102, 102);
const C_MUTED: (u8, u8, u8) = (128, 128, 128);
const C_BORDER: (u8, u8, u8) = (95, 135, 255);
const C_ACCENT: (u8, u8, u8) = (138, 190, 183);
const C_ERROR: (u8, u8, u8) = (204, 102, 102);
const C_GREEN: (u8, u8, u8) = (181, 189, 104);
const C_USER_BG: (u8, u8, u8) = (52, 53, 65);

/// Max lines of tool output shown inline before truncating.
const MAX_TOOL_OUTPUT_LINES: usize = 20;

const PI_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Wrap a string in a truecolor foreground + reset.
fn fg((r, g, b): (u8, u8, u8), s: &str) -> String {
    format!("\x1b[38;2;{r};{g};{b}m{s}\x1b[0m")
}

/// Truncate to `width` chars (plain text; no ANSI awareness needed for our inputs).
fn truncate_plain(s: &str, width: usize) -> String {
    if s.chars().count() <= width {
        s.to_string()
    } else {
        s.chars().take(width.saturating_sub(1)).collect::<String>() + "…"
    }
}

/// Simple word-wrap for plain text to `width` columns.
fn wrap_plain(text: &str, width: usize) -> Vec<String> {
    if width == 0 {
        return vec![text.to_string()];
    }
    let mut lines = Vec::new();
    for raw in text.split('\n') {
        if raw.chars().count() <= width {
            lines.push(raw.to_string());
            continue;
        }
        let mut cur = String::new();
        for word in raw.split(' ') {
            if cur.is_empty() {
                cur = word.to_string();
            } else if cur.chars().count() + 1 + word.chars().count() <= width {
                cur.push(' ');
                cur.push_str(word);
            } else {
                lines.push(std::mem::take(&mut cur));
                cur = word.to_string();
            }
        }
        if !cur.is_empty() {
            lines.push(cur);
        }
    }
    if lines.is_empty() {
        lines.push(String::new());
    }
    lines
}

/// Render a user message as a full-width background-colored box.
fn user_box(text: &str, width: u16) -> Vec<String> {
    let w = width.max(4) as usize;
    let inner = w.saturating_sub(2);
    let (br, bgc, bb) = C_USER_BG;
    let (tr, tg, tb) = C_TEXT;
    let bg = format!("\x1b[48;2;{br};{bgc};{bb}m");
    let txt = format!("\x1b[38;2;{tr};{tg};{tb}m");
    let blank = format!("{bg}{}\x1b[0m", " ".repeat(w));
    let mut out = vec![blank.clone()];
    for line in wrap_plain(text, inner) {
        let pad = inner.saturating_sub(line.chars().count());
        out.push(format!("{bg}{txt} {line}{} \x1b[0m", " ".repeat(pad)));
    }
    out.push(blank);
    out
}

/// Current working directory with `$HOME`/`%USERPROFILE%` collapsed to `~`.
fn footer_cwd() -> String {
    let cwd = std::env::current_dir()
        .map(|p| p.to_string_lossy().replace('\\', "/"))
        .unwrap_or_default();
    let home = std::env::var("USERPROFILE")
        .or_else(|_| std::env::var("HOME"))
        .map(|h| h.replace('\\', "/"))
        .unwrap_or_default();
    if !home.is_empty() && cwd.starts_with(&home) {
        format!("~{}", &cwd[home.len()..])
    } else {
        cwd
    }
}

/// Detect the current git branch for `cwd`. Returns `None` if not in a repo.
fn git_branch_for(cwd: &str) -> Option<String> {
    let raw_cwd = cwd.replace('~', &{
        std::env::var("USERPROFILE")
            .or_else(|_| std::env::var("HOME"))
            .unwrap_or_default()
    });
    std::process::Command::new("git")
        .args(["rev-parse", "--abbrev-ref", "HEAD"])
        .current_dir(&raw_cwd)
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty() && s != "HEAD")
}

/// Extract the first string value from a JSON args object as a display hint.
/// For `{"path": "/foo/bar"}` returns `"/foo/bar"`.
fn format_tool_display_arg(args: &serde_json::Value) -> String {
    if let Some(obj) = args.as_object() {
        for (_k, v) in obj {
            if let Some(s) = v.as_str() {
                return s.to_string();
            }
        }
    }
    String::new()
}

/// Extract text output from a tool result, capped at `MAX_TOOL_OUTPUT_LINES`.
/// Returns `(shown_text, extra_line_count)`.
fn extract_tool_output(result: &pi_agent::AgentToolResult) -> (String, usize) {
    let text: String = result
        .content
        .iter()
        .filter_map(|c| match c {
            pi_ai::Content::Text { text, .. } => Some(text.as_str()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("\n");

    let all_lines: Vec<&str> = text.lines().collect();
    if all_lines.len() <= MAX_TOOL_OUTPUT_LINES {
        (text, 0)
    } else {
        let shown = all_lines[..MAX_TOOL_OUTPUT_LINES].join("\n");
        let extra = all_lines.len() - MAX_TOOL_OUTPUT_LINES;
        (shown, extra)
    }
}

// ── Transcript model ─────────────────────────────────────────────────────────

/// One item in the visible scrollback.
#[derive(Debug, Clone, PartialEq)]
pub enum TranscriptEntry {
    /// Startup keybindings banner (shown once on launch).
    Banner,
    /// A message the user typed.
    UserMessage(String),
    /// Assistant streaming text (accumulated so far).
    AssistantText(String),
    /// Tool call currently in flight (replaced by `ToolCallDone` on completion).
    ToolCallRunning {
        name: String,
        display_arg: String,
    },
    /// Completed tool call with its output.
    ToolCallDone {
        name: String,
        display_arg: String,
        output: String,
        extra_lines: usize,
        is_error: bool,
    },
    /// A failed or aborted turn.
    Error(String),
    /// Separator between turns.
    Separator,
}

/// Pure state of the transcript panel, updated by `apply_event`.
pub struct TranscriptState {
    pub entries: Vec<TranscriptEntry>,
    /// Model ID shown in the footer.
    pub model_id: String,
    /// Provider name shown in the footer (e.g. "anthropic", "openai").
    pub provider: String,
    /// Thinking level label shown in the footer (e.g. "off", "medium").
    pub thinking_level: String,
    /// Working directory shown in the footer.
    pub cwd: String,
    /// Whether the harness is currently running.
    pub running: bool,
    /// In-flight tool calls: tool_call_id → (entry_index, display_arg).
    pending_tools: HashMap<String, (usize, String)>,
}

impl TranscriptState {
    pub fn new(model_id: impl Into<String>) -> Self {
        Self {
            entries: Vec::new(),
            model_id: model_id.into(),
            provider: String::new(),
            thinking_level: "off".to_string(),
            cwd: String::new(),
            running: false,
            pending_tools: HashMap::new(),
        }
    }

    /// Prepend the startup banner. Called by `run_interactive_mode` after init.
    pub fn add_banner(&mut self) {
        self.entries.insert(0, TranscriptEntry::Banner);
    }

    /// Push a user turn into the transcript (before prompt is sent).
    pub fn push_user(&mut self, text: &str) {
        self.entries
            .push(TranscriptEntry::UserMessage(text.to_string()));
        self.running = true;
    }

    /// Reduce one `AgentEvent` into state. Pure — no I/O.
    pub fn apply_event(&mut self, event: &AgentEvent) {
        match event {
            AgentEvent::MessageUpdate {
                event: msg_event, ..
            } => {
                use pi_ai::AssistantMessageEvent;
                if let AssistantMessageEvent::TextDelta { delta, .. } = msg_event {
                    if let Some(TranscriptEntry::AssistantText(ref mut s)) =
                        self.entries.last_mut()
                    {
                        s.push_str(delta);
                    } else {
                        self.entries
                            .push(TranscriptEntry::AssistantText(delta.clone()));
                    }
                }
            }

            AgentEvent::ToolExecutionStart {
                tool_call_id,
                tool_name,
                args,
            } => {
                let display_arg = format_tool_display_arg(args);
                let idx = self.entries.len();
                self.entries.push(TranscriptEntry::ToolCallRunning {
                    name: tool_name.clone(),
                    display_arg: display_arg.clone(),
                });
                self.pending_tools
                    .insert(tool_call_id.clone(), (idx, display_arg));
            }

            AgentEvent::ToolExecutionEnd {
                tool_call_id,
                tool_name,
                result,
                is_error,
            } => {
                let (output, extra_lines) = extract_tool_output(result);
                if let Some((idx, display_arg)) = self.pending_tools.remove(tool_call_id) {
                    self.entries[idx] = TranscriptEntry::ToolCallDone {
                        name: tool_name.clone(),
                        display_arg,
                        output,
                        extra_lines,
                        is_error: *is_error,
                    };
                } else {
                    // No matching start (shouldn't happen) — just append.
                    self.entries.push(TranscriptEntry::ToolCallDone {
                        name: tool_name.clone(),
                        display_arg: String::new(),
                        output,
                        extra_lines,
                        is_error: *is_error,
                    });
                }
            }

            AgentEvent::TurnEnd { message, .. } => {
                if let pi_agent::AgentMessage::Assistant(am) = message {
                    if matches!(
                        am.stop_reason,
                        Some(pi_ai::StopReason::Error) | Some(pi_ai::StopReason::Aborted)
                    ) {
                        let text: String = am
                            .content
                            .iter()
                            .filter_map(|c| match c {
                                pi_ai::Content::Text { text, .. } => Some(text.as_str()),
                                _ => None,
                            })
                            .collect::<Vec<_>>()
                            .join(" ");
                        let detail = if text.trim().is_empty() {
                            "request failed (no details — check your model and API key)".to_string()
                        } else {
                            text
                        };
                        self.entries.push(TranscriptEntry::Error(detail));
                    }
                }
                self.entries.push(TranscriptEntry::Separator);
            }

            AgentEvent::MessageEnd {
                message: pi_agent::AgentMessage::Assistant(am),
            } => {
                let text: String = am
                    .content
                    .iter()
                    .filter_map(|c| match c {
                        pi_ai::Content::Text { text, .. } => Some(text.as_str()),
                        _ => None,
                    })
                    .collect::<String>();
                if !text.trim().is_empty() {
                    if let Some(TranscriptEntry::AssistantText(s)) = self.entries.last_mut() {
                        *s = text;
                    } else {
                        self.entries.push(TranscriptEntry::AssistantText(text));
                    }
                }
            }

            AgentEvent::AgentEnd { .. } => {
                self.running = false;
            }

            _ => {}
        }
    }

    /// Render the transcript into display lines at `width`. Pure — no I/O.
    pub fn render_transcript(&self, width: u16) -> Vec<String> {
        use pi_tui::components::markdown::Markdown;

        let mut lines = Vec::new();
        for entry in &self.entries {
            match entry {
                TranscriptEntry::Banner => {
                    lines.push(fg(C_MUTED, &format!("pi v{PI_VERSION}")));
                    lines.push(fg(C_DIM, "escape     to interrupt"));
                    lines.push(fg(C_DIM, "ctrl+c     to clear  (twice to exit)"));
                    lines.push(fg(C_DIM, "ctrl+d     to exit (empty line)"));
                    lines.push(fg(C_DIM, "enter      to send"));
                    lines.push(fg(C_DIM, "/quit      to exit"));
                    lines.push(String::new());
                }

                TranscriptEntry::UserMessage(text) => {
                    lines.extend(user_box(text, width));
                }

                TranscriptEntry::AssistantText(text) => {
                    lines.push(String::new());
                    let md = Markdown::new(text.as_str());
                    for line in md.render(width.saturating_sub(1)) {
                        lines.push(format!(" {}", line));
                    }
                }

                TranscriptEntry::ToolCallRunning { name, display_arg } => {
                    let cmd = if display_arg.is_empty() {
                        name.clone()
                    } else {
                        format!("{name} {display_arg}")
                    };
                    lines.push(String::new());
                    lines.push(format!(" {}", fg(C_MUTED, &cmd)));
                }

                TranscriptEntry::ToolCallDone {
                    name,
                    display_arg,
                    output,
                    extra_lines,
                    is_error,
                } => {
                    let cmd = if display_arg.is_empty() {
                        name.clone()
                    } else {
                        format!("{name} {display_arg}")
                    };
                    let cmd_color = if *is_error { C_ERROR } else { C_MUTED };
                    lines.push(String::new());
                    lines.push(format!(" {}", fg(cmd_color, &cmd)));
                    if !output.is_empty() {
                        lines.push(String::new());
                        for line in output.lines() {
                            lines.push(format!(" {}", fg(C_DIM, line)));
                        }
                        if *extra_lines > 0 {
                            lines.push(format!(
                                " {}",
                                fg(C_MUTED, &format!("... ({extra_lines} more lines)"))
                            ));
                        }
                    }
                }

                TranscriptEntry::Error(text) => {
                    lines.push(String::new());
                    lines.push(format!(" {}", fg(C_ERROR, &format!("✗ {text}"))));
                }

                TranscriptEntry::Separator => {
                    lines.push(String::new());
                }
            }
        }

        // While a turn is in flight and no assistant reply yet, show "Thinking..."
        if self.running
            && !matches!(self.entries.last(), Some(TranscriptEntry::AssistantText(_)))
        {
            lines.push(String::new());
            lines.push(format!(" {}", fg(C_MUTED, "Thinking...")));
        }

        lines
    }
}

// ── Component wrappers ────────────────────────────────────────────────────────

pub struct TranscriptView {
    state: Arc<std::sync::Mutex<TranscriptState>>,
}

impl TranscriptView {
    pub fn new(state: Arc<std::sync::Mutex<TranscriptState>>) -> Self {
        Self { state }
    }
}

impl Component for TranscriptView {
    fn render(&self, width: u16) -> Vec<String> {
        let state = self.state.lock().unwrap();
        state.render_transcript(width)
    }

    fn invalidate(&mut self) {}
}

pub struct FooterView {
    state: Arc<std::sync::Mutex<TranscriptState>>,
}

impl FooterView {
    pub fn new(state: Arc<std::sync::Mutex<TranscriptState>>) -> Self {
        Self { state }
    }
}

impl Component for FooterView {
    fn render(&self, width: u16) -> Vec<String> {
        let st = self.state.lock().unwrap();
        let w = width.max(1) as usize;

        // Line 1: cwd (branch)
        let cwd = if st.cwd.is_empty() {
            "~".to_string()
        } else {
            st.cwd.clone()
        };
        let branch = git_branch_for(&cwd);
        let cwd_display = match branch {
            Some(b) => format!("{cwd} ({b})"),
            None => cwd,
        };
        let line1 = fg(C_DIM, &truncate_plain(&cwd_display, w));

        // Line 2: status (left)  |  (provider) model • thinking (right)
        let status = if st.running { "working…" } else { "ready" };
        let right = if st.provider.is_empty() {
            format!("{} • {}", st.model_id, st.thinking_level)
        } else {
            format!("({}) {} • {}", st.provider, st.model_id, st.thinking_level)
        };
        let used = status.chars().count() + right.chars().count();
        let pad = w.saturating_sub(used).max(1);
        let line2 = fg(
            C_DIM,
            &truncate_plain(&format!("{status}{}{right}", " ".repeat(pad)), w),
        );

        vec![line1, line2]
    }

    fn invalidate(&mut self) {}
}

pub struct EditorView {
    editor: Arc<std::sync::Mutex<pi_tui::components::editor::Editor>>,
}

impl EditorView {
    pub fn new(editor: Arc<std::sync::Mutex<pi_tui::components::editor::Editor>>) -> Self {
        Self { editor }
    }
}

impl Component for EditorView {
    fn render(&self, width: u16) -> Vec<String> {
        let ed = self.editor.lock().unwrap();
        let inner = ed.render(width.saturating_sub(2));
        let mut out = vec![
            String::new(),
            fg(C_BORDER, &"─".repeat(width.max(1) as usize)),
        ];
        for (i, line) in inner.iter().enumerate() {
            if i == 0 {
                out.push(format!("{} {}", fg(C_ACCENT, "❯"), line));
            } else {
                out.push(format!("  {}", line));
            }
        }
        out
    }

    fn invalidate(&mut self) {}
}

// ── Crossterm pump ────────────────────────────────────────────────────────────

pub async fn run_interactive_mode(
    harness: &AgentHarness<Arc<MemorySessionStorage>>,
) -> Result<(), String> {
    use crossterm::event::{Event, EventStream, KeyCode as CK, KeyEventKind, KeyModifiers as CM};
    use futures::future::BoxFuture;
    use futures::StreamExt;
    use pi_agent::{AgentHarnessError, AgentHarnessEvent, SubscriberFn};
    use pi_ai::AssistantMessage;
    use pi_tui::components::editor::Editor;
    use pi_tui::input::crossterm_to_key;
    use pi_tui::terminal::CrosstermTerminal;
    use pi_tui::Terminal;
    use pi_tui::Tui;
    use std::future::Future;
    use std::pin::Pin;

    let model = harness.get_model().await;
    let state = Arc::new(std::sync::Mutex::new(TranscriptState::new(&model.id)));
    {
        let mut s = state.lock().unwrap();
        s.provider = model.provider.clone();
        s.cwd = footer_cwd();
        s.add_banner();
    }

    let (event_tx, mut event_rx) = tokio::sync::mpsc::unbounded_channel::<AgentEvent>();

    {
        let tx = event_tx.clone();
        let subscriber: SubscriberFn = Arc::new(
            move |ev: AgentHarnessEvent| -> BoxFuture<'static, Result<(), AgentHarnessError>> {
                let tx2 = tx.clone();
                Box::pin(async move {
                    if let AgentHarnessEvent::Agent(agent_ev) = ev {
                        let _ = tx2.send(agent_ev);
                    }
                    Ok(())
                })
            },
        );
        harness.subscribe(subscriber).await;
    }

    let terminal = CrosstermTerminal::new();
    let mut tui: Tui<CrosstermTerminal> = Tui::new(terminal);

    let transcript_view = TranscriptView::new(Arc::clone(&state));
    let footer_view = FooterView::new(Arc::clone(&state));
    let editor = {
        let mut e = Editor::new();
        e.set_focused(true);
        Arc::new(std::sync::Mutex::new(e))
    };

    tui.root.add(transcript_view);
    tui.root.add(EditorView::new(Arc::clone(&editor)));
    tui.root.add(footer_view);

    tui.terminal_mut().enter();
    tui.render();

    type PromptFut<'a> =
        Pin<Box<dyn Future<Output = Result<AssistantMessage, AgentHarnessError>> + 'a>>;
    let mut pending: Option<PromptFut<'_>> = None;

    let mut events = EventStream::new();

    loop {
        tokio::select! {
            maybe_ev = event_rx.recv() => {
                if let Some(ev) = maybe_ev {
                    state.lock().unwrap().apply_event(&ev);
                    tui.root.invalidate();
                    tui.render();
                }
            }

            res = async { pending.as_mut().unwrap().await }, if pending.is_some() => {
                pending = None;
                let _ = res;
                state.lock().unwrap().running = false;
                tui.root.invalidate();
                tui.render();
            }

            maybe_term = events.next() => {
                let term_ev = match maybe_term {
                    Some(Ok(ev)) => ev,
                    Some(Err(e)) => return Err(format!("crossterm event error: {}", e)),
                    None => {
                        if pending.is_some() {
                            abort_and_drain(harness, &mut pending).await;
                        }
                        tui.terminal_mut().leave();
                        return Ok(());
                    }
                };

                match term_ev {
                    Event::Key(key) => {
                        if key.kind == KeyEventKind::Release {
                            continue;
                        }
                        if key.modifiers.contains(CM::CONTROL)
                            && matches!(key.code, CK::Char('c') | CK::Char('d'))
                        {
                            if pending.is_some() {
                                abort_and_drain(harness, &mut pending).await;
                            }
                            tui.terminal_mut().leave();
                            return Ok(());
                        }

                        if key.code == CK::Enter && !key.modifiers.contains(CM::SHIFT) {
                            let text = editor.lock().unwrap().text();
                            let trimmed = text.trim().to_string();
                            if trimmed == "/quit" || trimmed == "quit" {
                                if pending.is_some() {
                                    abort_and_drain(harness, &mut pending).await;
                                }
                                tui.terminal_mut().leave();
                                return Ok(());
                            }
                            if !trimmed.is_empty() && pending.is_none() {
                                state.lock().unwrap().push_user(&trimmed);
                                editor.lock().unwrap().set_text("");
                                tui.root.invalidate();
                                tui.render();

                                pending = Some(Box::pin(async move {
                                    harness.prompt(&trimmed, &[]).await
                                }));
                                continue;
                            }
                        }

                        if let Some(key_ev) = crossterm_to_key(key) {
                            use pi_tui::HandleKey;
                            editor.lock().unwrap().handle_key(&key_ev);
                            tui.render();
                        }
                    }
                    Event::Resize(_, _) => {
                        tui.root.invalidate();
                        tui.render();
                    }
                    _ => {}
                }
            }
        }
    }
}

async fn abort_and_drain<'a, F>(
    harness: &AgentHarness<Arc<MemorySessionStorage>>,
    pending: &mut Option<std::pin::Pin<Box<F>>>,
) where
    F: std::future::Future + 'a + ?Sized,
{
    if let Some(fut) = pending.as_mut() {
        let (_abort_res, _prompt_res) = tokio::join!(harness.abort(), fut);
    }
    *pending = None;
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use pi_agent::AgentEvent;
    use pi_ai::AssistantMessageEvent;
    use pi_tui::{Terminal, TestTerminal};
    use serde_json::Value;

    fn make_state() -> TranscriptState {
        TranscriptState::new("test-model")
    }

    fn dummy_assistant_message() -> pi_agent::AgentMessage {
        use pi_ai::{AssistantMessage, Content, Usage};
        pi_agent::AgentMessage::Assistant(AssistantMessage {
            content: vec![Content::text("")],
            model: None,
            provider: None,
            usage: Usage::default(),
            stop_reason: None,
            timestamp: None,
        })
    }

    // ── State reduction ──────────────────────────────────────────────────────

    #[test]
    fn user_push_adds_entry_and_sets_running() {
        let mut s = make_state();
        s.push_user("hello");
        assert_eq!(s.entries.len(), 1);
        assert_eq!(s.entries[0], TranscriptEntry::UserMessage("hello".into()));
        assert!(s.running);
    }

    #[test]
    fn message_update_text_delta_accumulates_into_single_entry() {
        let mut s = make_state();
        let ev1 = AgentEvent::MessageUpdate {
            message: dummy_assistant_message(),
            event: AssistantMessageEvent::TextDelta {
                index: 0,
                delta: "Hello".to_string(),
            },
        };
        let ev2 = AgentEvent::MessageUpdate {
            message: dummy_assistant_message(),
            event: AssistantMessageEvent::TextDelta {
                index: 0,
                delta: ", world!".to_string(),
            },
        };
        s.apply_event(&ev1);
        s.apply_event(&ev2);

        assert_eq!(s.entries.len(), 1);
        assert_eq!(
            s.entries[0],
            TranscriptEntry::AssistantText("Hello, world!".into())
        );
    }

    #[test]
    fn tool_start_creates_running_entry() {
        let mut s = make_state();
        s.apply_event(&AgentEvent::ToolExecutionStart {
            tool_call_id: "c1".into(),
            tool_name: "read".into(),
            args: Value::Null,
        });
        assert_eq!(
            s.entries[0],
            TranscriptEntry::ToolCallRunning {
                name: "read".into(),
                display_arg: "".into(),
            }
        );
    }

    #[test]
    fn tool_end_replaces_running_with_done() {
        let mut s = make_state();
        s.apply_event(&AgentEvent::ToolExecutionStart {
            tool_call_id: "c1".into(),
            tool_name: "read".into(),
            args: Value::Null,
        });
        s.apply_event(&AgentEvent::ToolExecutionEnd {
            tool_call_id: "c1".into(),
            tool_name: "read".into(),
            result: pi_agent::AgentToolResult::error(""),
            is_error: false,
        });
        // Running entry was replaced in-place — still one entry, now Done.
        assert_eq!(s.entries.len(), 1);
        assert!(matches!(
            s.entries[0],
            TranscriptEntry::ToolCallDone { ref name, is_error: false, .. } if name == "read"
        ));
    }

    #[test]
    fn tool_error_flag_preserved() {
        let mut s = make_state();
        s.apply_event(&AgentEvent::ToolExecutionStart {
            tool_call_id: "c1".into(),
            tool_name: "bash".into(),
            args: Value::Null,
        });
        s.apply_event(&AgentEvent::ToolExecutionEnd {
            tool_call_id: "c1".into(),
            tool_name: "bash".into(),
            result: pi_agent::AgentToolResult::error("fail"),
            is_error: true,
        });
        assert!(matches!(
            s.entries[0],
            TranscriptEntry::ToolCallDone { is_error: true, .. }
        ));
    }

    #[test]
    fn tool_output_stored_in_done_entry() {
        let mut s = make_state();
        s.apply_event(&AgentEvent::ToolExecutionStart {
            tool_call_id: "c1".into(),
            tool_name: "read".into(),
            args: Value::Null,
        });
        s.apply_event(&AgentEvent::ToolExecutionEnd {
            tool_call_id: "c1".into(),
            tool_name: "read".into(),
            result: pi_agent::AgentToolResult::error("file contents here"),
            is_error: false,
        });
        match &s.entries[0] {
            TranscriptEntry::ToolCallDone { output, .. } => {
                assert!(output.contains("file contents here"))
            }
            _ => panic!("expected ToolCallDone"),
        }
    }

    #[test]
    fn tool_display_arg_extracted_from_args() {
        let mut s = make_state();
        s.apply_event(&AgentEvent::ToolExecutionStart {
            tool_call_id: "c1".into(),
            tool_name: "read".into(),
            args: serde_json::json!({"path": "/foo/bar.rs"}),
        });
        match &s.entries[0] {
            TranscriptEntry::ToolCallRunning { display_arg, .. } => {
                assert_eq!(display_arg, "/foo/bar.rs")
            }
            _ => panic!("expected ToolCallRunning"),
        }
    }

    #[test]
    fn tool_output_truncated_at_max_lines() {
        let long_output: String = (0..30).map(|i| format!("line {i}\n")).collect();
        let result = pi_agent::AgentToolResult {
            content: vec![pi_ai::Content::text(long_output)],
            details: Value::Null,
            terminate: false,
        };
        let mut s = make_state();
        s.apply_event(&AgentEvent::ToolExecutionStart {
            tool_call_id: "c1".into(),
            tool_name: "bash".into(),
            args: Value::Null,
        });
        s.apply_event(&AgentEvent::ToolExecutionEnd {
            tool_call_id: "c1".into(),
            tool_name: "bash".into(),
            result,
            is_error: false,
        });
        match &s.entries[0] {
            TranscriptEntry::ToolCallDone {
                output,
                extra_lines,
                ..
            } => {
                assert_eq!(output.lines().count(), MAX_TOOL_OUTPUT_LINES);
                assert_eq!(*extra_lines, 30 - MAX_TOOL_OUTPUT_LINES);
            }
            _ => panic!("expected ToolCallDone"),
        }
    }

    #[test]
    fn turn_end_appends_separator() {
        let mut s = make_state();
        s.apply_event(&AgentEvent::TurnEnd {
            message: dummy_assistant_message(),
            tool_results: vec![],
        });
        assert!(s.entries.contains(&TranscriptEntry::Separator));
    }

    #[test]
    fn failed_turn_surfaces_error_entry_and_renders_red() {
        use pi_ai::{AssistantMessage, Content, StopReason, Usage};
        let mut s = make_state();
        let errored = pi_agent::AgentMessage::Assistant(AssistantMessage {
            content: vec![Content::text("401 Unauthorized")],
            model: None,
            provider: None,
            usage: Usage::default(),
            stop_reason: Some(StopReason::Error),
            timestamp: None,
        });
        s.apply_event(&AgentEvent::TurnEnd {
            message: errored,
            tool_results: vec![],
        });
        assert!(
            s.entries
                .iter()
                .any(|e| matches!(e, TranscriptEntry::Error(t) if t.contains("401"))),
            "expected an Error entry, got: {:?}",
            s.entries
        );
        let joined = s.render_transcript(80).join("\n");
        assert!(
            joined.contains("✗ 401 Unauthorized") && joined.contains("38;2;204;102;102"),
            "expected the error rendered in red with a ✗ marker in: {:?}",
            joined
        );
    }

    #[test]
    fn agent_end_clears_running_flag() {
        let mut s = make_state();
        s.running = true;
        s.apply_event(&AgentEvent::AgentEnd { messages: vec![] });
        assert!(!s.running);
    }

    #[test]
    fn message_end_finalizes_assistant_text_even_without_deltas() {
        use pi_ai::{AssistantMessage, Content, StopReason, Usage};
        let mut s = make_state();
        s.push_user("hi");
        let final_msg = pi_agent::AgentMessage::Assistant(AssistantMessage {
            content: vec![Content::text("Hello! How can I help you today?")],
            model: None,
            provider: None,
            usage: Usage::default(),
            stop_reason: Some(StopReason::EndTurn),
            timestamp: None,
        });
        s.apply_event(&AgentEvent::MessageEnd { message: final_msg });
        assert!(
            s.entries.iter().any(
                |e| matches!(e, TranscriptEntry::AssistantText(t) if t.contains("How can I help"))
            ),
            "assistant text must render from MessageEnd, got: {:?}",
            s.entries
        );
    }

    #[test]
    fn message_end_reconciles_streamed_text_without_duplicating() {
        use pi_ai::{AssistantMessage, Content, StopReason, Usage};
        let mut s = make_state();
        s.push_user("hi");
        s.apply_event(&AgentEvent::MessageUpdate {
            message: dummy_assistant_message(),
            event: AssistantMessageEvent::TextDelta {
                index: 0,
                delta: "Hel".into(),
            },
        });
        let final_msg = pi_agent::AgentMessage::Assistant(AssistantMessage {
            content: vec![Content::text("Hello!")],
            model: None,
            provider: None,
            usage: Usage::default(),
            stop_reason: Some(StopReason::EndTurn),
            timestamp: None,
        });
        s.apply_event(&AgentEvent::MessageEnd { message: final_msg });
        let assistant: Vec<_> = s
            .entries
            .iter()
            .filter(|e| matches!(e, TranscriptEntry::AssistantText(_)))
            .collect();
        assert_eq!(assistant.len(), 1);
        assert!(matches!(assistant[0], TranscriptEntry::AssistantText(t) if t == "Hello!"));
    }

    #[test]
    fn thinking_indicator_shown_while_running() {
        let mut s = make_state();
        s.push_user("hi");
        let joined = s.render_transcript(80).join("\n");
        assert!(
            joined.contains("Thinking..."),
            "expected Thinking... indicator while running: {:?}",
            joined
        );
    }

    // ── Rendering via TestTerminal ───────────────────────────────────────────

    #[test]
    fn render_user_message_contains_background_box() {
        let mut s = make_state();
        s.push_user("what is 2+2?");
        let lines = s.render_transcript(80);
        let joined = lines.join("\n");
        assert!(
            joined.contains("48;2;52;53;65"),
            "Expected the user-message background box in: {:?}",
            joined
        );
        assert!(
            joined.contains("what is 2+2?"),
            "Missing user text in: {:?}",
            joined
        );
    }

    #[test]
    fn render_tool_running_contains_name() {
        let mut s = make_state();
        s.apply_event(&AgentEvent::ToolExecutionStart {
            tool_call_id: "c1".into(),
            tool_name: "grep".into(),
            args: Value::Null,
        });
        let lines = s.render_transcript(80);
        let joined = lines.join("\n");
        assert!(joined.contains("grep"), "Missing tool name in: {:?}", joined);
    }

    #[test]
    fn render_tool_done_shows_output() {
        let mut s = make_state();
        s.apply_event(&AgentEvent::ToolExecutionStart {
            tool_call_id: "c1".into(),
            tool_name: "read".into(),
            args: serde_json::json!({"path": "src/main.rs"}),
        });
        s.apply_event(&AgentEvent::ToolExecutionEnd {
            tool_call_id: "c1".into(),
            tool_name: "read".into(),
            result: pi_agent::AgentToolResult::error("fn main() {}"),
            is_error: false,
        });
        let joined = s.render_transcript(80).join("\n");
        assert!(joined.contains("read src/main.rs"), "Missing tool command");
        assert!(joined.contains("fn main()"), "Missing tool output");
    }

    #[test]
    fn render_tool_error_shown_in_red() {
        let mut s = make_state();
        s.apply_event(&AgentEvent::ToolExecutionStart {
            tool_call_id: "c1".into(),
            tool_name: "bash".into(),
            args: Value::Null,
        });
        s.apply_event(&AgentEvent::ToolExecutionEnd {
            tool_call_id: "c1".into(),
            tool_name: "bash".into(),
            result: pi_agent::AgentToolResult::error("oops"),
            is_error: true,
        });
        let joined = s.render_transcript(80).join("\n");
        // Red color applied to the command line
        assert!(
            joined.contains("38;2;204;102;102"),
            "Expected red color for error tool: {:?}",
            joined
        );
    }

    #[test]
    fn render_truncation_hint_shown_when_output_exceeds_max() {
        let long: String = (0..30).map(|i| format!("line {i}\n")).collect();
        let mut s = make_state();
        s.apply_event(&AgentEvent::ToolExecutionStart {
            tool_call_id: "c1".into(),
            tool_name: "bash".into(),
            args: Value::Null,
        });
        s.apply_event(&AgentEvent::ToolExecutionEnd {
            tool_call_id: "c1".into(),
            tool_name: "bash".into(),
            result: pi_agent::AgentToolResult {
                content: vec![pi_ai::Content::text(long)],
                details: Value::Null,
                terminate: false,
            },
            is_error: false,
        });
        let joined = s.render_transcript(80).join("\n");
        assert!(
            joined.contains("more lines"),
            "Expected truncation hint: {:?}",
            joined
        );
    }

    #[test]
    fn render_banner_shows_version_and_keybindings() {
        let mut s = make_state();
        s.add_banner();
        let joined = s.render_transcript(80).join("\n");
        assert!(joined.contains("pi v"), "Expected version in banner");
        assert!(joined.contains("ctrl+c"), "Expected keybinding in banner");
    }

    #[test]
    fn render_full_conversation_via_test_terminal() {
        let mut s = make_state();
        s.push_user("hello");

        s.apply_event(&AgentEvent::MessageUpdate {
            message: dummy_assistant_message(),
            event: AssistantMessageEvent::TextDelta {
                index: 0,
                delta: "Hi there!".to_string(),
            },
        });

        s.apply_event(&AgentEvent::ToolExecutionStart {
            tool_call_id: "c1".into(),
            tool_name: "read".into(),
            args: Value::Null,
        });
        s.apply_event(&AgentEvent::ToolExecutionEnd {
            tool_call_id: "c1".into(),
            tool_name: "read".into(),
            result: pi_agent::AgentToolResult::error(""),
            is_error: false,
        });

        s.apply_event(&AgentEvent::AgentEnd { messages: vec![] });

        let mut term = TestTerminal::new(80, 24);
        let lines = s.render_transcript(80);
        for (i, line) in lines.iter().enumerate() {
            term.write_str(line);
            if i + 1 < lines.len() {
                term.write_str("\n");
            }
        }

        let written = term.written();
        assert!(!written.is_empty());
        assert!(written.contains("hello"));
        assert!(written.contains("Hi there!"));
        assert!(written.contains("read"));
    }

    #[test]
    fn footer_shows_model_and_ready_status() {
        let state = Arc::new(std::sync::Mutex::new(make_state()));
        let footer = FooterView::new(Arc::clone(&state)).render(80).join("\n");
        assert!(footer.contains("test-model"), "Missing model: {:?}", footer);
        assert!(footer.contains("ready"), "Missing status: {:?}", footer);
    }

    #[test]
    fn footer_shows_working_when_in_flight() {
        let state = Arc::new(std::sync::Mutex::new(make_state()));
        state.lock().unwrap().running = true;
        let footer = FooterView::new(Arc::clone(&state)).render(80).join("\n");
        assert!(
            footer.contains("working"),
            "Expected 'working' status: {:?}",
            footer
        );
    }

    #[test]
    fn footer_shows_provider_and_thinking_level() {
        let state = Arc::new(std::sync::Mutex::new(make_state()));
        {
            let mut s = state.lock().unwrap();
            s.provider = "anthropic".into();
            s.thinking_level = "medium".into();
            s.cwd = "~/proj".into();
        }
        let footer = FooterView::new(Arc::clone(&state)).render(80).join("\n");
        assert!(footer.contains("(anthropic)"), "Missing provider: {:?}", footer);
        assert!(footer.contains("medium"), "Missing thinking level: {:?}", footer);
        assert!(footer.contains("~/proj"), "Missing cwd: {:?}", footer);
    }

    #[test]
    fn editor_view_renders_prompt_and_typed_text() {
        use pi_tui::components::editor::Editor;
        let ed = Arc::new(std::sync::Mutex::new({
            let mut e = Editor::new();
            e.set_focused(true);
            e.set_text("hello world");
            e
        }));
        let view = EditorView::new(Arc::clone(&ed));
        let lines = view.render(80);
        let joined = lines.join("\n");
        assert!(joined.contains("❯"), "expected the input prompt caret");
        assert!(joined.contains("hello world"), "expected typed text");
    }

    #[test]
    fn editor_view_shows_input_line_even_when_empty() {
        use pi_tui::components::editor::Editor;
        let ed = Arc::new(std::sync::Mutex::new({
            let mut e = Editor::new();
            e.set_focused(true);
            e
        }));
        let view = EditorView::new(ed);
        let lines = view.render(80);
        assert!(
            lines.iter().any(|l| l.contains("❯")),
            "expected a visible input prompt for an empty editor"
        );
    }

    // ── Harness integration via FauxProvider ─────────────────────────────────

    #[tokio::test]
    async fn transcript_state_updated_by_harness_events() {
        use futures::future::BoxFuture;
        use pi_agent::{
            AgentHarness, AgentHarnessError, AgentHarnessEvent, AgentHarnessOptions,
            LocalExecutionEnv, MemorySessionCreateOptions, MemorySessionRepo, SessionRepo,
            SubscriberFn,
        };
        use pi_ai::{FauxProvider, Model};

        let faux = Arc::new(FauxProvider::new());
        faux.push_text("The answer is 42.");

        let td = tempfile::TempDir::new().unwrap();
        let env: Arc<dyn pi_agent::ExecutionEnv> =
            Arc::new(LocalExecutionEnv::new(td.path().to_str().unwrap()));
        let model = Model {
            id: "faux-model".into(),
            provider: "faux".into(),
            context_window: 8192,
            max_tokens: 4096,
            supports_thinking: false,
            supports_images: false,
        };
        let repo = MemorySessionRepo::new();
        let session = repo
            .create(MemorySessionCreateOptions::default())
            .await
            .unwrap();
        let opts = AgentHarnessOptions::new(env, session, faux, model);
        let harness = AgentHarness::new(opts).unwrap();

        let state = Arc::new(std::sync::Mutex::new(TranscriptState::new("faux-model")));

        {
            let state2 = Arc::clone(&state);
            let subscriber: SubscriberFn = Arc::new(
                move |ev: AgentHarnessEvent| -> BoxFuture<'static, Result<(), AgentHarnessError>> {
                    let state3 = Arc::clone(&state2);
                    Box::pin(async move {
                        if let AgentHarnessEvent::Agent(agent_ev) = ev {
                            state3.lock().unwrap().apply_event(&agent_ev);
                        }
                        Ok(())
                    })
                },
            );
            harness.subscribe(subscriber).await;
        }

        state.lock().unwrap().push_user("what is 6x7?");
        harness.prompt("what is 6x7?", &[]).await.unwrap();

        let locked = state.lock().unwrap();
        assert!(!locked.running);
        let has_assistant_text = locked
            .entries
            .iter()
            .any(|e| matches!(e, TranscriptEntry::AssistantText(t) if t.contains("42")));
        assert!(
            has_assistant_text,
            "Expected assistant text with '42': {:?}",
            locked.entries
        );
    }
}
