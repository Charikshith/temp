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

use std::sync::Arc;

use pi_agent::{AgentEvent, AgentHarness, MemorySessionStorage};
use pi_tui::Component;

// ── pi dark-theme palette (truecolor) ─────────────────────────────────────────
// Mirrors packages/coding-agent/src/modes/interactive/theme/dark.json so the Rust
// TUI matches the real (npm) pi as closely as possible.
const C_TEXT: (u8, u8, u8) = (212, 212, 212); // text     #d4d4d4
const C_DIM: (u8, u8, u8) = (102, 102, 102); // dim       #666666
const C_MUTED: (u8, u8, u8) = (128, 128, 128); // muted    #808080
const C_BORDER: (u8, u8, u8) = (95, 135, 255); // border   #5f87ff (blue)
const C_ACCENT: (u8, u8, u8) = (138, 190, 183); // accent   #8abeb7
const C_ERROR: (u8, u8, u8) = (204, 102, 102); // error    #cc6666
const C_GREEN: (u8, u8, u8) = (181, 189, 104); // success  #b5bd68
const C_USER_BG: (u8, u8, u8) = (52, 53, 65); // userMsgBg #343541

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

/// Render a user message as a full-width background-colored box (pi's UserMessage:
/// `userMsgBg` background, `text` foreground, 1 col side padding), no label.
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

// ── Transcript model ─────────────────────────────────────────────────────────

/// One item in the visible scrollback.
#[derive(Debug, Clone, PartialEq)]
pub enum TranscriptEntry {
    /// A message the user typed.
    UserMessage(String),
    /// Assistant streaming text (accumulated so far).
    AssistantText(String),
    /// Tool call started.
    ToolStart { name: String },
    /// Tool call finished.
    ToolEnd { name: String, is_error: bool },
    /// A failed or aborted turn, surfaced so the user sees why nothing came back.
    Error(String),
    /// Separator between turns.
    Separator,
}

/// Pure state of the transcript panel, updated by `apply_event`.
pub struct TranscriptState {
    // TODO(scrollback cap): `entries` grows unbounded across a session; cap it
    // (or virtualize the scrollback) before this is a real long-running CLI.
    pub entries: Vec<TranscriptEntry>,
    /// Model ID shown in the footer.
    pub model_id: String,
    /// Working directory shown (dim) on the footer's first line.
    pub cwd: String,
    /// Whether the harness is currently running.
    pub running: bool,
}

impl TranscriptState {
    pub fn new(model_id: impl Into<String>) -> Self {
        Self {
            entries: Vec::new(),
            model_id: model_id.into(),
            cwd: String::new(),
            running: false,
        }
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
                    // Accumulate into the last AssistantText entry, or push a new one.
                    if let Some(TranscriptEntry::AssistantText(ref mut s)) = self.entries.last_mut()
                    {
                        s.push_str(delta);
                    } else {
                        self.entries
                            .push(TranscriptEntry::AssistantText(delta.clone()));
                    }
                }
            }
            AgentEvent::ToolExecutionStart { tool_name, .. } => {
                self.entries.push(TranscriptEntry::ToolStart {
                    name: tool_name.clone(),
                });
            }
            AgentEvent::ToolExecutionEnd {
                tool_name,
                is_error,
                ..
            } => {
                self.entries.push(TranscriptEntry::ToolEnd {
                    name: tool_name.clone(),
                    is_error: *is_error,
                });
            }
            AgentEvent::TurnEnd { message, .. } => {
                // Surface a failed/aborted assistant turn. The streaming path only
                // handles TextDelta, so an auth/network/provider error would
                // otherwise leave the transcript silently empty.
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
                // Authoritative finalize of the assistant text. Streaming TextDelta
                // gives a live feel, but we always reconcile against the final
                // message so the reply shows even if streamed deltas didn't render.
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
                TranscriptEntry::UserMessage(text) => {
                    // pi: a background-highlighted box, no label.
                    lines.extend(user_box(text, width));
                }
                TranscriptEntry::AssistantText(text) => {
                    // pi: plain markdown, leading blank, 1-col left pad, no label.
                    lines.push(String::new());
                    let md = Markdown::new(text.as_str());
                    for line in md.render(width.saturating_sub(1)) {
                        lines.push(format!(" {}", line));
                    }
                }
                TranscriptEntry::ToolStart { name } => {
                    lines.push(format!(" {}", fg(C_MUTED, &format!("⏵ {name}…"))));
                }
                TranscriptEntry::ToolEnd { name, is_error } => {
                    if *is_error {
                        lines.push(format!(" {}", fg(C_ERROR, &format!("✗ {name} failed"))));
                    } else {
                        lines.push(format!(" {}", fg(C_GREEN, &format!("✓ {name}"))));
                    }
                }
                TranscriptEntry::Error(text) => {
                    lines.push(String::new());
                    lines.push(format!(" {}", fg(C_ERROR, &format!("✗ {text}"))));
                }
                TranscriptEntry::Separator => {
                    // pi separates turns with whitespace, not rules.
                    lines.push(String::new());
                }
            }
        }
        // While a turn is in flight and the assistant hasn't started replying yet,
        // show a working indicator so the user isn't staring at a blank screen.
        if self.running && !matches!(self.entries.last(), Some(TranscriptEntry::AssistantText(_))) {
            lines.push(String::new());
            lines.push(format!(" {}", fg(C_ACCENT, "⠿ working…")));
        }
        lines
    }
}

// ── Component wrappers ────────────────────────────────────────────────────────

/// A `pi_tui::Component` that renders a `TranscriptState`.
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

/// A `pi_tui::Component` that renders the footer status line.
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
        // pi: a dim two-line footer — path on top, status-left / model-right below,
        // plus a dim key-hint line.
        let st = self.state.lock().unwrap();
        let w = width.max(1) as usize;
        let cwd = if st.cwd.is_empty() {
            "~".to_string()
        } else {
            st.cwd.clone()
        };
        let line1 = fg(C_DIM, &truncate_plain(&cwd, w));
        let status = if st.running { "working…" } else { "ready" };
        let model = st.model_id.as_str();
        let used = status.chars().count() + model.chars().count();
        let pad = w.saturating_sub(used).max(1);
        let line2 = fg(
            C_DIM,
            &truncate_plain(&format!("{status}{}{model}", " ".repeat(pad)), w),
        );
        let line3 = fg(C_DIM, "enter send · ctrl+c quit · /quit exit");
        vec![line1, line2, line3]
    }

    fn invalidate(&mut self) {}
}

/// A `pi_tui::Component` that renders the shared input `Editor` (so the input box
/// is actually visible — the editor is mutated under the same `Arc<Mutex<_>>` by
/// the event loop). Renders an accent `❯` caret below a full-width border; the
/// editor draws its own cursor.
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
        // pi: the input sits below a full-width border, with an accent prompt caret.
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

// ── Crossterm pump (thin, untested) ──────────────────────────────────────────

/// Run interactive mode. This function owns the real terminal and the crossterm
/// event loop. It is intentionally kept minimal — no business logic lives here.
///
/// # Soundness
///
/// The in-flight `harness.prompt(...)` future is held in `pending` and driven on
/// THIS task via `tokio::select!` — it borrows `&harness` and never escapes the
/// stack frame, so no `'static`/`Send` lifetime laundering (and no `unsafe`) is
/// needed. This matches pi's single-event-loop model.
///
/// # Keys
/// - **Enter** — submit the editor's text as a new prompt (when idle).
/// - **Ctrl+C** — abort the in-flight run (if any), then exit.
/// - **Ctrl+D** — abort the in-flight run (if any), then exit.
/// - Typing `/quit` and pressing Enter — abort the in-flight run (if any), then exit.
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

    let model_id = harness.get_model().await.id.clone();
    let state = Arc::new(std::sync::Mutex::new(TranscriptState::new(model_id)));

    // Channel: harness subscriber → main loop.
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

    // Build component tree. The editor is shared (Arc<Mutex>) so it can be BOTH
    // rendered by EditorView (in the tree) and mutated by the event loop.
    let transcript_view = TranscriptView::new(Arc::clone(&state));
    let footer_view = FooterView::new(Arc::clone(&state));
    let editor = {
        let mut e = Editor::new();
        e.set_focused(true);
        Arc::new(std::sync::Mutex::new(e))
    };

    // pi has no top banner; the bordered input + dim footer carry the chrome.
    state.lock().unwrap().cwd = footer_cwd();
    tui.root.add(transcript_view);
    tui.root.add(EditorView::new(Arc::clone(&editor)));
    tui.root.add(footer_view);

    tui.terminal_mut().enter();
    tui.render();

    // The in-flight prompt future, driven on THIS task (borrows `&harness`).
    type PromptFut<'a> =
        Pin<Box<dyn Future<Output = Result<AssistantMessage, AgentHarnessError>> + 'a>>;
    let mut pending: Option<PromptFut<'_>> = None;

    // Async crossterm event source.
    let mut events = EventStream::new();

    loop {
        // `select!` over: (a) harness events, (b) the in-flight prompt completing,
        // (c) terminal key/resize events. All futures are driven on this one task.
        tokio::select! {
            // (a) Harness event → reduce + render.
            maybe_ev = event_rx.recv() => {
                if let Some(ev) = maybe_ev {
                    state.lock().unwrap().apply_event(&ev);
                    tui.root.invalidate();
                    tui.render();
                }
            }

            // (b) The in-flight prompt completed → clear it, mark not-running.
            res = async { pending.as_mut().unwrap().await }, if pending.is_some() => {
                pending = None;
                let _ = res; // errors are surfaced via the transcript / events
                state.lock().unwrap().running = false;
                tui.root.invalidate();
                tui.render();
            }

            // (c) Terminal event.
            maybe_term = events.next() => {
                let term_ev = match maybe_term {
                    Some(Ok(ev)) => ev,
                    Some(Err(e)) => return Err(format!("crossterm event error: {}", e)),
                    None => {
                        // Event stream ended (stdin closed) → abort + exit.
                        if pending.is_some() {
                            abort_and_drain(harness, &mut pending).await;
                        }
                        tui.terminal_mut().leave();
                        return Ok(());
                    }
                };

                match term_ev {
                    Event::Key(key) => {
                        // Windows emits BOTH a Press and a Release event for every
                        // keystroke; without this guard each character is handled
                        // (and inserted) twice. Only act on Press/Repeat.
                        if key.kind == KeyEventKind::Release {
                            continue;
                        }
                        // Ctrl+C / Ctrl+D → abort any in-flight run, then exit.
                        if key.modifiers.contains(CM::CONTROL)
                            && matches!(key.code, CK::Char('c') | CK::Char('d'))
                        {
                            if pending.is_some() {
                                abort_and_drain(harness, &mut pending).await;
                            }
                            tui.terminal_mut().leave();
                            return Ok(());
                        }

                        // Enter → submit (when idle and not holding Shift).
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

                                // Drive the prompt on THIS task: borrow `&harness`,
                                // pin the future into `pending`, and let the `select!`
                                // poll it to completion alongside everything else.
                                pending = Some(Box::pin(async move {
                                    harness.prompt(&trimmed, &[]).await
                                }));
                                continue;
                            }
                        }

                        // Forward key to editor.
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

/// Abort the in-flight run cleanly. `harness.abort()` cancels the run's token and
/// then `wait_for_idle`s on the run to settle — but the run only settles when its
/// future (`pending`) is polled to completion. Since both live on this one task,
/// we drive them CONCURRENTLY with `tokio::join!` to avoid a deadlock: `abort`
/// signals cancellation, `pending` observes it and finishes (emitting the
/// settle/done signal), then `abort`'s `wait_for_idle` returns.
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

    // Helpers to build minimal AgentMessages for events.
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
    fn tool_start_and_end_appear_in_order() {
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

        assert_eq!(
            s.entries[0],
            TranscriptEntry::ToolStart {
                name: "read".into()
            }
        );
        assert_eq!(
            s.entries[1],
            TranscriptEntry::ToolEnd {
                name: "read".into(),
                is_error: false
            }
        );
    }

    #[test]
    fn tool_error_flag_preserved() {
        let mut s = make_state();
        s.apply_event(&AgentEvent::ToolExecutionEnd {
            tool_call_id: "c1".into(),
            tool_name: "bash".into(),
            result: pi_agent::AgentToolResult::error("fail"),
            is_error: true,
        });
        assert_eq!(
            s.entries[0],
            TranscriptEntry::ToolEnd {
                name: "bash".into(),
                is_error: true
            }
        );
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
        // The no-response repro: a turn with NO streamed TextDelta must still
        // render the reply from the final MessageEnd message.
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
        use pi_ai::{AssistantMessage, AssistantMessageEvent, Content, StopReason, Usage};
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
        assert_eq!(
            assistant.len(),
            1,
            "should reconcile into ONE assistant entry, got: {:?}",
            s.entries
        );
        assert!(matches!(assistant[0], TranscriptEntry::AssistantText(t) if t == "Hello!"));
    }

    #[test]
    fn working_indicator_shown_while_running() {
        let mut s = make_state();
        s.push_user("hi"); // running = true, no assistant reply yet
        let joined = s.render_transcript(80).join("\n");
        assert!(
            joined.contains("working"),
            "expected a working indicator while running: {:?}",
            joined
        );
    }

    // ── Rendering via TestTerminal ───────────────────────────────────────────

    #[test]
    fn render_user_message_contains_label_and_text() {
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
    fn render_tool_start_contains_name() {
        let mut s = make_state();
        s.apply_event(&AgentEvent::ToolExecutionStart {
            tool_call_id: "c1".into(),
            tool_name: "grep".into(),
            args: Value::Null,
        });
        let lines = s.render_transcript(80);
        let joined = lines.join("\n");
        assert!(
            joined.contains("grep"),
            "Missing tool name in: {:?}",
            joined
        );
    }

    #[test]
    fn render_tool_error_shown_distinctly() {
        let mut s = make_state();
        s.apply_event(&AgentEvent::ToolExecutionEnd {
            tool_call_id: "c1".into(),
            tool_name: "bash".into(),
            result: pi_agent::AgentToolResult::error("oops"),
            is_error: true,
        });
        let lines = s.render_transcript(80);
        let joined = lines.join("\n");
        assert!(
            joined.contains("failed"),
            "Expected 'failed' marker in: {:?}",
            joined
        );
    }

    #[test]
    fn render_full_conversation_via_test_terminal() {
        // Feed a complete synthetic conversation through the reducer and render
        // via a TestTerminal. Verifies: no panic, non-empty output, key strings present.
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

        // Render via TestTerminal.
        let mut term = TestTerminal::new(80, 24);
        let lines = s.render_transcript(80);
        for (i, line) in lines.iter().enumerate() {
            term.write_str(line);
            if i + 1 < lines.len() {
                term.write_str("\n");
            }
        }

        let written = term.written();
        assert!(!written.is_empty(), "Expected non-empty render output");
        assert!(written.contains("hello"), "Expected user text");
        assert!(written.contains("Hi there!"), "Expected assistant text");
        assert!(written.contains("read"), "Expected tool name");
    }

    #[test]
    fn footer_shows_model_and_ready_status() {
        let state = Arc::new(std::sync::Mutex::new(make_state()));
        let footer = FooterView::new(Arc::clone(&state)).render(80).join("\n");
        assert!(footer.contains("test-model"), "Missing model: {:?}", footer);
        assert!(footer.contains("ready"), "Missing status: {:?}", footer);
    }

    #[test]
    fn footer_shows_running_when_in_flight() {
        let state = Arc::new(std::sync::Mutex::new(make_state()));
        state.lock().unwrap().running = true;
        let footer = FooterView::new(Arc::clone(&state)).render(80).join("\n");
        assert!(
            footer.contains("working"),
            "Expected 'working' status in footer: {:?}",
            footer
        );
    }

    // ── Editor view (the black-screen regression) ────────────────────────────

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
        assert!(
            joined.contains("❯"),
            "expected the input prompt caret in: {:?}",
            joined
        );
        assert!(
            joined.contains("hello world"),
            "expected the typed text to be rendered in: {:?}",
            joined
        );
    }

    #[test]
    fn editor_view_shows_input_line_even_when_empty() {
        // The black-screen bug: an empty focused editor must still render a
        // visible input line so the user sees where to type.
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
            "expected a visible input prompt for an empty editor: {:?}",
            lines
        );
    }

    #[test]
    fn footer_is_dim_two_line_with_cwd_and_model() {
        let state = Arc::new(std::sync::Mutex::new(make_state()));
        {
            let mut s = state.lock().unwrap();
            s.cwd = "~/proj".into();
        }
        let view = FooterView::new(Arc::clone(&state));
        let lines = view.render(80);
        assert!(lines.len() >= 2, "footer should have ≥2 lines: {:?}", lines);
        assert!(
            lines[0].contains("~/proj"),
            "line 1 should show cwd: {:?}",
            lines
        );
        assert!(
            lines[1].contains("test-model"),
            "line 2 should show model: {:?}",
            lines
        );
        // dim color applied.
        assert!(
            lines[0].contains("38;2;102;102;102"),
            "footer should be dim: {:?}",
            lines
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

        // After the turn:
        // - running should be false (AgentEnd received)
        // - transcript should contain "42" from assistant
        let locked = state.lock().unwrap();
        assert!(!locked.running, "running should be false after agent_end");
        let has_assistant_text = locked
            .entries
            .iter()
            .any(|e| matches!(e, TranscriptEntry::AssistantText(t) if t.contains("42")));
        assert!(
            has_assistant_text,
            "Expected assistant text with '42' in entries: {:?}",
            locked.entries
        );
    }
}
