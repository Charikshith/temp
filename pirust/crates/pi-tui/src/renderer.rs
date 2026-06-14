use crate::component::{Component, Container};
use crate::terminal::Terminal;

/// Orchestrates differential rendering of a component tree to a [`Terminal`].
///
/// `pi-tui` does NOT own an event loop. The consumer (e.g. the coding-agent CLI)
/// drives the UI directly: read a terminal event, map it with
/// [`crate::input::crossterm_to_key`], dispatch it to the focused component via
/// [`crate::input::HandleKey::handle_key`], then call [`Tui::render`] to repaint.
/// In other words the loop is owned by the caller:
/// `read event -> handle_key on focused component -> render`.
pub struct Tui<T: Terminal> {
    pub root: Container,
    terminal: T,
    previous_lines: Vec<String>,
    previous_width: u16,
    previous_height: u16,
    cursor_row: usize,
    pub focused: Option<usize>,
    full_redraw_count: usize,
}

impl<T: Terminal> Tui<T> {
    pub fn new(terminal: T) -> Self {
        Self {
            root: Container::new(),
            terminal,
            previous_lines: Vec::new(),
            previous_width: 0,
            previous_height: 0,
            cursor_row: 0,
            focused: None,
            full_redraw_count: 0,
        }
    }

    pub fn set_focus(&mut self, idx: Option<usize>) {
        self.focused = idx;
    }

    pub fn full_redraws(&self) -> usize {
        self.full_redraw_count
    }

    pub fn terminal(&self) -> &T {
        &self.terminal
    }

    pub fn terminal_mut(&mut self) -> &mut T {
        &mut self.terminal
    }

    pub fn render(&mut self) {
        let (cols, rows) = self.terminal.size();
        let new_lines = self.root.render(cols);

        self.terminal.write_str("\x1b[?2026h"); // begin synchronized output

        if self.previous_lines.is_empty() {
            // Strategy 1: First render
            for (i, line) in new_lines.iter().enumerate() {
                self.terminal.write_str(line);
                if i + 1 < new_lines.len() {
                    self.terminal.write_str("\r\n");
                }
            }
            if !new_lines.is_empty() {
                self.cursor_row = new_lines.len() - 1;
            }
        } else if (cols != self.previous_width && self.previous_width != 0)
            || (rows != self.previous_height && self.previous_height != 0)
        {
            // Strategy 2: Full redraw on resize
            self.terminal.write_str("\x1b[2J\x1b[H\x1b[3J");
            for (i, line) in new_lines.iter().enumerate() {
                self.terminal.write_str(line);
                if i + 1 < new_lines.len() {
                    self.terminal.write_str("\r\n");
                }
            }
            if !new_lines.is_empty() {
                self.cursor_row = new_lines.len() - 1;
            }
            self.full_redraw_count += 1;
        } else {
            // Strategy 3: Minimal line diff.
            //
            // Find the first and last lines whose CONTENT actually changed (compared
            // over the common prefix), then handle appended / removed tail lines
            // explicitly. This keeps the emitted ops minimal: unchanged middle lines
            // are never re-emitted, removed tail lines are cleared rather than the
            // whole frame being rewritten. Faithful to pi's tui.ts deletion handling.
            let max_lines = new_lines.len().max(self.previous_lines.len());
            let mut first_changed: Option<usize> = None;
            let mut last_changed: usize = 0;
            for i in 0..max_lines {
                let old_line = self.previous_lines.get(i).map(String::as_str).unwrap_or("");
                let new_line = new_lines.get(i).map(String::as_str).unwrap_or("");
                if old_line != new_line {
                    if first_changed.is_none() {
                        first_changed = Some(i);
                    }
                    last_changed = i;
                }
            }

            if let Some(first) = first_changed {
                // Move cursor to the first changed line.
                let diff = first as i64 - self.cursor_row as i64;
                if diff > 0 {
                    self.terminal.write_str(&format!("\x1b[{}B", diff));
                } else if diff < 0 {
                    self.terminal.write_str(&format!("\x1b[{}A", -diff));
                }

                // Re-render changed lines that still exist in the new frame.
                // (Lines beyond new_lines.len() are deletions, cleared below.)
                let render_end = last_changed.min(new_lines.len().saturating_sub(1));
                if first < new_lines.len() {
                    for (offset, line) in new_lines[first..=render_end].iter().enumerate() {
                        if offset > 0 {
                            self.terminal.write_str("\r\n");
                        }
                        self.terminal.write_str("\r\x1b[2K");
                        self.terminal.write_str(line);
                    }
                    self.cursor_row = render_end;
                }

                // Clear any trailing lines that existed before but are gone now.
                if self.previous_lines.len() > new_lines.len() {
                    for _ in new_lines.len()..self.previous_lines.len() {
                        self.terminal.write_str("\r\n\x1b[2K");
                    }
                    // Move cursor back up to the end of the new content.
                    let extra = self.previous_lines.len() - new_lines.len();
                    self.terminal.write_str(&format!("\x1b[{}A", extra));
                }
            }
        }

        self.previous_width = cols;
        self.previous_height = rows;
        self.previous_lines = new_lines;

        self.terminal.write_str("\x1b[?2026l"); // end synchronized output
        self.terminal.flush();
    }
}
