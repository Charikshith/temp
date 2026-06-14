use crossterm::{cursor, event::EnableMouseCapture, execute, terminal as ct, QueueableCommand};
use std::io::{self, Write};

pub trait Terminal {
    fn size(&self) -> (u16, u16);
    fn write_str(&mut self, s: &str);
    fn flush(&mut self);
    fn enter(&mut self);
    fn leave(&mut self);
    fn hide_cursor(&mut self);
    fn show_cursor(&mut self);
}

// ── CrosstermTerminal ────────────────────────────────────────────────────────

pub struct CrosstermTerminal {
    stdout: io::Stdout,
}

impl CrosstermTerminal {
    pub fn new() -> Self {
        Self {
            stdout: io::stdout(),
        }
    }
}

impl Default for CrosstermTerminal {
    fn default() -> Self {
        Self::new()
    }
}

impl Terminal for CrosstermTerminal {
    fn size(&self) -> (u16, u16) {
        ct::size().unwrap_or((80, 24))
    }

    fn write_str(&mut self, s: &str) {
        let _ = self.stdout.write_all(s.as_bytes());
    }

    fn flush(&mut self) {
        let _ = self.stdout.flush();
    }

    fn enter(&mut self) {
        let _ = ct::enable_raw_mode();
        let _ = execute!(
            self.stdout,
            ct::EnterAlternateScreen,
            EnableMouseCapture,
            cursor::Hide
        );
    }

    fn leave(&mut self) {
        let _ = execute!(
            self.stdout,
            ct::LeaveAlternateScreen,
            crossterm::event::DisableMouseCapture,
            cursor::Show
        );
        let _ = ct::disable_raw_mode();
    }

    fn hide_cursor(&mut self) {
        let _ = self.stdout.queue(cursor::Hide);
    }

    fn show_cursor(&mut self) {
        let _ = self.stdout.queue(cursor::Show);
    }
}

// ── TestTerminal ─────────────────────────────────────────────────────────────

pub struct TestTerminal {
    pub buffer: String,
    pub cols: u16,
    pub rows: u16,
}

impl TestTerminal {
    pub fn new(cols: u16, rows: u16) -> Self {
        Self {
            buffer: String::new(),
            cols,
            rows,
        }
    }

    pub fn written(&self) -> &str {
        &self.buffer
    }

    pub fn clear_buffer(&mut self) {
        self.buffer.clear();
    }
}

impl Terminal for TestTerminal {
    fn size(&self) -> (u16, u16) {
        (self.cols, self.rows)
    }

    fn write_str(&mut self, s: &str) {
        self.buffer.push_str(s);
    }

    fn flush(&mut self) {}
    fn enter(&mut self) {}
    fn leave(&mut self) {}
    fn hide_cursor(&mut self) {}
    fn show_cursor(&mut self) {}
}

// ── Tests ────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_terminal_captures_writes() {
        let mut t = TestTerminal::new(80, 24);
        t.write_str("hello");
        t.write_str(" world");
        assert_eq!(t.written(), "hello world");
    }

    #[test]
    fn test_terminal_clear_buffer() {
        let mut t = TestTerminal::new(80, 24);
        t.write_str("data");
        t.clear_buffer();
        assert_eq!(t.written(), "");
    }

    #[test]
    fn test_terminal_size() {
        let t = TestTerminal::new(100, 50);
        assert_eq!(t.size(), (100, 50));
    }
}
