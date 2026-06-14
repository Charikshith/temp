use crate::component::Component;
use crate::input::{HandleKey, KeyCode, KeyEvent};

pub struct Editor {
    lines: Vec<String>,
    cursor_row: usize,
    cursor_col: usize,
    focused: bool,
}

impl Editor {
    pub fn new() -> Self {
        Self {
            lines: vec![String::new()],
            cursor_row: 0,
            cursor_col: 0,
            focused: false,
        }
    }

    pub fn text(&self) -> String {
        self.lines.join("\n")
    }

    pub fn set_text(&mut self, text: &str) {
        self.lines = text.split('\n').map(|s| s.to_string()).collect();
        if self.lines.is_empty() {
            self.lines.push(String::new());
        }
        self.cursor_row = self.lines.len() - 1;
        self.cursor_col = self.lines[self.cursor_row].len();
    }

    pub fn cursor_position(&self) -> (usize, usize) {
        (self.cursor_row, self.cursor_col)
    }

    pub fn set_focused(&mut self, focused: bool) {
        self.focused = focused;
    }

    fn current_line_len(&self) -> usize {
        self.lines[self.cursor_row].len()
    }

    fn insert_char(&mut self, c: char) {
        let col = self.cursor_col;
        self.lines[self.cursor_row].insert(col, c);
        self.cursor_col += c.len_utf8();
    }

    fn delete_char_before(&mut self) {
        if self.cursor_col > 0 {
            let col = self.cursor_col;
            let line = &mut self.lines[self.cursor_row];
            // Find the char boundary before col
            let prev = line[..col]
                .char_indices()
                .last()
                .map(|(i, _)| i)
                .unwrap_or(0);
            line.remove(prev);
            self.cursor_col = prev;
        } else if self.cursor_row > 0 {
            // Merge with previous line
            let current = self.lines.remove(self.cursor_row);
            self.cursor_row -= 1;
            self.cursor_col = self.lines[self.cursor_row].len();
            self.lines[self.cursor_row].push_str(&current);
        }
    }

    fn delete_char_after(&mut self) {
        let col = self.cursor_col;
        let line_len = self.current_line_len();
        if col < line_len {
            self.lines[self.cursor_row].remove(col);
        } else if self.cursor_row + 1 < self.lines.len() {
            let next = self.lines.remove(self.cursor_row + 1);
            self.lines[self.cursor_row].push_str(&next);
        }
    }
}

impl Default for Editor {
    fn default() -> Self {
        Self::new()
    }
}

impl Component for Editor {
    fn render(&self, _width: u16) -> Vec<String> {
        self.lines
            .iter()
            .enumerate()
            .map(|(row, line)| {
                if row == self.cursor_row && self.focused {
                    let col = self.cursor_col;
                    let before = &line[..col];
                    let after = &line[col..];
                    format!("{}|{}", before, after)
                } else {
                    line.clone()
                }
            })
            .collect()
    }

    fn invalidate(&mut self) {}
}

impl HandleKey for Editor {
    fn handle_key(&mut self, key: &KeyEvent) -> bool {
        match &key.code {
            KeyCode::Char(c) => {
                if key.modifiers.ctrl {
                    match c {
                        'a' => {
                            self.cursor_col = 0;
                            true
                        }
                        'e' => {
                            self.cursor_col = self.current_line_len();
                            true
                        }
                        'u' => {
                            let col = self.cursor_col;
                            self.lines[self.cursor_row].drain(..col);
                            self.cursor_col = 0;
                            true
                        }
                        'k' => {
                            let col = self.cursor_col;
                            self.lines[self.cursor_row].truncate(col);
                            true
                        }
                        'w' => {
                            // Kill word backward
                            let col = self.cursor_col;
                            if col == 0 {
                                return true;
                            }
                            let line = &self.lines[self.cursor_row];
                            let prefix = &line[..col];
                            // Find start of previous word
                            let trimmed = prefix.trim_end();
                            let word_start = trimmed
                                .rfind(|c: char| c.is_whitespace())
                                .map(|i| i + 1)
                                .unwrap_or(0);
                            let new_line = format!("{}{}", &line[..word_start], &line[col..]);
                            self.lines[self.cursor_row] = new_line;
                            self.cursor_col = word_start;
                            true
                        }
                        _ => false,
                    }
                } else {
                    self.insert_char(*c);
                    true
                }
            }
            KeyCode::Enter => {
                let col = self.cursor_col;
                let rest = self.lines[self.cursor_row][col..].to_string();
                self.lines[self.cursor_row].truncate(col);
                self.cursor_row += 1;
                self.lines.insert(self.cursor_row, rest);
                self.cursor_col = 0;
                true
            }
            KeyCode::Backspace => {
                self.delete_char_before();
                true
            }
            KeyCode::Delete => {
                self.delete_char_after();
                true
            }
            KeyCode::Left => {
                if self.cursor_col > 0 {
                    let col = self.cursor_col;
                    self.cursor_col = self.lines[self.cursor_row][..col]
                        .char_indices()
                        .last()
                        .map(|(i, _)| i)
                        .unwrap_or(0);
                } else if self.cursor_row > 0 {
                    self.cursor_row -= 1;
                    self.cursor_col = self.current_line_len();
                }
                true
            }
            KeyCode::Right => {
                let line_len = self.current_line_len();
                if self.cursor_col < line_len {
                    let c = self.lines[self.cursor_row][self.cursor_col..]
                        .chars()
                        .next()
                        .unwrap_or('\0');
                    self.cursor_col += c.len_utf8();
                } else if self.cursor_row + 1 < self.lines.len() {
                    self.cursor_row += 1;
                    self.cursor_col = 0;
                }
                true
            }
            KeyCode::Up => {
                if self.cursor_row > 0 {
                    self.cursor_row -= 1;
                    self.cursor_col = self.cursor_col.min(self.current_line_len());
                }
                true
            }
            KeyCode::Down => {
                if self.cursor_row + 1 < self.lines.len() {
                    self.cursor_row += 1;
                    self.cursor_col = self.cursor_col.min(self.current_line_len());
                }
                true
            }
            KeyCode::Home => {
                self.cursor_col = 0;
                true
            }
            KeyCode::End => {
                self.cursor_col = self.current_line_len();
                true
            }
            _ => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::input::KeyEvent;

    #[test]
    fn insert_char() {
        let mut ed = Editor::new();
        ed.handle_key(&KeyEvent::new(KeyCode::Char('a')));
        assert_eq!(ed.text(), "a");
    }

    #[test]
    fn enter_creates_newline() {
        let mut ed = Editor::new();
        ed.handle_key(&KeyEvent::new(KeyCode::Char('a')));
        ed.handle_key(&KeyEvent::new(KeyCode::Enter));
        ed.handle_key(&KeyEvent::new(KeyCode::Char('b')));
        assert_eq!(ed.text(), "a\nb");
    }

    #[test]
    fn backspace_at_start_merges() {
        let mut ed = Editor::new();
        ed.handle_key(&KeyEvent::new(KeyCode::Char('a')));
        ed.handle_key(&KeyEvent::new(KeyCode::Enter));
        ed.handle_key(&KeyEvent::new(KeyCode::Backspace));
        assert_eq!(ed.text(), "a");
        assert_eq!(ed.cursor_row, 0);
    }

    #[test]
    fn ctrl_k_kills_to_end() {
        let mut ed = Editor::new();
        for c in "hello".chars() {
            ed.handle_key(&KeyEvent::new(KeyCode::Char(c)));
        }
        // Move to position 2
        ed.cursor_col = 2;
        ed.handle_key(&KeyEvent::ctrl(KeyCode::Char('k')));
        assert_eq!(ed.lines[0], "he");
    }

    #[test]
    fn ctrl_u_kills_to_start() {
        let mut ed = Editor::new();
        for c in "hello".chars() {
            ed.handle_key(&KeyEvent::new(KeyCode::Char(c)));
        }
        ed.handle_key(&KeyEvent::ctrl(KeyCode::Char('u')));
        assert_eq!(ed.lines[0], "");
        assert_eq!(ed.cursor_col, 0);
    }
}
