use unicode_width::UnicodeWidthChar;

/// Strip ANSI escape sequences (CSI, OSC, APC) from a string.
pub fn strip_ansi(s: &str) -> String {
    let bytes = s.as_bytes();
    let len = bytes.len();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while i < len {
        if bytes[i] == b'\x1b' && i + 1 < len {
            match bytes[i + 1] {
                // CSI: \x1b[ ... (ends at letter A-Za-z)
                b'[' => {
                    i += 2;
                    while i < len && !bytes[i].is_ascii_alphabetic() {
                        i += 1;
                    }
                    i += 1; // skip terminator
                }
                // OSC: \x1b] ... \x07 or ST
                b']' => {
                    i += 2;
                    while i < len && bytes[i] != b'\x07' {
                        if bytes[i] == b'\x1b' && i + 1 < len && bytes[i + 1] == b'\\' {
                            i += 2;
                            break;
                        }
                        i += 1;
                    }
                    if i < len && bytes[i] == b'\x07' {
                        i += 1;
                    }
                }
                // APC: \x1b_ ... \x07
                b'_' => {
                    i += 2;
                    while i < len && bytes[i] != b'\x07' {
                        i += 1;
                    }
                    if i < len {
                        i += 1;
                    }
                }
                _ => {
                    out.push(s.chars().nth(i).unwrap_or('\x1b'));
                    i += 1;
                }
            }
        } else {
            // Push the char at this byte position
            let c = s[i..].chars().next().unwrap_or('\u{fffd}');
            out.push(c);
            i += c.len_utf8();
        }
    }
    out
}

/// Returns the visible width of a string, stripping ANSI sequences first.
pub fn visible_width(s: &str) -> usize {
    let stripped = strip_ansi(s);
    stripped.chars().map(|c| c.width().unwrap_or(0)).sum()
}

/// Word-wrap text to fit within `width` columns, respecting visible width.
pub fn wrap_text(text: &str, width: u16) -> Vec<String> {
    if width == 0 {
        return vec![];
    }
    let w = width as usize;
    let mut lines = Vec::new();

    for paragraph in text.split('\n') {
        if paragraph.is_empty() {
            lines.push(String::new());
            continue;
        }
        let mut current = String::new();
        let mut current_width = 0usize;

        for word in paragraph.split_whitespace() {
            let word_w = visible_width(word);
            if current.is_empty() {
                // First word on line
                if word_w <= w {
                    current.push_str(word);
                    current_width = word_w;
                } else {
                    // Word longer than width: break it
                    let mut buf = String::new();
                    let mut buf_w = 0;
                    for c in word.chars() {
                        let cw = c.width().unwrap_or(0);
                        if buf_w + cw > w {
                            lines.push(buf.clone());
                            buf.clear();
                            buf_w = 0;
                        }
                        buf.push(c);
                        buf_w += cw;
                    }
                    if !buf.is_empty() {
                        current = buf;
                        current_width = buf_w;
                    }
                }
            } else if current_width + 1 + word_w <= w {
                current.push(' ');
                current.push_str(word);
                current_width += 1 + word_w;
            } else {
                lines.push(current.clone());
                current = word.to_string();
                current_width = word_w;
            }
        }
        if !current.is_empty() {
            lines.push(current);
        }
    }
    lines
}

/// Truncate `text` so its visible width is at most `max_width`.
/// If truncation occurs, append `ellipsis`.
pub fn truncate_to_width(text: &str, max_width: usize, ellipsis: &str) -> String {
    let stripped = strip_ansi(text);
    let total: usize = stripped.chars().map(|c| c.width().unwrap_or(0)).sum();
    if total <= max_width {
        return text.to_string();
    }
    let ellipsis_w = visible_width(ellipsis);
    let target = max_width.saturating_sub(ellipsis_w);
    let mut out = String::new();
    let mut w = 0;
    for c in stripped.chars() {
        let cw = c.width().unwrap_or(0);
        if w + cw > target {
            break;
        }
        out.push(c);
        w += cw;
    }
    out.push_str(ellipsis);
    out
}

// ── Tests ────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn visible_width_empty() {
        assert_eq!(visible_width(""), 0);
    }

    #[test]
    fn visible_width_ascii() {
        assert_eq!(visible_width("hello"), 5);
    }

    #[test]
    fn visible_width_ansi() {
        assert_eq!(visible_width("\x1b[31mhi\x1b[0m"), 2);
    }

    #[test]
    fn visible_width_cjk() {
        assert_eq!(visible_width("日本"), 4);
    }

    #[test]
    fn wrap_basic() {
        let lines = wrap_text("hello world", 5);
        assert_eq!(lines, vec!["hello", "world"]);
    }

    #[test]
    fn wrap_fits() {
        let lines = wrap_text("hi", 10);
        assert_eq!(lines, vec!["hi"]);
    }

    #[test]
    fn truncate_short() {
        // No truncation needed
        let r = truncate_to_width("hello", 10, "...");
        assert_eq!(r, "hello");
    }

    #[test]
    fn truncate_long() {
        let r = truncate_to_width("hello world", 8, "...");
        assert_eq!(r, "hello...");
    }
}
