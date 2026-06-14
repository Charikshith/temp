//! Shared SSE byte-buffered line reader for provider HTTP responses.
//!
//! Port of the UTF-8-safe buffering in pi-agent/src/proxy.rs. Reads bytes off
//! a reqwest `bytes_stream()`, buffers them, and yields complete `data: ` lines
//! across chunk boundaries without corrupting multi-byte UTF-8 characters.

/// Extract the JSON payload from a `data: ` SSE line. Returns `None` for
/// comment lines, blank lines, `event:` fields, and `[DONE]` sentinel.
pub fn parse_data_line(line: &str) -> Option<&str> {
    let payload = line.strip_prefix("data: ")?.trim();
    if payload.is_empty() || payload == "[DONE]" {
        None
    } else {
        Some(payload)
    }
}

/// Returns true if the line is the `data: [DONE]` OpenAI sentinel.
pub fn is_done_sentinel(line: &str) -> bool {
    line.trim() == "data: [DONE]" || line.trim() == "data:[DONE]"
}

/// Byte-buffered SSE reader. Iterates over raw response bytes, buffers them,
/// splits on `\n`, and yields each complete line as a `String`.
///
/// This is the same pattern as `pi-agent/src/proxy.rs::run_proxy_stream`.
/// A multi-byte UTF-8 character whose bytes straddle a chunk boundary is only
/// decoded once the full byte sequence has arrived.
pub struct SseBytesReader {
    buffer: Vec<u8>,
}

impl SseBytesReader {
    pub fn new() -> Self {
        SseBytesReader { buffer: Vec::new() }
    }

    /// Feed one chunk of bytes into the buffer and drain all complete lines.
    /// Caller should call `flush()` after the byte stream ends.
    pub fn feed(&mut self, chunk: &[u8]) -> Vec<String> {
        self.buffer.extend_from_slice(chunk);
        self.drain_lines()
    }

    /// Flush any remaining bytes in the buffer as a final (possibly incomplete)
    /// line. Call once after the byte stream is exhausted.
    pub fn flush(&mut self) -> Option<String> {
        if self.buffer.is_empty() {
            return None;
        }
        let line = String::from_utf8_lossy(&self.buffer)
            .trim_end_matches(['\r', '\n'])
            .to_string();
        self.buffer.clear();
        if line.is_empty() {
            None
        } else {
            Some(line)
        }
    }

    fn drain_lines(&mut self) -> Vec<String> {
        let mut lines = Vec::new();
        while let Some(nl) = self.buffer.iter().position(|&b| b == b'\n') {
            let line_bytes: Vec<u8> = self.buffer.drain(..=nl).collect();
            let line = String::from_utf8_lossy(&line_bytes);
            let line = line.trim_end_matches(['\r', '\n']).to_string();
            lines.push(line);
        }
        lines
    }
}

impl Default for SseBytesReader {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_chunk_single_line() {
        let mut r = SseBytesReader::new();
        let lines = r.feed(b"data: hello\n");
        assert_eq!(lines, vec!["data: hello"]);
    }

    #[test]
    fn multiple_lines_in_one_chunk() {
        let mut r = SseBytesReader::new();
        let lines = r.feed(b"data: a\ndata: b\ndata: c\n");
        assert_eq!(lines, vec!["data: a", "data: b", "data: c"]);
    }

    #[test]
    fn line_split_across_two_chunks() {
        let mut r = SseBytesReader::new();
        let first = r.feed(b"data: hel");
        assert!(first.is_empty(), "no complete line yet");
        let second = r.feed(b"lo\n");
        assert_eq!(second, vec!["data: hello"]);
    }

    #[test]
    fn crlf_line_endings_trimmed() {
        let mut r = SseBytesReader::new();
        let lines = r.feed(b"data: hi\r\n");
        assert_eq!(lines, vec!["data: hi"]);
    }

    #[test]
    fn flush_yields_unterminated_trailing_line() {
        let mut r = SseBytesReader::new();
        let _ = r.feed(b"data: incomplete");
        let flushed = r.flush();
        assert_eq!(flushed, Some("data: incomplete".into()));
    }

    #[test]
    fn flush_empty_buffer_returns_none() {
        let mut r = SseBytesReader::new();
        assert_eq!(r.flush(), None);
    }

    #[test]
    fn multibyte_char_split_across_chunks() {
        // 😀 is F0 9F 98 80 (4 bytes). Split it in the middle.
        let payload = "data: hi 😀 world\n";
        let all_bytes = payload.as_bytes();
        // emoji starts at "data: hi ".len() = 9
        let emoji_offset = payload.find('😀').unwrap();
        let split = emoji_offset + 2; // in the middle of the 4-byte sequence

        let mut r = SseBytesReader::new();
        let first = r.feed(&all_bytes[..split]);
        assert!(first.is_empty());
        let second = r.feed(&all_bytes[split..]);
        assert_eq!(second, vec!["data: hi 😀 world"]);
    }

    #[test]
    fn parse_data_line_strips_prefix() {
        assert_eq!(
            parse_data_line("data: {\"type\":\"start\"}"),
            Some("{\"type\":\"start\"}")
        );
    }

    #[test]
    fn parse_data_line_ignores_comment() {
        assert_eq!(parse_data_line(": keep-alive"), None);
    }

    #[test]
    fn parse_data_line_ignores_done_sentinel() {
        assert_eq!(parse_data_line("data: [DONE]"), None);
    }

    #[test]
    fn parse_data_line_ignores_blank() {
        assert_eq!(parse_data_line(""), None);
    }

    #[test]
    fn is_done_sentinel_matches() {
        assert!(is_done_sentinel("data: [DONE]"));
    }

    #[test]
    fn is_done_sentinel_no_match_for_data() {
        assert!(!is_done_sentinel("data: {\"type\":\"message_stop\"}"));
    }
}
