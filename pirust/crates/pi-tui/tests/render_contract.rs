use pi_tui::{
    component::Component,
    components::{Loader, Text},
    renderer::Tui,
    terminal::TestTerminal,
};

fn make_tui(cols: u16, rows: u16) -> Tui<TestTerminal> {
    let terminal = TestTerminal::new(cols, rows);
    Tui::new(terminal)
}

/// A test component that renders a fixed set of literal lines, one per element.
/// Gives precise control over frame content for differential-render assertions.
struct Lines(Vec<String>);

impl Lines {
    fn new<I, S>(lines: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Lines(lines.into_iter().map(Into::into).collect())
    }
}

impl Component for Lines {
    fn render(&self, _width: u16) -> Vec<String> {
        self.0.clone()
    }
    fn invalidate(&mut self) {}
}

#[test]
fn first_render_has_sync_markers_and_content() {
    let mut tui = make_tui(80, 24);
    tui.root.add(Text::new("hello"));
    tui.root.add(Loader::new("loading"));
    tui.render();

    let buf = tui.terminal().written().to_string();
    assert!(buf.contains("\x1b[?2026h"), "Missing sync start marker");
    assert!(buf.contains("\x1b[?2026l"), "Missing sync end marker");
    assert!(buf.contains("hello"), "Missing 'hello'");
}

#[test]
fn single_line_change_no_full_redraw() {
    let mut tui = make_tui(80, 24);
    tui.root.add(Text::new("hello"));
    tui.render();
    tui.terminal_mut().clear_buffer();

    // Clear and re-add with new content
    tui.root.clear();
    tui.root.add(Text::new("world"));
    tui.render();

    let buf = tui.terminal().written().to_string();
    assert!(buf.contains("world"), "Expected 'world' in diff output");
    assert!(
        !buf.contains("\x1b[2J"),
        "Unexpected full redraw on content change"
    );
}

#[test]
fn width_change_triggers_full_redraw() {
    let mut tui = make_tui(80, 24);
    tui.root.add(Text::new("hello"));
    tui.render();
    tui.terminal_mut().clear_buffer();
    tui.terminal_mut().cols = 40;
    tui.render();

    let buf = tui.terminal().written().to_string();
    assert!(
        buf.contains("\x1b[2J"),
        "Expected full redraw on width change"
    );
}

/// MINIMALITY: changing only one middle line of a 3+ line frame must emit
/// only that line's region — the unchanged lines' text must NOT reappear in
/// the delta buffer. This is the core guarantee of the differential renderer.
#[test]
fn middle_line_change_is_minimal() {
    let mut tui = make_tui(80, 24);
    tui.root
        .add(Lines::new(["AAA_first", "BBB_middle", "CCC_last"]));
    tui.render();
    tui.terminal_mut().clear_buffer();

    // Change ONLY the middle line.
    tui.root.clear();
    tui.root
        .add(Lines::new(["AAA_first", "XXX_changed", "CCC_last"]));
    tui.render();

    let buf = tui.terminal().written().to_string();
    assert!(buf.contains("XXX_changed"), "Changed line must be emitted");
    assert!(
        !buf.contains("AAA_first"),
        "Unchanged first line must NOT be re-emitted"
    );
    assert!(
        !buf.contains("CCC_last"),
        "Unchanged last line must NOT be re-emitted"
    );
    assert!(
        !buf.contains("\x1b[2J"),
        "Must not full-redraw on a single middle-line change"
    );
}

/// APPEND-ONLY: rendering N lines then N+2 lines (same first N) must write
/// only the 2 new tail lines; the unchanged prefix must not be re-emitted.
#[test]
fn append_only_writes_new_tail() {
    let mut tui = make_tui(80, 24);
    tui.root.add(Lines::new(["line_0", "line_1", "line_2"]));
    tui.render();
    tui.terminal_mut().clear_buffer();

    // Append two lines; first three unchanged.
    tui.root.clear();
    tui.root.add(Lines::new([
        "line_0", "line_1", "line_2", "tail_A", "tail_B",
    ]));
    tui.render();

    let buf = tui.terminal().written().to_string();
    assert!(buf.contains("tail_A"), "New tail line A must be emitted");
    assert!(buf.contains("tail_B"), "New tail line B must be emitted");
    assert!(
        !buf.contains("line_0"),
        "Unchanged prefix line_0 must NOT be re-emitted"
    );
    assert!(
        !buf.contains("line_1"),
        "Unchanged prefix line_1 must NOT be re-emitted"
    );
    assert!(
        !buf.contains("line_2"),
        "Unchanged prefix line_2 must NOT be re-emitted"
    );
    assert!(
        !buf.contains("\x1b[2J"),
        "Append must not trigger a full redraw"
    );
}

/// SHRINK: rendering N lines then N-2 lines (same first N-2) must clear the
/// removed tail lines (a `\x1b[2K` per removed line) without a full redraw,
/// and must not re-emit the unchanged prefix.
#[test]
fn shrink_clears_removed_tail() {
    let mut tui = make_tui(80, 24);
    tui.root
        .add(Lines::new(["keep_0", "keep_1", "drop_A", "drop_B"]));
    tui.render();
    tui.terminal_mut().clear_buffer();

    // Drop the last two lines; first two unchanged.
    tui.root.clear();
    tui.root.add(Lines::new(["keep_0", "keep_1"]));
    tui.render();

    let buf = tui.terminal().written().to_string();
    assert!(
        !buf.contains("\x1b[2J"),
        "Shrink must not trigger a full redraw"
    );
    // Two removed tail lines => at least two line-clear ops for the deletions.
    let clear_count = buf.matches("\x1b[2K").count();
    assert!(
        clear_count >= 2,
        "Expected at least 2 line-clear ops for the 2 removed lines, got {clear_count}"
    );
    // Unchanged prefix must not be re-emitted.
    assert!(
        !buf.contains("keep_0"),
        "Unchanged prefix keep_0 must NOT be re-emitted"
    );
    assert!(
        !buf.contains("keep_1"),
        "Unchanged prefix keep_1 must NOT be re-emitted"
    );
    // The dropped content must not be re-written.
    assert!(
        !buf.contains("drop_A") && !buf.contains("drop_B"),
        "Dropped content must not be re-emitted"
    );
}
