# Sub-project B — pi-tui Implementation Plan

> REQUIRED SUB-SKILL: subagent-driven-development. TDD, checkbox steps.

**Goal:** Port `pi-tui` — the terminal UI library — focusing on its faithful core: **differential rendering** (diff the component tree's lines vs the previous frame, emit minimal terminal ops, wrapped in synchronized output). Plus a terminal abstraction, input routing, and the core components the coding-agent needs (Text, Container, Spacer, Loader, SelectList, Editor, Markdown).

**Architecture:** New leaf crate `pirust/crates/pi-tui`. A `Component` trait (`render(width) -> Vec<String>`, `invalidate`), a `Container`, and a `Tui` orchestrator that holds the root, renders to a `Terminal`, and routes input. The differential renderer is the hand-rolled faithful core (the whole point of pi-tui). 

**Scope decisions (made for you; faithful core + pragmatic I/O):**
- **Differential renderer: hand-rolled and faithful** (port `tui.ts`'s three strategies: first-render, full-redraw-on-resize, minimal line-diff; synchronized output `CSI ?2026h/l`).
- **Terminal I/O + input via `crossterm`** (raw mode, alternate screen, size, key/resize events) INSTEAD of pi's hand-rolled raw ANSI + native Win32/macOS shims + Kitty-protocol parser. This is the pragmatic Rust choice and avoids native code; note the deviation. Widths via the `unicode-width` crate (replaces pi's east-asian-width logic).
- **Components:** Text (word-wrap), Container, Spacer, Loader (spinner), SelectList (scroll/filter/keys), Editor (multi-line, cursor, basic editing + word ops), Markdown (via `pulldown-cmark` → styled lines, or a minimal renderer). 
- **Deferred:** native shims, Kitty keyboard protocol + inline images (Kitty/iTerm2), overlays/IME cursor, the full editor feature set (undo/redo stack, paste markers, autocomplete) — implement a solid-but-reduced editor and note it.

**Port faithfully from** (READ): `packages/tui/src/tui.ts` (the differential render loop + strategies — the core to port), `packages/tui/src/index.ts` (public surface), `packages/tui/src/components/*` (Text, editor, markdown, select-list, loader), `packages/tui/src/utils.ts` (wrap/truncate/visible-width). Adapt terminal/key handling to crossterm rather than porting `terminal.ts`/`keys.ts`/`stdin-buffer.ts` verbatim.

---

## Notes for the executor
- Work in `pirust/`; new crate `crates/pi-tui` (add to workspace members). Commit into the nested repo; explicit paths only. Prereq: `cargo test` green. Verify first.
- Deps: `crossterm = "0.28"`, `unicode-width = "0.2"`. Markdown: `pulldown-cmark = "0.12"` (or hand-roll a minimal renderer — your call, note it). `thiserror` if needed.
- **Testing strategy:** make the renderer testable WITHOUT a real terminal — define a `Terminal` trait (`size()`, `write(&str)`, raw-mode/alt-screen enter/leave) with a `CrosstermTerminal` impl AND an in-memory `TestTerminal` that captures all written bytes. The differential renderer's logic (given prev/next line vecs → emitted ops) is the heavily-tested PURE core. No real TTY needed in tests.
- Gates each task: `cargo test`, `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`.

## Tasks

### Task B.1: Crate scaffold + Terminal abstraction + Component trait
- [ ] Create `crates/pi-tui` (Cargo.toml + lib.rs), add to workspace `members`.
- [ ] `Terminal` trait (`size() -> (u16,u16)`, `write(&str)`, `enter()`/`leave()` for raw+alt-screen, `flush()`) + `CrosstermTerminal` (real) + `TestTerminal` (captures writes into a buffer; configurable size). 
- [ ] `Component` trait: `render(&self, width: u16) -> Vec<String>` (returns logical lines), `invalidate`/dirty flag. A `Container` holding children. A `Text` component (word-wrap to width via `unicode-width`).
- [ ] Width utils: `visible_width(&str)` (strip ANSI, unicode-width), `wrap_text`, `truncate_to_width` — port `utils.ts`. Tests for each (CJK/emoji widths, ANSI-aware).
- [ ] Gate + commit: `feat(pi-tui): scaffold crate, Terminal abstraction, Component trait, width utils`.

### Task B.2: Differential renderer (the core)
- [ ] `Tui` orchestrator: holds a root `Component` + a `Terminal` + the previous frame (`Vec<String>`). `render()` computes the new frame (root.render(width)), then applies the THREE strategies (port `tui.ts`): (1) first render — write all lines; (2) full redraw — on width/height change (clear screen + home + write all); (3) minimal diff — find first/last changed line, move cursor, clear+rewrite only changed lines + append new lines. Wrap every frame's writes in synchronized output (`\x1b[?2026h` … `\x1b[?2026l`).
- [ ] Tests (with `TestTerminal`): first render writes all lines; a single changed line emits only that line's update (assert the captured ops contain the cursor move + the new line and NOT the unchanged lines); a width change forces a full redraw (clear sequence present); appending lines writes only the new tail.
- [ ] Gate + commit: `feat(pi-tui): add differential rendering engine`.

### Task B.3: Core components + input routing
- [ ] `Tui` input loop: read crossterm events (key/resize), dispatch keys to a focused `Component` (a `Focusable`/`handle_key` method), re-render on change. `run()` / an event-pump suitable for the coding-agent.
- [ ] Components: `Spacer`, `Loader` (spinner frames + message), `SelectList` (items, selection, scroll window, filter, up/down/enter keys → returns selection), `Editor` (multi-line buffer, cursor, insert/delete/newline, Ctrl+A/E/U/K/W, left/right/up/down, returns text on submit), `Markdown` (parse via pulldown-cmark → styled lines: headings, bold/italic, code blocks, lists). 
- [ ] Tests: SelectList navigation + filter selects the right item; Editor edits produce the right buffer + cursor (drive `handle_key` with synthetic key events, assert state/rendered lines); Markdown renders representative input to expected styled lines.
- [ ] Gate + commit: `feat(pi-tui): add core components and input routing`.

### Task B.4: Public API + demo integration test
- [ ] Re-export the public surface from `lib.rs` (`Tui`, `Terminal`/`CrosstermTerminal`/`TestTerminal`, `Component`, `Container`, `Text`, `Editor`, `SelectList`, `Loader`, `Markdown`, `Spacer`, width utils, key types).
- [ ] Integration test `tests/render_contract.rs`: build a small component tree (Text + a Loader + a SelectList) over a `TestTerminal`, render, mutate a child, re-render, and assert the diff only touched the changed region — proving the engine end-to-end without a TTY.
- [ ] Final gate: `cargo test && cargo fmt --check && cargo clippy --all-targets -- -D warnings`.
- [ ] Commit: `feat(pi-tui): public API and differential-render integration test`.

## Self-review (author)
- Coverage: terminal/component/width (B.1); the three-strategy differential renderer (B.2, the faithful core, heavily tested via TestTerminal); components + input (B.3); public API + e2e diff test (B.4). Deferred (native shims, Kitty protocol, images, full editor) documented.
- Consistency: `Terminal`/`TestTerminal`/`Component`/`Container`/`Tui`/`Text`/`Editor`/`SelectList`/`Loader`/`Markdown` names; the renderer testable purely via captured writes.
- Risk spots: the line-diff first/last-changed computation + cursor math (the heart — test thoroughly); synchronized-output wrapping; width correctness (unicode-width vs ANSI escapes in content); crossterm raw-mode/event model vs pi's hand-rolled (deviation — keep the renderer hand-rolled, only I/O via crossterm); making everything testable without a TTY (TestTerminal). This is a leaf crate — no dependency on the others.
```
