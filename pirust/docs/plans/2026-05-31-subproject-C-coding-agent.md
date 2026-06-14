# Sub-project C — pi-coding-agent CLI Implementation Plan

> REQUIRED SUB-SKILL: subagent-driven-development. TDD, checkbox steps. Largest sub-project — dispatched in phases C.1–C.4.

**Goal:** Port `pi-coding-agent` — the `pi` CLI binary — enough to be a usable coding agent: arg parsing + bootstrap, the **7 concrete tools** (read/bash/edit/write/grep/find/ls), **print mode** (headless), and **interactive mode** (a TUI app on `pi-tui`). It wires together everything built so far: `pi-agent` (harness), `pi-ai`/`pi-ai-providers` (real model), `pi-tui` (UI).

**Architecture:** New binary crate `pirust/crates/pi-coding-agent` (`bin/pi`). The tools implement `pi_agent::AgentTool` over the Phase-5 `ExecutionEnv`. Bootstrap builds an `AgentHarness` with the tools + a real provider (Anthropic/OpenAI from env) + an in-memory or JSONL session. Print mode runs one prompt to completion and prints. Interactive mode owns a crossterm event loop, feeding the harness and rendering streamed events via pi-tui.

**Scope decisions (made for you; usable core, deferred long tail):**
- **Tools:** the 7 core tools over `ExecutionEnv` (read, bash, edit, write, grep, find, ls). Faithful-enough: truncation limits, error messages, line ranges. Defer: image auto-resize in read, the pluggable remote operations layer, fancy rendering.
- **Modes:** **print mode first** (simplest), then **interactive mode** (TUI). Defer **rpc mode** entirely.
- **Provider:** select via `--model`/env (`ANTHROPIC_API_KEY`/`OPENAI_API_KEY`); fall back to the faux provider for tests/`--faux`.
- **Defer:** the extension system, skills/prompt-template loading wiring (the engine exists in pi-agent; CLI wiring deferred), themes, export-html, session selectors/tree UI, settings files, slash commands beyond a minimal set, version checks, package-manager.
- Tools tested against a real temp dir via `LocalExecutionEnv`; modes tested against the faux provider (+ mock for providers).

**Port faithfully from** (READ, per phase): `packages/coding-agent/src/cli.ts`, `main.ts`, `config.ts`; `src/core/tools/{read,bash,edit,write,grep,find,ls}.ts`; `src/modes/print-mode.ts`; `src/modes/interactive/interactive-mode.ts` (adapt to pi-tui + crossterm — do NOT port verbatim).

---

## Notes for the executor
- Work in `pirust/`; new crate `crates/pi-coding-agent` (binary; add to workspace members). Commit into the nested repo; explicit paths only. Prereq: `cargo test` green (whole workspace). Verify first.
- Deps: the four pirust crates (`pi-agent`, `pi-ai`, `pi-ai-providers`, `pi-tui`) by path; `clap` (or hand-rolled arg parse) for CLI; `tokio`; existing deps.
- Tools implement `pi_agent::AgentTool` (name/schema/execute(+on_update)/execution_mode). Use the Phase-5 `pi_agent::harness::env::LocalExecutionEnv` for filesystem/shell.
- Interactive mode: if pi-tui's `run()` isn't suitable, own the crossterm event loop here (read events → `harness.prompt`/`steer` → subscribe to harness events → `tui.render()`), per the pi-tui review's guidance.
- Gates each task: `cargo test`, `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`. (The binary won't have a TTY in CI — keep all tests headless: tools over temp dirs, modes over faux/mock providers, no interactive TTY tests.)

## Phase C.1 — Binary scaffold + bootstrap + print mode
- [ ] Create `crates/pi-coding-agent` (binary, `bin/pi` or `main.rs`), add to workspace. Arg parsing: `--model`, `--print`/`-p <prompt>`, `--faux` (use faux provider), `--cwd`, session flags (minimal). 
- [ ] Bootstrap: resolve provider (Anthropic/OpenAI from `--model` + env key; or faux), build `LocalExecutionEnv(cwd)`, build an `AgentHarness` over an in-memory session with a system prompt (no tools yet, or stub).
- [ ] Print mode: run one prompt via `harness.prompt(text)`, print the assistant text to stdout (and tool/turn info in a simple text format). 
- [ ] Test: print mode over the faux provider (scripted text turn) → asserts stdout contains the reply. Arg-parse unit tests.
- [ ] Commit `feat(pi-coding-agent): scaffold binary, bootstrap, and print mode`.

## Phase C.2 — The 7 tools
- [ ] Implement each as an `AgentTool` over `ExecutionEnv` (read, write, edit, bash, ls, grep, find). Port the schemas + behavior from `core/tools/*.ts`: read (line ranges, truncation), write (atomic), edit (replace/insert/delete with diff-ish result), bash (via `Shell::exec`, truncation, exit code), ls (tree/metadata), grep (regex over files), find (glob/regex, gitignore-aware via the `ignore` crate). Truncation limits per pi (e.g. read DEFAULT_MAX_LINES). 
- [ ] Register the tools into the harness in bootstrap (C.1).
- [ ] Tests (per tool, over a temp dir via `LocalExecutionEnv`): read a file + line range + missing-file error; write + readback; edit applies; bash runs `echo` and captures exit code; ls lists; grep finds matches; find globs. Schema validity.
- [ ] Commit per tool or grouped: `feat(pi-coding-agent): add read/write/edit/bash/ls/grep/find tools`.

## Phase C.3 — Interactive mode (TUI)
- [ ] Build the interactive app on pi-tui: an `Editor` for input at the bottom, a scrollback area rendering the transcript (user/assistant messages + tool executions) via pi-tui components (Text/Markdown + a tool-execution component). Own a crossterm event loop: read key events → on submit, `harness.prompt(text)`; subscribe to `harness` events (message_update/tool_execution_*/turn_end) → update components → `tui.render()`. Ctrl+C aborts the run; Ctrl+D/quit exits. Streaming: render the assistant message as it streams.
- [ ] Because this needs a TTY, keep it OUT of the headless test suite: structure the app so the event-handling + state-reduction logic (event → component-tree update) is a PURE function tested with synthetic harness events + a `TestTerminal`, and the crossterm pump is a thin untested shell.
- [ ] Tests: the pure transcript-state reducer (feed synthetic `AgentEvent`s → assert the rendered component lines via TestTerminal); editor-submit → prompt wiring (with faux).
- [ ] Commit `feat(pi-coding-agent): add interactive TUI mode`.

## Phase C.4 — Wire-up, e2e, polish
- [ ] A minimal set of slash/control behaviors (e.g. `/quit`, model in footer) — keep tiny. A footer/status line (model, streaming state).
- [ ] Integration test `tests/cli_e2e.rs`: print mode over a mock-provider (from pi-ai-providers) driving a real tool (e.g. the model "calls" the `read` tool via a scripted mock stream, the tool runs over a temp dir, the result feeds back, final text printed). Proves the WHOLE stack: CLI → harness → real-provider-shaped stream → tool over ExecutionEnv → output.
- [ ] README/usage note in the crate. Final gate: `cargo test && cargo fmt --check && cargo clippy --all-targets -- -D warnings`.
- [ ] Commit `feat(pi-coding-agent): end-to-end CLI integration and polish`.

## Self-review (author)
- Coverage: bootstrap + print mode (C.1); 7 tools over ExecutionEnv (C.2); interactive TUI with a testable state reducer (C.3); e2e through the whole stack (C.4). Deferred (rpc, extensions, skills/template CLI wiring, themes, export-html, session UI, settings files) documented.
- Consistency: tools implement `pi_agent::AgentTool`; bootstrap builds `AgentHarness` + a `pi-ai-providers` provider (or faux) + `LocalExecutionEnv`; interactive mode renders via `pi-tui`.
- Risk spots: keeping ALL tests headless (no TTY) — the interactive event-pump is a thin untested shell, its logic a pure tested reducer; tool fidelity (truncation, error messages, edit semantics) — read the real `core/tools/*.ts`; bash via `Shell::exec` (the Phase-5 env, incl. the timeout/cancel behavior); wiring a streaming assistant render in interactive mode (subscribe to harness events). This crate depends on ALL others — only start after A and B fixes are in and `cargo test` is green.
```
