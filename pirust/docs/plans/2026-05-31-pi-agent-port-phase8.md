# pi-agent Rust Port — Phase 8 (Compaction + Branch Summaries) Implementation Plan

> REQUIRED SUB-SKILL: subagent-driven-development. TDD, checkbox steps.

**Goal:** Port pi's context-management layer in three parts: **8a** introduce the custom `AgentMessage` variants (bashExecution / custom / branchSummary / compactionSummary), the rich `convert_to_llm`, and finish `build_session_context`'s deferred synthesis; **8b** token-aware compaction (`prepare_compaction` + `compact`) and `AgentHarness::compact()`; **8c** branch summarization (`collect_entries_for_branch_summary` + `generate_branch_summary`) and `AgentHarness::navigate_tree()`.

**Architecture:** 8a is a refactor: `AgentMessage` stops being a `= Message` alias and becomes a role-tagged enum spanning the 3 LLM roles + 4 custom roles. The 146-test suite is the regression safety net. 8b/8c are new `harness::compaction` modules driven by the LLM provider; they wire into the harness methods that were stubbed/deferred in Phase 7.

**Port faithfully from** (READ): `packages/agent/src/harness/messages.ts` (custom message types + `convertToLlm` + the SUMMARY prefixes), `harness/compaction/compaction.ts` (`DEFAULT_COMPACTION_SETTINGS`, `prepareCompaction`, `compact`, `CompactionPreparation`, token estimation, the cut-point algorithm, fileOps extraction), `harness/compaction/branch-summarization.ts` (`collectEntriesForBranchSummary`, `generateBranchSummary`, `BranchPreparation`, `BranchSummaryDetails`), `harness/session/session.ts` (`buildSessionContext` — the parts deferred in Phase 6), and `harness/agent-harness.ts` (`compact()` 708–762, `navigateTree()` 764–862 — already partially understood).

---

## Notes for the executor
- Work in `pirust/`; commit into the nested repo; explicit paths only. Prereq: `cargo test` green (146 tests, Phases 0–7 done). Verify first.
- Read the pi sources above before coding each part.
- 8a is invasive — change `AgentMessage` and fix every call site; rely on `cargo test` (146 tests) to catch regressions; commit only when fully green.
- Gates each task: `cargo test`, `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`.

## Part A — custom AgentMessage variants (Tasks 8a.1–8a.3)

### Task 8a.1: AgentMessage enum + conversions
**Files:** `crates/pi-agent/src/types.rs` (+ a new `messages.rs` if cleaner); `lib.rs`; every current `AgentMessage`/`Message::{User,Assistant,ToolResult}` call site in `agent_loop.rs`, `agent.rs`, harness, session.
- [ ] Replace `pub type AgentMessage = Message` with a role-tagged enum (serde `tag = "role"`, camelCase where needed) with variants: `User(UserMessage)`, `Assistant(AssistantMessage)`, `ToolResult(ToolResultMessage)`, `BashExecution(BashExecutionMessage)`, `Custom(CustomMessage)`, `BranchSummary(BranchSummaryMessage)`, `CompactionSummary(CompactionSummaryMessage)`. Define the 4 custom message structs (port `messages.ts`: roles "bashExecution"/"custom"/"branchSummary"/"compactionSummary", with their fields; `content` as `String | Vec<Content>` → model as an enum or `Vec<Content>` + helpers). Provide constructors (`create_branch_summary_message`, `create_compaction_summary_message`, `create_custom_message`) and `AgentMessage::user_text` etc. Add `From<Message> for AgentMessage` and a `fn as_llm(&self) -> Option<&Message>`-style helper where needed.
- [ ] Update all call sites: the loop pushes `AgentMessage::Assistant(...)`/`AgentMessage::ToolResult(...)`; matches on `AgentMessage` for role; session `MessageEntry.message` is `AgentMessage`; the actor's reductions.
- [ ] Tests: serde round-trip for each custom variant (role tags `"bashExecution"`,`"compactionSummary"`,…); the existing 146 tests still pass.
- [ ] Gate + commit: `feat(pi-agent): make AgentMessage an enum with custom message variants`.

### Task 8a.2: rich convert_to_llm + summary prefixes
**Files:** `crates/pi-agent/src/harness/messages.rs` (new) or in the harness module.
- [ ] Port `convertToLlm` (messages.ts:120–164): bashExecution→user text via `bash_execution_to_text` (respect `exclude_from_context`); custom→user (content); branchSummary→user with `BRANCH_SUMMARY_PREFIX/SUFFIX`; compactionSummary→user with `COMPACTION_SUMMARY_PREFIX/SUFFIX`; user/assistant/toolResult passthrough. Export the four prefix/suffix consts and `bash_execution_to_text`.
- [ ] The harness uses THIS `convert_to_llm` in its loop config (replace the Phase-7 identity/placeholder). The standalone `AgentLoopConfig::new` default can keep the LLM-only filter.
- [ ] Tests: a branchSummary message converts to a user message wrapped in the prefix/suffix; a bashExecution with `exclude_from_context` is dropped; round-trip of mixed list.
- [ ] Gate + commit: `feat(pi-agent): port rich convert_to_llm for custom messages`.

### Task 8a.3: finish build_session_context synthesis
**Files:** `crates/pi-agent/src/harness/session/session.rs`.
- [ ] Replace the Phase-6 `// NOTE(Phase 8)` skips: `custom_message` entry → `create_custom_message`; `branch_summary` entry (with summary) → `create_branch_summary_message`; the compaction-summary message → `create_compaction_summary_message` pushed at the compaction window start (match `buildSessionContext` session.ts:42–79 fully now).
- [ ] Tests: a session with a compaction entry yields a compactionSummary message + the kept tail; a branch_summary entry yields a branchSummary message; a custom_message entry yields a custom message.
- [ ] Gate + commit: `feat(pi-agent): synthesize custom messages in buildSessionContext`.

## Part B — compaction (Tasks 8b.1–8b.2)

### Task 8b.1: compaction module (prepare + compact)
**Files:** new `crates/pi-agent/src/harness/compaction/{mod.rs,compaction.rs}`.
- [ ] Port `DEFAULT_COMPACTION_SETTINGS`, the token-estimation helper, `CompactionPreparation`, `prepare_compaction(branch_entries, settings) -> Result<Option<CompactionPreparation>, CompactionError>` (find the cut point that keeps recent history within the token budget; extract `first_kept_entry_id`, `tokens_before`, fileOps read/written/edited), and `compact(preparation, model, /*auth*/, custom_instructions?, thinking_level) -> Result<CompactionResult, CompactionError>` that asks the LLM (via the injected `LlmProvider`) to summarize and returns `{ summary, first_kept_entry_id, tokens_before, details }`. `CompactionError { Aborted, SummarizationFailed, InvalidSession }` (thiserror).
- [ ] Tests (faux provider scripted to return a summary): `prepare_compaction` on a synthetic branch with known token sizes picks the expected cut point; on a too-short branch returns `Ok(None)` ("nothing to compact"); `compact` returns the faux summary + the prepared `first_kept_entry_id`/`tokens_before`. Token estimation asserted on fixed inputs.
- [ ] Gate + commit: `feat(pi-agent): add token-aware compaction (prepare + compact)`.

### Task 8b.2: AgentHarness::compact()
**Files:** `crates/pi-agent/src/harness/agent_harness/`.
- [ ] Port `compact(custom_instructions?)` (agent-harness.ts:708–762): busy-guard (phase=Compaction), get branch, `prepare_compaction`, emit `session_before_compact` hook (may cancel or provide a summary), `compact` via provider unless the hook provided one, `session.append_compaction(...)`, emit `session_compact`. Return the `CompactionResult`.
- [ ] Tests: a harness with a long faux transcript → `compact()` appends a compaction entry and the next `build_context` shows the compactionSummary message + kept tail; the `session_before_compact` hook can cancel (no entry appended) and can supply a summary (used verbatim).
- [ ] Gate + commit: `feat(pi-agent): add AgentHarness::compact()`.

## Part C — branch summarization (Tasks 8c.1–8c.2)

### Task 8c.1: branch-summarization module
**Files:** new `crates/pi-agent/src/harness/compaction/branch_summarization.rs`.
- [ ] Port `BranchSummaryDetails { read_files, modified_files }`, `BranchPreparation`, `collect_entries_for_branch_summary(session, old_leaf_id, target_id) -> { entries, common_ancestor_id }` (the entries on the old branch not shared with the target path), and `generate_branch_summary(entries, { model, /*auth*/, custom_instructions?, replace_instructions? }) -> Result<{ summary, read_files, modified_files }, BranchSummaryError>` (LLM summary via provider). `BranchSummaryError { Aborted, SummarizationFailed, InvalidSession }`.
- [ ] Tests (faux): `collect_entries_for_branch_summary` finds the right diverged entries + common ancestor for a forked tree; `generate_branch_summary` returns the faux summary + extracted file ops.
- [ ] Gate + commit: `feat(pi-agent): add branch summarization`.

### Task 8c.2: AgentHarness::navigate_tree() + integration
**Files:** `crates/pi-agent/src/harness/agent_harness/`; `lib.rs` re-exports; `tests/compaction_contract.rs`.
- [ ] Port `navigate_tree(target_id, options{summarize?, custom_instructions?, replace_instructions?, label?})` (agent-harness.ts:764–862): busy-guard (phase=BranchSummary), compute entries+common ancestor, emit `session_before_tree` hook (cancel/summary), optionally `generate_branch_summary`, compute the new leaf (for a user/custom_message target, leaf = its parent + return editor text), `session.move_to(new_leaf, summary?)`, emit `session_tree`. Return `NavigateTreeResult { cancelled, editor_text?, summary_entry? }`.
- [ ] Re-export the public compaction/branch API + harness methods from `lib.rs`.
- [ ] Integration test (`compaction_contract.rs`): build a harness, run a couple of turns, `compact()`, assert resume shows the summary; fork/`navigate_tree` to an earlier entry with `summarize: true`, assert a branch_summary entry is created and the branch summary message appears in the new context.
- [ ] Final gate: `cargo test && cargo fmt --check && cargo clippy --all-targets -- -D warnings`.
- [ ] Commit: `feat(pi-agent): add AgentHarness::navigate_tree() and compaction integration test`.

## Self-review (author)
- Coverage: custom messages + rich convert + finished context synthesis (8a); compaction prepare/compact + harness.compact + hooks (8b); branch summary + harness.navigate_tree + hooks (8c). Completes the Phase-6 `buildSessionContext` deferral.
- Consistency: `AgentMessage` enum + the 4 custom message types + constructors; `CompactionPreparation`/`compact`/`CompactionResult`/`CompactionError`; `BranchPreparation`/`generate_branch_summary`/`BranchSummaryError`; harness `compact`/`navigate_tree`/`NavigateTreeResult`; the `session_before_compact`/`session_compact`/`session_before_tree`/`session_tree` events (defined in Phase 7 types).
- Risk spots: the 8a `AgentMessage` enum serde wire format (role tag spanning LLM + custom roles — round-trip tests gate it; watch the `content: String | Vec<Content>` shape on custom/customMessage); the 8a refactor's blast radius (every call site — lean on the 146-test net); token-estimation fidelity (faux era: assert the cut-point LOGIC on scripted token counts, not a real tokenizer); fileOps extraction from tool results; `navigate_tree`'s new-leaf computation for user/custom_message targets (the editor-text path).
```
