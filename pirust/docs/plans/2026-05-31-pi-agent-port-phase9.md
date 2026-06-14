# pi-agent Rust Port — Phase 9 (Skills + System Prompt + Templates) Implementation Plan

> REQUIRED SUB-SKILL: subagent-driven-development. TDD, checkbox steps.

**Goal:** Port skill discovery/loading/formatting, prompt templates, and the system-prompt helpers, then wire `AgentHarness::skill()` and `AgentHarness::prompt_from_template()` (deferred in Phase 7).

**Architecture:** New `pi-agent::harness::skills`, `harness::prompt_templates`, and `harness::system_prompt` modules. Skill loading uses the Phase-5 `ExecutionEnv` (filesystem-agnostic). Flesh out the placeholder `Skill`/`PromptTemplate` structs from Phase 7. Then the two harness methods (which were noted as Phase-9 stubs) become real, reusing `execute_turn`.

**Port faithfully from** (READ): `packages/agent/src/harness/skills.ts` (whole file — `loadSkills`, `loadSourcedSkills`, frontmatter parse, name/description validation, ignore-file handling, `formatSkillInvocation`), `harness/prompt-templates.ts` (`PromptTemplate`, `formatPromptTemplateInvocation`, any loader), `harness/system-prompt.ts` (system-prompt callback context + `formatSkillsForSystemPrompt`/available-skills block if present there), and `harness/agent-harness.ts` (`skill()` 645–660, `promptFromTemplate()` 662–677, `createTurnState` systemPrompt resolution 339–351).

---

## Notes for the executor
- Work in `pirust/`; commit into the nested repo; explicit paths only. Prereq: `cargo test` green (200 tests). Verify first.
- Skill discovery goes through `ExecutionEnv` (Phase 5: `file_info`/`list_dir`/`read_text_file`/`canonical_path`), NOT `std::fs` directly — keeps it backend-agnostic and matches pi.
- Ignore-file handling: pi uses the npm `ignore` lib over `.gitignore`/`.ignore`/`.fdignore`. In Rust, use `ignore::gitignore::GitignoreBuilder` (the ripgrep `ignore` crate) or a small gitignore matcher; the relative-path + prefix logic (`prefixIgnorePattern`) must be ported. Add `ignore = "0.4"` to `crates/pi-agent/Cargo.toml` if you use the crate. YAML frontmatter: reuse `serde_yaml` (already used by session? if not, add it) or a minimal `---`-split + `serde_yaml` parse mirroring `parseFrontmatter`.
- Gates each task: `cargo test`, `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`.

## Tasks

### Task 9.1: Skill type + loading + diagnostics + formatting
**Files:** new `crates/pi-agent/src/harness/skills.rs`; flesh out `Skill` (replace the Phase-7 placeholder); `lib.rs`.
- [ ] `Skill { name, description, content, file_path, disable_model_invocation }`. `SkillDiagnostic { type: warning, code, message, path }` with `SkillDiagnosticCode` (file_info_failed/list_failed/read_failed/parse_failed/invalid_metadata).
- [ ] `parse_frontmatter(content) -> Result<{frontmatter, body}, _>` (CRLF-normalize, `---` fence split, YAML parse — port `parseFrontmatter` exactly incl. the no-frontmatter passthrough).
- [ ] `load_skills(env, dirs) -> { skills, diagnostics }`: recursive traversal via `ExecutionEnv` — at each dir, if a `SKILL.md` exists load ONLY it and stop descending that dir (port the SKILL.md-first short-circuit at skills.ts:137–149); else load direct root `.md` files (only at the root level / `include_root_files`), recurse into subdirs, honoring ignore files. Port `resolve_kind` (symlink resolution via `canonical_path`), `add_ignore_rules`, `prefix_ignore_pattern`, `validate_name`/`validate_description` (the exact rules + MAX lengths), and the "no description → skip" behavior. Missing dirs skipped.
- [ ] `load_sourced_skills` (source-tagged variant). `format_skill_invocation(skill, additional?)` → the exact `<skill name=… location=…>…</skill>` block (skills.ts:38–41). If `formatSkillsForSystemPrompt`/available-skills block lives in skills.ts or system-prompt.ts, port it here too.
- [ ] Tests (via `MemorySessionStorage`? no — via the Phase-5 `LocalExecutionEnv` over a temp dir): a dir with `foo/SKILL.md` (valid frontmatter) loads one skill named `foo`; a `.gitignore` excludes a skill; invalid/missing-description SKILL.md produces a diagnostic and is skipped; `format_skill_invocation` output matches exactly; name-validation rules (bad chars, length, hyphen rules) emit diagnostics.
- [ ] Gate + commit: `feat(pi-agent): add skill loading, validation, and formatting`.

### Task 9.2: Prompt templates + system-prompt helpers
**Files:** new `crates/pi-agent/src/harness/prompt_templates.rs`, `harness/system_prompt.rs`; `lib.rs`.
- [ ] `PromptTemplate` (flesh out the placeholder; fields per prompt-templates.ts) + any loader (mirror skill loading if pi loads templates from disk) + `format_prompt_template_invocation(template, args)` exactly per pi.
- [ ] System-prompt: the callback context type (env, session, model, thinking_level, active_tools, resources) — likely already partially in the harness from Phase 7; align it with `system-prompt.ts`. Port `formatSkillsForSystemPrompt` (the `<available_skills>` block) if not done in 9.1.
- [ ] Tests: `format_prompt_template_invocation` with args substitution; available-skills block formatting for a couple of skills (respecting `disable_model_invocation`).
- [ ] Gate + commit: `feat(pi-agent): add prompt templates and system-prompt helpers`.

### Task 9.3: Wire AgentHarness::skill() + prompt_from_template() + integration
**Files:** `crates/pi-agent/src/harness/agent_harness/` (replace the Phase-9 stubs); `lib.rs` re-exports; `tests/skills_contract.rs`.
- [ ] Implement `skill(name, additional_instructions?)` (agent-harness.ts:645–660): busy-guard, find the skill in resources, `execute_turn(format_skill_invocation(skill, additional))`. Implement `prompt_from_template(name, args)` (662–677): find template, `execute_turn(format_prompt_template_invocation(template, args))`. Both reuse the Phase-7 turn machinery.
- [ ] Ensure the harness `resources` (skills + prompt_templates) are populated from `AgentHarnessOptions`/`set_resources`, and that `create_turn_state`'s system-prompt callback receives them (the available-skills block).
- [ ] Re-export the public skills/templates API from `lib.rs`.
- [ ] Integration test (`skills_contract.rs`, temp dir + `LocalExecutionEnv` + faux): load a skill from disk into harness resources; `harness.skill("foo")` runs a turn whose first user message is the formatted skill invocation (assert via a recording faux/provider-wrapper or the persisted transcript); `prompt_from_template` similarly.
- [ ] Final gate: `cargo test && cargo fmt --check && cargo clippy --all-targets -- -D warnings`.
- [ ] Commit: `feat(pi-agent): wire AgentHarness skill() and prompt_from_template()`.

## Self-review (author)
- Coverage: skill discovery/validation/format + diagnostics (9.1); templates + system-prompt/available-skills (9.2); harness skill()/prompt_from_template() + resources + integration (9.3). Completes the Phase-7 deferral.
- Consistency: `Skill`/`SkillDiagnostic`/`load_skills`/`format_skill_invocation`/`PromptTemplate`/`format_prompt_template_invocation` names; harness `skill`/`prompt_from_template`/`resources` reuse Phase-7 `execute_turn` + Phase-5 `ExecutionEnv`.
- Risk spots: the SKILL.md-first short-circuit + root-`.md`-only-at-root traversal rule (port carefully — easy to get the recursion wrong); ignore-pattern prefixing + the `ignore` crate's matcher semantics vs npm `ignore`; frontmatter `---` fence parsing edge cases (no frontmatter, unterminated); name-must-match-parent-dir validation; symlink `resolve_kind`; the available-skills block format. Skills load via `ExecutionEnv` (use `LocalExecutionEnv` in tests over a real temp dir).
```
