# pi-agent Rust Port — Phase 6 (Session Storage / JSONL Tree) Implementation Plan

> REQUIRED SUB-SKILL: subagent-driven-development. TDD, checkbox steps.

**Goal:** Port pi's durable session layer: the append-only session TREE (entries linked by `parentId`, leaf tracked by appended `leaf` entries), the `SessionStorage` trait with `Memory` + `Jsonl` backends, the `Session` wrapper (typed `append*` + `getBranch`/`buildContext`/`moveTo` fork), `buildSessionContext` (path → live context), and a `SessionRepo` (create/open/list/delete/fork).

**Architecture:** New module `pi-agent::harness::session`. Entries are a flat tagged enum serialized to JSONL (camelCase fields, snake_case `type` tags) matching pi's on-disk shape. Async traits via `async-trait`. This is a leaf relative to the loop/agent (wired in at Phase 7). `AgentMessage` stays `= Message`; custom-message synthesis in `buildSessionContext` (compaction-summary / branch-summary / custom_message → messages) is DEFERRED to Phase 8 (when custom message variants are introduced) — Phase 6 emits only `MessageEntry` messages and applies the compaction cut on entries.

**Port faithfully from** (READ): `packages/agent/src/harness/session/session.ts` (Session + `buildSessionContext` + `moveTo`), `session/jsonl-storage.ts`, `session/memory-storage.ts`, `session/jsonl-repo.ts`, `session/memory-repo.ts`, `session/repo-utils.ts`, `session/uuid.ts`, and `harness/types.ts` lines ~334–490 (entry types, `SessionContext`, `SessionMetadata`, `JsonlSessionMetadata`, `SessionStorage`, `SessionRepo`, `SessionForkOptions`, `SessionError`).

---

## Notes for the executor
- Work in `pirust/`; commit into the nested repo; explicit paths only. Prereq: `cargo test` green. Verify first.
- Read the pi session sources above before coding — esp. `jsonl-storage.ts` for the exact leaf-via-leaf-entry, path-to-root, and file format, and `jsonl-repo.ts`/`repo-utils.ts` for fork mechanics.
- Module: `crates/pi-agent/src/harness/session/` (`mod.rs`, `entry.rs`, `storage.rs`, `memory.rs`, `jsonl.rs`, `session.rs`, `repo.rs`) or fewer files if cleaner. Add `pub mod session;` under `harness/mod.rs`.
- `AgentMessage = Message` for now; in `buildSessionContext` emit only `MessageEntry` messages + apply compaction cut; add `// NOTE(Phase 8): synthesize compaction-summary/branch-summary/custom_message into AgentMessages once custom variants exist` where those entry types are skipped.
- Use the existing `uuid` dep for `create_entry_id` (v4). Timestamps: pass them in or use a monotonic counter for tests — `Date.now()`/system time is fine here since this is real I/O (not a workflow); use `chrono`? Avoid adding chrono — use `std::time::SystemTime` formatted as RFC3339-ish, or accept that exact timestamp format is non-critical (tests should not assert on timestamp VALUE, only ordering/round-trip). Prefer a simple `time`-free ISO-ish string via SystemTime epoch millis if RFC3339 is awkward; record the choice.
- Gates: `cargo test`, `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`.

## Target shapes (contract)
```rust
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EntryBase { pub id: String, pub parent_id: Option<String>, pub timestamp: String }

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", rename_all_fields = "camelCase")]
pub enum EntryKind {
    Message { message: AgentMessage },
    ThinkingLevelChange { thinking_level: String },
    ModelChange { provider: String, model_id: String },
    ActiveToolsChange { active_tool_names: Vec<String> },
    Compaction { summary: String, first_kept_entry_id: String, tokens_before: u64,
                 #[serde(default, skip_serializing_if = "Option::is_none")] details: Option<serde_json::Value>,
                 #[serde(default, skip_serializing_if = "Option::is_none")] from_hook: Option<bool> },
    BranchSummary { from_id: String, summary: String,
                    #[serde(default, skip_serializing_if = "Option::is_none")] details: Option<serde_json::Value>,
                    #[serde(default, skip_serializing_if = "Option::is_none")] from_hook: Option<bool> },
    Custom { custom_type: String, #[serde(default, skip_serializing_if="Option::is_none")] data: Option<serde_json::Value> },
    CustomMessage { custom_type: String, content: serde_json::Value, display: bool,
                    #[serde(default, skip_serializing_if="Option::is_none")] details: Option<serde_json::Value> },
    Label { target_id: String, label: Option<String> },
    SessionInfo { #[serde(default, skip_serializing_if="Option::is_none")] name: Option<String> },
    Leaf { target_id: Option<String> },
}

// Flattened so id/parent_id/timestamp are directly accessible for tree walks.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionEntry { #[serde(flatten)] pub base: EntryBase, #[serde(flatten)] pub kind: EntryKind }

pub struct SessionContext { pub messages: Vec<AgentMessage>, pub thinking_level: String,
                            pub model: Option<ModelRef>, pub active_tool_names: Option<Vec<String>> }
pub struct ModelRef { pub provider: String, pub model_id: String }

#[derive(Debug, thiserror::Error)] pub enum SessionError {
    #[error("not found: {0}")] NotFound(String),
    #[error("invalid session: {0}")] InvalidSession(String),
    #[error("invalid entry: {0}")] InvalidEntry(String),
    #[error("invalid fork target: {0}")] InvalidForkTarget(String),
    #[error("storage error: {0}")] Storage(String),
}

#[async_trait::async_trait]
pub trait SessionStorage: Send + Sync {
    type Metadata: Clone + Send + Sync;
    async fn get_metadata(&self) -> Self::Metadata;
    async fn get_leaf_id(&self) -> Option<String>;
    async fn set_leaf_id(&self, leaf_id: Option<String>) -> Result<(), SessionError>;
    async fn create_entry_id(&self) -> String;
    async fn append_entry(&self, entry: SessionEntry) -> Result<(), SessionError>;
    async fn get_entry(&self, id: &str) -> Result<Option<SessionEntry>, SessionError>;
    async fn find_entries(&self, kind: &str) -> Result<Vec<SessionEntry>, SessionError>;
    async fn get_label(&self, id: &str) -> Result<Option<String>, SessionError>;
    async fn get_path_to_root(&self, leaf_id: Option<&str>) -> Result<Vec<SessionEntry>, SessionError>;
    async fn get_entries(&self) -> Result<Vec<SessionEntry>, SessionError>;
}
```
(`SessionStorage` may instead be object-safe with a concrete `Metadata` if the associated type complicates `dyn` use — pick what the `Session`/`SessionRepo` consumers need; the harness in Phase 7 holds a `Session` over a concrete storage, so an associated type is fine.)

## Tasks

### Task 6.1: Entry types + value types + SessionError
**Files:** new `harness/session/{mod.rs,entry.rs}`; `harness/mod.rs`; `lib.rs`.
- [ ] Define `EntryBase`, `EntryKind`, `SessionEntry`, `SessionContext`, `ModelRef`, `SessionMetadata`/`JsonlSessionMetadata`, `SessionError` (shapes above). Helper constructors for each entry kind (mirroring `Session.append*`).
- [ ] Tests: serde round-trip for `message`, `model_change`, `compaction`, `leaf` entries; assert the JSON has `"type":"model_change"`, `"parentId"`, `"modelId"` (camelCase fields + snake_case tag). Verify `parent_id: None` serializes as `null`.
- [ ] Gate + commit: `feat(pi-agent): add session entry types and tree value types`.

### Task 6.2: SessionStorage trait + MemorySessionStorage
**Files:** new `harness/session/{storage.rs,memory.rs}`.
- [ ] Define `SessionStorage`. Implement `MemorySessionStorage` (Vec of entries + leaf pointer; `create_entry_id` = uuid v4; `set_leaf_id` appends a `Leaf` entry AND/OR updates an in-memory pointer per pi's `memory-storage.ts`; `get_leaf_id` returns the latest leaf target; `get_path_to_root` walks `parent_id` from leaf to root and returns root→leaf order; `find_entries` filters by tag; `get_label` returns the latest `Label` for the id). Use interior mutability (`Mutex`/`RwLock`) since trait methods take `&self`.
- [ ] Tests: append a chain A→B→C, set leaf C, `get_path_to_root(None)` returns [A,B,C]; fork point: set leaf B, path returns [A,B]; `find_entries("message")`; `get_label` reflects latest label entry; `get_entry` by id.
- [ ] Gate + commit: `feat(pi-agent): add SessionStorage trait and in-memory backend`.

### Task 6.3: JsonlSessionStorage
**Files:** new `harness/session/jsonl.rs`.
- [ ] Port `jsonl-storage.ts`: an append-only `.jsonl` file (one entry per line). On open, parse all lines into entries + build an id→entry index and resolve the current leaf from the latest `leaf` entry (or fallback per pi). `append_entry` serializes + appends a line (and updates the in-memory index). `set_leaf_id` appends a `leaf` entry. `get_path_to_root`/`find_entries`/`get_entry`/`get_label` operate on the loaded index. Metadata = `JsonlSessionMetadata { id, created_at, cwd, path, parent_session_path? }`. Use `tokio::fs` (append + read). Guard against malformed lines per pi.
- [ ] Tests (temp file): append entries, then open a NEW storage over the same path and assert entries + leaf + path round-trip; `set_leaf_id` persists across reopen; appending after reopen continues the file.
- [ ] Gate + commit: `feat(pi-agent): add append-only JSONL session storage`.

### Task 6.4: Session wrapper + buildSessionContext
**Files:** new `harness/session/session.rs`.
- [ ] Port `Session<S: SessionStorage>`: the typed `append_message`/`append_thinking_level_change`/`append_model_change`/`append_active_tools_change`/`append_compaction`/`append_custom_entry`/`append_custom_message_entry`/`append_label` (errors if target missing)/`append_session_name`, plus `get_leaf_id`/`get_entry`/`get_entries`/`get_branch(from_id?)`/`build_context`/`get_label`/`get_session_name`/`move_to(entry_id, summary?)` (sets leaf, optionally appends a `branch_summary`; errors `NotFound` if target missing).
- [ ] Port `build_session_context(path: &[SessionEntry]) -> SessionContext`: reduce thinking_level / model (model_change OR assistant message provider+model) / active_tool_names / compaction; then emit messages: if a compaction entry exists, push (DEFERRED Phase 8: the compaction-summary message) and keep entries from `first_kept_entry_id` onward + everything after the compaction; else all entries. For Phase 6, `append_message` for `MessageEntry`; SKIP `custom_message`/`branch_summary` message synthesis with the Phase-8 note. Keep the model/thinking/activeTools reduction fully faithful.
- [ ] Tests: append model_change + messages, `build_context` returns right model + messages in order; thinking_level reduction; a compaction entry truncates pre-`first_kept_entry_id` messages; `move_to` to an earlier entry changes the leaf/branch; `append_label` on missing id errors.
- [ ] Gate + commit: `feat(pi-agent): add Session wrapper and buildSessionContext`.

### Task 6.5: SessionRepo (memory + jsonl) + integration
**Files:** new `harness/session/repo.rs`; `lib.rs` re-exports; new `crates/pi-agent/tests/session_contract.rs`.
- [ ] Port `SessionRepo`: `MemorySessionRepo` and `JsonlSessionRepo` with `create`/`open`/`list`/`delete`/`fork(source, ForkOptions{entry_id?, position: Before|At, id?})`. Fork copies the source path up to (before/at) the fork entry into a new session (port `jsonl-repo.ts`/`repo-utils.ts`). `list` (jsonl) enumerates session files under a dir, optionally filtered by cwd.
- [ ] Re-export the public session API from `lib.rs`.
- [ ] Integration test (`session_contract.rs`, temp dir): create a jsonl session, append a few messages + a model change, build context; fork `at` an earlier entry into a new session, assert the fork's branch is the truncated path and the original is untouched; reopen and verify persistence.
- [ ] Final gate: `cargo test && cargo fmt --check && cargo clippy --all-targets -- -D warnings`.
- [ ] Commit: `feat(pi-agent): add session repositories and fork; integration test`.

## Self-review (author)
- Coverage: entry tree + serde wire format (6.1); trait + memory backend + path-to-root (6.2); durable JSONL + reopen (6.3); Session API + context reduction + move/fork-summary (6.4); repos + fork + persistence integration (6.5). Custom-message synthesis in buildSessionContext deferred to Phase 8 (noted in code). Not wired to the loop/harness — Phase 7.
- Consistency: `SessionEntry`/`EntryBase`/`EntryKind`/`SessionStorage`/`Session`/`SessionContext`/`ModelRef`/`SessionError`/`SessionRepo`/fork options stable across tasks + re-exports.
- Risk spots: serde `rename_all_fields="camelCase"` + `tag="type"` + double `#[serde(flatten)]` of base+kind (round-trip tests are the gate — adjust attrs until the wire shape matches pi); `dyn` object-safety of `SessionStorage` with an associated `Metadata` type (use generics on `Session<S>`/`Repo` rather than `dyn` if needed); leaf semantics (latest `leaf` entry wins) faithful to `jsonl-storage.ts`; fork `before` vs `at` boundary; timestamp format (don't assert exact value in tests).
```
