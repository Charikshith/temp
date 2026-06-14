# pi-agent Rust Port — Phase 5 (Execution Environment) Implementation Plan

> REQUIRED SUB-SKILL: subagent-driven-development. TDD, checkbox steps.

**Goal:** Port pi's execution-environment abstraction — `FileSystem` + `Shell` traits (combined as `ExecutionEnv`) with stable backend-independent error codes (`FileError`/`ExecutionError`) — plus a tokio-based local implementation. This is a self-contained leaf (no dependency on the loop/agent); test it directly against a real temp dir and a real shell.

**Architecture:** A new `harness` module in `pi-agent` (`src/harness/mod.rs` + `src/harness/env.rs`). Async traits via `async-trait`; methods return `std::result::Result<T, FileError|ExecutionError>`. `LocalExecutionEnv` uses `tokio::fs` and `tokio::process`. Cancellation via `Option<&CancellationToken>` (pi uses `AbortSignal`).

**Port faithfully from** (READ): `packages/agent/src/harness/env/nodejs.ts` (the `NodeExecutionEnv` impl) and `packages/agent/src/harness/types.ts` lines ~108–332 (`FileErrorCode`, `FileError`, `ExecutionErrorCode`, `ExecutionError`, `FileKind`, `FileInfo`, `ExecutionEnvExecOptions`, `FileSystem`, `Shell`, `ExecutionEnv`).

---

## Notes for the executor
- Work in `pirust/`; commit into the nested repo; explicit paths only. Prereq: `cargo test` green. Verify first.
- Add to `crates/pi-agent/Cargo.toml`: `uuid = { version = "1", features = ["v4"] }` (temp names). Tests may use `tempfile = "3"` as a dev-dependency.
- Cancellation is best-effort in Phase 5 (check `is_cancelled()` at entry; for `exec`, `tokio::select!` against `cancelled()`). The `Result<T,E>`/`ok`/`err` tagged wrapper from pi is just Rust's native `Result` here.
- This module is NOT yet wired into the agent/harness — that's Phase 7. Keep it standalone.
- Gates: `cargo test`, `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`.

## Target signatures (contract)
```rust
// errors
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FileErrorCode { Aborted, NotFound, PermissionDenied, NotDirectory, IsDirectory, Invalid, NotSupported, Unknown }
#[derive(Debug, Clone, thiserror::Error)]
#[error("{code:?}: {message}")]
pub struct FileError { pub code: FileErrorCode, pub message: String, pub path: Option<String> }
impl FileError { pub fn new(code: FileErrorCode, message: impl Into<String>, path: Option<String>) -> Self {...} }

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecutionErrorCode { Aborted, Timeout, ShellUnavailable, SpawnError, CallbackError, Unknown }
#[derive(Debug, Clone, thiserror::Error)]
#[error("{code:?}: {message}")]
pub struct ExecutionError { pub code: ExecutionErrorCode, pub message: String }

#[derive(Debug, Clone, Copy, PartialEq, Eq)] pub enum FileKind { File, Directory, Symlink }
#[derive(Debug, Clone, PartialEq)]
pub struct FileInfo { pub name: String, pub path: String, pub kind: FileKind, pub size: u64, pub mtime_ms: f64 }

#[derive(Default)]
pub struct ExecOptions {
    pub cwd: Option<String>,
    pub env: std::collections::HashMap<String, String>,
    pub timeout: Option<std::time::Duration>,
    pub cancel: Option<tokio_util::sync::CancellationToken>,
    pub on_stdout: Option<Box<dyn Fn(&str) + Send + Sync>>,
    pub on_stderr: Option<Box<dyn Fn(&str) + Send + Sync>>,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExecOutput { pub stdout: String, pub stderr: String, pub exit_code: i32 }

#[async_trait::async_trait]
pub trait FileSystem: Send + Sync {
    fn cwd(&self) -> &str;
    async fn absolute_path(&self, path: &str) -> Result<String, FileError>;
    async fn join_path(&self, parts: &[String]) -> Result<String, FileError>;
    async fn read_text_file(&self, path: &str, cancel: Option<&CancellationToken>) -> Result<String, FileError>;
    async fn read_text_lines(&self, path: &str, max_lines: Option<usize>, cancel: Option<&CancellationToken>) -> Result<Vec<String>, FileError>;
    async fn read_binary_file(&self, path: &str, cancel: Option<&CancellationToken>) -> Result<Vec<u8>, FileError>;
    async fn write_file(&self, path: &str, content: &[u8], cancel: Option<&CancellationToken>) -> Result<(), FileError>;
    async fn append_file(&self, path: &str, content: &[u8]) -> Result<(), FileError>;
    async fn file_info(&self, path: &str) -> Result<FileInfo, FileError>;
    async fn list_dir(&self, path: &str, cancel: Option<&CancellationToken>) -> Result<Vec<FileInfo>, FileError>;
    async fn canonical_path(&self, path: &str) -> Result<String, FileError>;
    async fn exists(&self, path: &str) -> Result<bool, FileError>;
    async fn create_dir(&self, path: &str, recursive: bool) -> Result<(), FileError>;
    async fn remove(&self, path: &str, recursive: bool, force: bool) -> Result<(), FileError>;
    async fn create_temp_dir(&self, prefix: &str) -> Result<String, FileError>;
    async fn create_temp_file(&self, prefix: &str, suffix: &str) -> Result<String, FileError>;
}
#[async_trait::async_trait]
pub trait Shell: Send + Sync {
    async fn exec(&self, command: &str, options: ExecOptions) -> Result<ExecOutput, ExecutionError>;
    async fn cleanup(&self);
}
pub trait ExecutionEnv: FileSystem + Shell {}
pub struct LocalExecutionEnv { cwd: String, shell_path: Option<String> }
```

## Tasks

### Task 5.1: Errors + value types
**Files:** new `crates/pi-agent/src/harness/mod.rs`, `crates/pi-agent/src/harness/env.rs`; modify `lib.rs` (add `pub mod harness;`).
- [ ] Define `FileErrorCode`, `FileError`, `ExecutionErrorCode`, `ExecutionError`, `FileKind`, `FileInfo`, `ExecOptions`, `ExecOutput` (signatures above). Add a `from_io_error(e: &std::io::Error, path) -> FileError` mapper (ErrorKind::NotFound→NotFound, PermissionDenied→PermissionDenied, etc., matching pi's `toFileError` errno mapping).
- [ ] `harness/mod.rs`: `pub mod env;` and re-export the env items; `lib.rs`: `pub mod harness;`.
- [ ] Tests: `from_io_error` maps a NotFound io error to `FileErrorCode::NotFound`; `FileError` Display includes the code.
- [ ] Gate + commit: `feat(pi-agent): add execution-environment error and value types`.

### Task 5.2: FileSystem trait + LocalExecutionEnv file ops
**Files:** `crates/pi-agent/src/harness/env.rs`.
- [ ] Define the `FileSystem` trait. Implement it for `LocalExecutionEnv` with `tokio::fs`: path resolution against `cwd` (relative→`cwd`-joined absolute); `read_text_file`, `read_text_lines` (stop at `max_lines` via `BufReader::lines`), `read_binary_file`, `write_file` (create parent dirs), `append_file`, `file_info`/`list_dir` (via `symlink_metadata` for `FileKind`), `canonical_path`, `exists` (Ok(false) on NotFound), `create_dir`, `remove`, `create_temp_dir` (`std::env::temp_dir()` + `uuid::Uuid::new_v4()` + create), `create_temp_file`. Check `cancel.is_cancelled()` at entry of the cancellable ops → `FileError::new(Aborted, ...)`.
- [ ] Tests (real fs, against a per-test temp dir created via the impl or `tempfile`): write→read round-trip; read_text_lines respects max_lines; list_dir returns expected entries with kinds; file_info on a dir gives `Directory`; read missing file → `NotFound`; exists false for missing; create_dir + remove(recursive); create_temp_dir returns an existing dir.
- [ ] Gate + commit: `feat(pi-agent): add FileSystem trait and local filesystem impl`.

### Task 5.3: Shell trait + LocalExecutionEnv exec
**Files:** `crates/pi-agent/src/harness/env.rs`.
- [ ] Define `Shell` + `ExecutionEnv`. Implement `exec` with `tokio::process::Command`: shell discovery faithful to pi's `getShellConfig` (Windows: `%ProgramFiles%\Git\bin\bash.exe`, then `where bash.exe`; else `/bin/bash`, then `which bash`, then `sh`); run `shell -c command`; capture stdout/stderr; invoke `on_stdout`/`on_stderr` per chunk; honor `timeout` (kill + `ExecutionError(Timeout)`); honor `cancel` via `tokio::select!` (kill + `ExecutionError(Aborted)`); map spawn failure → `SpawnError`; missing shell → `ShellUnavailable`. `cleanup` is a no-op. Implement the empty `ExecutionEnv` marker for `LocalExecutionEnv`.
- [ ] Tests (real shell — the dev environment has Git Bash): `exec("echo hello")` → stdout contains "hello", exit_code 0; `exec("exit 3")` → exit_code 3; a command writing to stderr is captured; `on_stdout` callback receives output; a pre-cancelled token → `ExecutionError(Aborted)`. (Guard shell-dependent tests so they fail loudly if no shell is found rather than silently passing.)
- [ ] Gate + commit: `feat(pi-agent): add Shell trait and local exec impl`.

### Task 5.4: Re-exports + integration test
**Files:** `crates/pi-agent/src/lib.rs`; new `crates/pi-agent/tests/env_contract.rs`.
- [ ] Re-export the public env API from `lib.rs` (`FileSystem`, `Shell`, `ExecutionEnv`, `LocalExecutionEnv`, `FileError`, `FileErrorCode`, `ExecutionError`, `ExecutionErrorCode`, `FileInfo`, `FileKind`, `ExecOptions`, `ExecOutput`).
- [ ] Integration test: construct `LocalExecutionEnv` in a temp dir; write a file, read it back, list the dir, exec a command that reads the file (`cat`/`type` via bash) — through the public API.
- [ ] Final gate: `cargo test && cargo fmt --check && cargo clippy --all-targets -- -D warnings`.
- [ ] Commit: `test(pi-agent): add execution-environment integration test`.

## Self-review (author)
- Coverage: errors + io mapping (5.1); full FileSystem + local impl (5.2); Shell exec with shell discovery, timeout, cancel, callbacks (5.3); public API + integration (5.4). Not wired to agent — Phase 7.
- Consistency: `FileError`/`ExecutionError`/`FileInfo`/`FileKind`/`ExecOptions`/`ExecOutput`/`FileSystem`/`Shell`/`ExecutionEnv`/`LocalExecutionEnv` names stable across tasks and re-exports.
- Risk spots: `mtime_ms` as `f64` (from `SystemTime`→ms); symlink vs metadata (use `symlink_metadata` for kind, like pi's `lstat`); Windows path handling; shell discovery on the CI/dev box (Git Bash present); `on_stdout`/`on_stderr` callback ownership in `ExecOptions` (boxed `Fn`); cancel via `select!` killing the child.
```
