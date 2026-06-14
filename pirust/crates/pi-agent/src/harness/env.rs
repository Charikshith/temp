use std::collections::HashMap;
use std::io;
use std::path::Path;
use std::time::{Duration, UNIX_EPOCH};
use tokio_util::sync::CancellationToken;

// ── error types ──────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FileErrorCode {
    Aborted,
    NotFound,
    PermissionDenied,
    NotDirectory,
    IsDirectory,
    Invalid,
    NotSupported,
    Unknown,
}

#[derive(Debug, Clone, thiserror::Error)]
#[error("{code:?}: {message}")]
pub struct FileError {
    pub code: FileErrorCode,
    pub message: String,
    pub path: Option<String>,
}

impl FileError {
    pub fn new(code: FileErrorCode, message: impl Into<String>, path: Option<String>) -> Self {
        Self {
            code,
            message: message.into(),
            path,
        }
    }

    pub fn from_io_error(e: &io::Error, path: Option<String>) -> Self {
        let message = e.to_string();
        let code = match e.kind() {
            io::ErrorKind::NotFound => FileErrorCode::NotFound,
            io::ErrorKind::PermissionDenied => FileErrorCode::PermissionDenied,
            io::ErrorKind::AlreadyExists => FileErrorCode::Invalid,
            io::ErrorKind::InvalidInput | io::ErrorKind::InvalidData => FileErrorCode::Invalid,
            _ => {
                // Check raw OS error codes
                match e.raw_os_error() {
                    Some(code) => match code {
                        // Unix: ENOENT=2, Windows: ERROR_FILE_NOT_FOUND=2, ERROR_PATH_NOT_FOUND=3
                        2 | 3 => FileErrorCode::NotFound,
                        // Unix: EACCES=13, Windows: ERROR_ACCESS_DENIED=5
                        5 | 13 => FileErrorCode::PermissionDenied,
                        // Unix: EPERM=1
                        1 => FileErrorCode::PermissionDenied,
                        // Unix: ENOTDIR=20, Windows: ERROR_DIRECTORY=267
                        20 | 267 => FileErrorCode::NotDirectory,
                        // Unix: EISDIR=21
                        21 => FileErrorCode::IsDirectory,
                        // Unix: EINVAL=22, Windows: ERROR_ALREADY_EXISTS=183
                        22 | 183 => FileErrorCode::Invalid,
                        _ => FileErrorCode::Unknown,
                    },
                    None => FileErrorCode::Unknown,
                }
            }
        };
        Self {
            code,
            message,
            path,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecutionErrorCode {
    Aborted,
    Timeout,
    ShellUnavailable,
    SpawnError,
    CallbackError,
    Unknown,
}

#[derive(Debug, Clone, thiserror::Error)]
#[error("{code:?}: {message}")]
pub struct ExecutionError {
    pub code: ExecutionErrorCode,
    pub message: String,
}

impl ExecutionError {
    pub fn new(code: ExecutionErrorCode, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }
}

// ── value types ──────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FileKind {
    File,
    Directory,
    Symlink,
}

#[derive(Debug, Clone, PartialEq)]
pub struct FileInfo {
    pub name: String,
    pub path: String,
    pub kind: FileKind,
    pub size: u64,
    pub mtime_ms: f64,
}

/// Callback type for streaming stdout/stderr lines.
pub type OutputCallback = Box<dyn Fn(&str) + Send + Sync>;

#[derive(Default)]
pub struct ExecOptions {
    pub cwd: Option<String>,
    pub env: HashMap<String, String>,
    pub timeout: Option<Duration>,
    pub cancel: Option<CancellationToken>,
    pub on_stdout: Option<OutputCallback>,
    pub on_stderr: Option<OutputCallback>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExecOutput {
    pub stdout: String,
    pub stderr: String,
    pub exit_code: i32,
}

// ── LocalExecutionEnv ─────────────────────────────────────────────────────────

pub struct LocalExecutionEnv {
    pub(crate) cwd: String,
    pub(crate) shell_path: Option<String>,
}

impl LocalExecutionEnv {
    pub fn new(cwd: impl Into<String>) -> Self {
        Self {
            cwd: cwd.into(),
            shell_path: None,
        }
    }

    pub fn with_shell(cwd: impl Into<String>, shell_path: impl Into<String>) -> Self {
        Self {
            cwd: cwd.into(),
            shell_path: Some(shell_path.into()),
        }
    }
}

// ── path helpers ──────────────────────────────────────────────────────────────

fn resolve_path(cwd: &str, path: &str) -> String {
    let p = Path::new(path);
    if p.is_absolute() {
        path.to_string()
    } else {
        Path::new(cwd).join(path).to_string_lossy().into_owned()
    }
}

fn mtime_ms(metadata: &std::fs::Metadata) -> f64 {
    metadata
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_secs_f64() * 1000.0)
        .unwrap_or(0.0)
}

fn file_info_from_metadata(path: &str, meta: &std::fs::Metadata) -> Result<FileInfo, FileError> {
    let kind = if meta.is_symlink() {
        FileKind::Symlink
    } else if meta.is_dir() {
        FileKind::Directory
    } else if meta.is_file() {
        FileKind::File
    } else {
        return Err(FileError::new(
            FileErrorCode::Invalid,
            "Unsupported file type",
            Some(path.to_string()),
        ));
    };
    let name = Path::new(path)
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| path.to_string());
    Ok(FileInfo {
        name,
        path: path.to_string(),
        kind,
        size: meta.len(),
        mtime_ms: mtime_ms(meta),
    })
}

// ── FileSystem trait ──────────────────────────────────────────────────────────

#[async_trait::async_trait]
pub trait FileSystem: Send + Sync {
    fn cwd(&self) -> &str;
    async fn absolute_path(&self, path: &str) -> Result<String, FileError>;
    async fn join_path(&self, parts: &[String]) -> Result<String, FileError>;
    async fn read_text_file(
        &self,
        path: &str,
        cancel: Option<&CancellationToken>,
    ) -> Result<String, FileError>;
    async fn read_text_lines(
        &self,
        path: &str,
        max_lines: Option<usize>,
        cancel: Option<&CancellationToken>,
    ) -> Result<Vec<String>, FileError>;
    async fn read_binary_file(
        &self,
        path: &str,
        cancel: Option<&CancellationToken>,
    ) -> Result<Vec<u8>, FileError>;
    async fn write_file(
        &self,
        path: &str,
        content: &[u8],
        cancel: Option<&CancellationToken>,
    ) -> Result<(), FileError>;
    async fn append_file(&self, path: &str, content: &[u8]) -> Result<(), FileError>;
    async fn file_info(&self, path: &str) -> Result<FileInfo, FileError>;
    async fn list_dir(
        &self,
        path: &str,
        cancel: Option<&CancellationToken>,
    ) -> Result<Vec<FileInfo>, FileError>;
    async fn canonical_path(&self, path: &str) -> Result<String, FileError>;
    async fn exists(&self, path: &str) -> Result<bool, FileError>;
    async fn create_dir(&self, path: &str, recursive: bool) -> Result<(), FileError>;
    async fn remove(&self, path: &str, recursive: bool, force: bool) -> Result<(), FileError>;
    async fn create_temp_dir(&self, prefix: &str) -> Result<String, FileError>;
    async fn create_temp_file(&self, prefix: &str, suffix: &str) -> Result<String, FileError>;
}

#[async_trait::async_trait]
impl FileSystem for LocalExecutionEnv {
    fn cwd(&self) -> &str {
        &self.cwd
    }

    async fn absolute_path(&self, path: &str) -> Result<String, FileError> {
        Ok(resolve_path(&self.cwd, path))
    }

    async fn join_path(&self, parts: &[String]) -> Result<String, FileError> {
        if parts.is_empty() {
            return Ok(String::new());
        }
        let mut result = Path::new(&parts[0]).to_path_buf();
        for part in &parts[1..] {
            result = result.join(part);
        }
        Ok(result.to_string_lossy().into_owned())
    }

    async fn read_text_file(
        &self,
        path: &str,
        cancel: Option<&CancellationToken>,
    ) -> Result<String, FileError> {
        if let Some(ct) = cancel {
            if ct.is_cancelled() {
                return Err(FileError::new(FileErrorCode::Aborted, "aborted", None));
            }
        }
        let resolved = resolve_path(&self.cwd, path);
        tokio::fs::read_to_string(&resolved)
            .await
            .map_err(|e| FileError::from_io_error(&e, Some(resolved)))
    }

    async fn read_text_lines(
        &self,
        path: &str,
        max_lines: Option<usize>,
        cancel: Option<&CancellationToken>,
    ) -> Result<Vec<String>, FileError> {
        if let Some(ct) = cancel {
            if ct.is_cancelled() {
                return Err(FileError::new(FileErrorCode::Aborted, "aborted", None));
            }
        }
        if let Some(0) = max_lines {
            return Ok(vec![]);
        }
        let resolved = resolve_path(&self.cwd, path);
        let file = tokio::fs::File::open(&resolved)
            .await
            .map_err(|e| FileError::from_io_error(&e, Some(resolved.clone())))?;
        use tokio::io::AsyncBufReadExt;
        let reader = tokio::io::BufReader::new(file);
        let mut lines_iter = reader.lines();
        let mut lines = Vec::new();
        loop {
            if let Some(ct) = cancel {
                if ct.is_cancelled() {
                    return Err(FileError::new(FileErrorCode::Aborted, "aborted", None));
                }
            }
            match lines_iter.next_line().await {
                Ok(Some(line)) => {
                    lines.push(line);
                    if let Some(max) = max_lines {
                        if lines.len() >= max {
                            break;
                        }
                    }
                }
                Ok(None) => break,
                Err(e) => return Err(FileError::from_io_error(&e, Some(resolved.clone()))),
            }
        }
        Ok(lines)
    }

    async fn read_binary_file(
        &self,
        path: &str,
        cancel: Option<&CancellationToken>,
    ) -> Result<Vec<u8>, FileError> {
        if let Some(ct) = cancel {
            if ct.is_cancelled() {
                return Err(FileError::new(FileErrorCode::Aborted, "aborted", None));
            }
        }
        let resolved = resolve_path(&self.cwd, path);
        tokio::fs::read(&resolved)
            .await
            .map_err(|e| FileError::from_io_error(&e, Some(resolved)))
    }

    async fn write_file(
        &self,
        path: &str,
        content: &[u8],
        cancel: Option<&CancellationToken>,
    ) -> Result<(), FileError> {
        if let Some(ct) = cancel {
            if ct.is_cancelled() {
                return Err(FileError::new(FileErrorCode::Aborted, "aborted", None));
            }
        }
        let resolved = resolve_path(&self.cwd, path);
        if let Some(parent) = Path::new(&resolved).parent() {
            tokio::fs::create_dir_all(parent)
                .await
                .map_err(|e| FileError::from_io_error(&e, Some(resolved.clone())))?;
        }
        if let Some(ct) = cancel {
            if ct.is_cancelled() {
                return Err(FileError::new(FileErrorCode::Aborted, "aborted", None));
            }
        }
        tokio::fs::write(&resolved, content)
            .await
            .map_err(|e| FileError::from_io_error(&e, Some(resolved)))
    }

    async fn append_file(&self, path: &str, content: &[u8]) -> Result<(), FileError> {
        let resolved = resolve_path(&self.cwd, path);
        if let Some(parent) = Path::new(&resolved).parent() {
            tokio::fs::create_dir_all(parent)
                .await
                .map_err(|e| FileError::from_io_error(&e, Some(resolved.clone())))?;
        }
        use tokio::io::AsyncWriteExt;
        let mut file = tokio::fs::OpenOptions::new()
            .append(true)
            .create(true)
            .open(&resolved)
            .await
            .map_err(|e| FileError::from_io_error(&e, Some(resolved.clone())))?;
        file.write_all(content)
            .await
            .map_err(|e| FileError::from_io_error(&e, Some(resolved)))
    }

    async fn file_info(&self, path: &str) -> Result<FileInfo, FileError> {
        let resolved = resolve_path(&self.cwd, path);
        let meta = tokio::fs::symlink_metadata(&resolved)
            .await
            .map_err(|e| FileError::from_io_error(&e, Some(resolved.clone())))?;
        file_info_from_metadata(&resolved, &meta)
    }

    async fn list_dir(
        &self,
        path: &str,
        cancel: Option<&CancellationToken>,
    ) -> Result<Vec<FileInfo>, FileError> {
        if let Some(ct) = cancel {
            if ct.is_cancelled() {
                return Err(FileError::new(FileErrorCode::Aborted, "aborted", None));
            }
        }
        let resolved = resolve_path(&self.cwd, path);
        let mut dir = tokio::fs::read_dir(&resolved)
            .await
            .map_err(|e| FileError::from_io_error(&e, Some(resolved.clone())))?;
        let mut infos = Vec::new();
        loop {
            if let Some(ct) = cancel {
                if ct.is_cancelled() {
                    return Err(FileError::new(FileErrorCode::Aborted, "aborted", None));
                }
            }
            match dir.next_entry().await {
                Ok(Some(entry)) => {
                    let entry_path = entry.path().to_string_lossy().into_owned();
                    match tokio::fs::symlink_metadata(&entry_path).await {
                        Ok(meta) => {
                            if let Ok(info) = file_info_from_metadata(&entry_path, &meta) {
                                infos.push(info);
                            }
                        }
                        Err(e) => {
                            return Err(FileError::from_io_error(&e, Some(entry_path)));
                        }
                    }
                }
                Ok(None) => break,
                Err(e) => return Err(FileError::from_io_error(&e, Some(resolved.clone()))),
            }
        }
        Ok(infos)
    }

    async fn canonical_path(&self, path: &str) -> Result<String, FileError> {
        let resolved = resolve_path(&self.cwd, path);
        tokio::fs::canonicalize(&resolved)
            .await
            .map(|p| p.to_string_lossy().into_owned())
            .map_err(|e| FileError::from_io_error(&e, Some(resolved)))
    }

    async fn exists(&self, path: &str) -> Result<bool, FileError> {
        match self.file_info(path).await {
            Ok(_) => Ok(true),
            Err(e) if e.code == FileErrorCode::NotFound => Ok(false),
            Err(e) => Err(e),
        }
    }

    async fn create_dir(&self, path: &str, recursive: bool) -> Result<(), FileError> {
        let resolved = resolve_path(&self.cwd, path);
        if recursive {
            tokio::fs::create_dir_all(&resolved)
                .await
                .map_err(|e| FileError::from_io_error(&e, Some(resolved)))
        } else {
            tokio::fs::create_dir(&resolved)
                .await
                .map_err(|e| FileError::from_io_error(&e, Some(resolved)))
        }
    }

    async fn remove(&self, path: &str, recursive: bool, force: bool) -> Result<(), FileError> {
        let resolved = resolve_path(&self.cwd, path);
        // If force, treat not-found as ok
        let result = if recursive {
            tokio::fs::remove_dir_all(&resolved).await
        } else {
            // Try file first, then dir
            match tokio::fs::remove_file(&resolved).await {
                Ok(()) => Ok(()),
                Err(e) if e.kind() == io::ErrorKind::NotFound => {
                    if force {
                        return Ok(());
                    }
                    Err(e)
                }
                Err(_) => {
                    // Try as directory
                    tokio::fs::remove_dir(&resolved).await
                }
            }
        };
        match result {
            Ok(()) => Ok(()),
            Err(e) if force && e.kind() == io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(FileError::from_io_error(&e, Some(resolved))),
        }
    }

    async fn create_temp_dir(&self, prefix: &str) -> Result<String, FileError> {
        let base = std::env::temp_dir();
        let dir_name = format!("{}{}", prefix, uuid::Uuid::new_v4());
        let full_path = base.join(&dir_name);
        tokio::fs::create_dir_all(&full_path).await.map_err(|e| {
            FileError::from_io_error(&e, Some(full_path.to_string_lossy().into_owned()))
        })?;
        Ok(full_path.to_string_lossy().into_owned())
    }

    async fn create_temp_file(&self, prefix: &str, suffix: &str) -> Result<String, FileError> {
        let dir = self.create_temp_dir("tmp-").await?;
        let file_name = format!("{}{}{}", prefix, uuid::Uuid::new_v4(), suffix);
        let file_path = Path::new(&dir).join(&file_name);
        let file_path_str = file_path.to_string_lossy().into_owned();
        tokio::fs::File::create(&file_path)
            .await
            .map_err(|e| FileError::from_io_error(&e, Some(file_path_str.clone())))?;
        Ok(file_path_str)
    }
}

// ── Shell trait ───────────────────────────────────────────────────────────────

#[async_trait::async_trait]
pub trait Shell: Send + Sync {
    async fn exec(&self, command: &str, options: ExecOptions)
        -> Result<ExecOutput, ExecutionError>;
    async fn cleanup(&self);
}

pub trait ExecutionEnv: FileSystem + Shell {}

// ── shell discovery ───────────────────────────────────────────────────────────

async fn find_bash_on_path() -> Option<String> {
    let (cmd, arg) = if cfg!(windows) {
        ("where", "bash.exe")
    } else {
        ("which", "bash")
    };

    let output = tokio::process::Command::new(cmd)
        .arg(arg)
        .output()
        .await
        .ok()?;

    if !output.status.success() {
        return None;
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    let first = stdout.trim().lines().next()?.to_string();
    if tokio::fs::metadata(&first).await.is_ok() {
        Some(first)
    } else {
        None
    }
}

async fn find_shell(custom_path: Option<&str>) -> Result<(String, Vec<String>), ExecutionError> {
    if let Some(path) = custom_path {
        if tokio::fs::metadata(path).await.is_ok() {
            return Ok((path.to_string(), vec!["-c".to_string()]));
        }
        return Err(ExecutionError::new(
            ExecutionErrorCode::ShellUnavailable,
            format!("Custom shell path not found: {}", path),
        ));
    }

    if cfg!(windows) {
        // Windows: try %ProgramFiles%\Git\bin\bash.exe then %ProgramFiles(x86)%
        let mut candidates: Vec<String> = Vec::new();
        if let Ok(pf) = std::env::var("ProgramFiles") {
            candidates.push(format!("{}\\Git\\bin\\bash.exe", pf));
        }
        if let Ok(pf86) = std::env::var("ProgramFiles(x86)") {
            candidates.push(format!("{}\\Git\\bin\\bash.exe", pf86));
        }
        for candidate in &candidates {
            if tokio::fs::metadata(candidate).await.is_ok() {
                return Ok((candidate.clone(), vec!["-c".to_string()]));
            }
        }
        if let Some(bash) = find_bash_on_path().await {
            return Ok((bash, vec!["-c".to_string()]));
        }
        return Err(ExecutionError::new(
            ExecutionErrorCode::ShellUnavailable,
            "No bash shell found on Windows",
        ));
    }

    // Unix
    if tokio::fs::metadata("/bin/bash").await.is_ok() {
        return Ok(("/bin/bash".to_string(), vec!["-c".to_string()]));
    }
    if let Some(bash) = find_bash_on_path().await {
        return Ok((bash, vec!["-c".to_string()]));
    }
    Ok(("sh".to_string(), vec!["-c".to_string()]))
}

// ── Shell impl ────────────────────────────────────────────────────────────────

#[async_trait::async_trait]
impl Shell for LocalExecutionEnv {
    async fn exec(
        &self,
        command: &str,
        options: ExecOptions,
    ) -> Result<ExecOutput, ExecutionError> {
        // Pre-flight cancellation check
        if let Some(ref ct) = options.cancel {
            if ct.is_cancelled() {
                return Err(ExecutionError::new(ExecutionErrorCode::Aborted, "aborted"));
            }
        }

        let shell_info = find_shell(self.shell_path.as_deref()).await?;
        let cwd = options
            .cwd
            .as_deref()
            .map(|c| resolve_path(&self.cwd, c))
            .unwrap_or_else(|| self.cwd.clone());

        let mut child = tokio::process::Command::new(&shell_info.0)
            .args(&shell_info.1)
            .arg(command)
            .current_dir(&cwd)
            .envs(&options.env)
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .map_err(|e| ExecutionError::new(ExecutionErrorCode::SpawnError, e.to_string()))?;

        // Take stdout/stderr handles before consuming child
        let child_stdout = child.stdout.take().expect("stdout piped");
        let child_stderr = child.stderr.take().expect("stderr piped");

        // Shared collectors
        use std::sync::{Arc, Mutex};
        let stdout_buf: Arc<Mutex<String>> = Arc::new(Mutex::new(String::new()));
        let stderr_buf: Arc<Mutex<String>> = Arc::new(Mutex::new(String::new()));

        let on_stdout = options.on_stdout;
        let on_stderr = options.on_stderr;

        // Spawn tasks to drain stdout / stderr
        let stdout_buf_clone = Arc::clone(&stdout_buf);
        let stdout_task = tokio::spawn(async move {
            use tokio::io::AsyncBufReadExt;
            let mut reader = tokio::io::BufReader::new(child_stdout).lines();
            while let Ok(Some(line)) = reader.next_line().await {
                if let Some(ref cb) = on_stdout {
                    cb(&line);
                }
                let mut buf = stdout_buf_clone.lock().unwrap();
                buf.push_str(&line);
                buf.push('\n');
            }
        });

        let stderr_buf_clone = Arc::clone(&stderr_buf);
        let stderr_task = tokio::spawn(async move {
            use tokio::io::AsyncBufReadExt;
            let mut reader = tokio::io::BufReader::new(child_stderr).lines();
            while let Ok(Some(line)) = reader.next_line().await {
                if let Some(ref cb) = on_stderr {
                    cb(&line);
                }
                let mut buf = stderr_buf_clone.lock().unwrap();
                buf.push_str(&line);
                buf.push('\n');
            }
        });

        // Wait for child with optional timeout and cancellation
        let exit_status = if let Some(timeout_dur) = options.timeout {
            if let Some(ref ct) = options.cancel {
                let cancel_fut = ct.clone().cancelled_owned();
                tokio::select! {
                    res = child.wait() => {
                        match res {
                            Ok(status) => Ok(status),
                            Err(e) => Err(ExecutionError::new(ExecutionErrorCode::Unknown, e.to_string())),
                        }
                    }
                    _ = tokio::time::sleep(timeout_dur) => {
                        let _ = child.kill().await;
                        Err(ExecutionError::new(ExecutionErrorCode::Timeout, "timeout"))
                    }
                    _ = cancel_fut => {
                        let _ = child.kill().await;
                        Err(ExecutionError::new(ExecutionErrorCode::Aborted, "aborted"))
                    }
                }
            } else {
                tokio::select! {
                    res = child.wait() => {
                        match res {
                            Ok(status) => Ok(status),
                            Err(e) => Err(ExecutionError::new(ExecutionErrorCode::Unknown, e.to_string())),
                        }
                    }
                    _ = tokio::time::sleep(timeout_dur) => {
                        let _ = child.kill().await;
                        Err(ExecutionError::new(ExecutionErrorCode::Timeout, "timeout"))
                    }
                }
            }
        } else if let Some(ref ct) = options.cancel {
            let cancel_fut = ct.clone().cancelled_owned();
            tokio::select! {
                res = child.wait() => {
                    match res {
                        Ok(status) => Ok(status),
                        Err(e) => Err(ExecutionError::new(ExecutionErrorCode::Unknown, e.to_string())),
                    }
                }
                _ = cancel_fut => {
                    let _ = child.kill().await;
                    Err(ExecutionError::new(ExecutionErrorCode::Aborted, "aborted"))
                }
            }
        } else {
            child
                .wait()
                .await
                .map_err(|e| ExecutionError::new(ExecutionErrorCode::Unknown, e.to_string()))
        };

        // On the error path (timeout/cancel), the child has been killed but a
        // grandchild process may still hold the stdout/stderr pipe write-ends open,
        // which would make the drain tasks block until that grandchild exits. Abort
        // the drain tasks so we return promptly instead of waiting on a killed tree.
        if exit_status.is_err() {
            stdout_task.abort();
            stderr_task.abort();
        }

        // Wait for IO tasks to settle (aborted tasks resolve quickly; on the success
        // path they finish naturally once the closed pipes yield EOF). Awaiting them
        // guarantees they have dropped their `Arc` clones before `try_unwrap` below.
        let _ = stdout_task.await;
        let _ = stderr_task.await;

        let exit_status = exit_status?;
        let stdout = Arc::try_unwrap(stdout_buf).unwrap().into_inner().unwrap();
        let stderr = Arc::try_unwrap(stderr_buf).unwrap().into_inner().unwrap();

        let exit_code = exit_status.code().unwrap_or(0);

        Ok(ExecOutput {
            stdout,
            stderr,
            exit_code,
        })
    }

    async fn cleanup(&self) {
        // no-op for local impl
    }
}

impl ExecutionEnv for LocalExecutionEnv {}

// ── tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    // ── Task 5.1 tests ────────────────────────────────────────────────────────

    #[test]
    fn from_io_error_not_found() {
        let e = io::Error::new(io::ErrorKind::NotFound, "no such file");
        let fe = FileError::from_io_error(&e, None);
        assert_eq!(fe.code, FileErrorCode::NotFound);
    }

    #[test]
    fn from_io_error_permission_denied() {
        let e = io::Error::new(io::ErrorKind::PermissionDenied, "access denied");
        let fe = FileError::from_io_error(&e, None);
        assert_eq!(fe.code, FileErrorCode::PermissionDenied);
    }

    #[test]
    fn file_error_display_includes_code() {
        let e = FileError::new(FileErrorCode::NotFound, "file not found", None);
        let s = e.to_string();
        assert!(
            s.contains("NotFound"),
            "Display should contain 'NotFound', got: {s}"
        );
    }

    #[test]
    fn execution_error_display_includes_code() {
        let e = ExecutionError::new(ExecutionErrorCode::Aborted, "aborted");
        let s = e.to_string();
        assert!(
            s.contains("Aborted"),
            "Display should contain 'Aborted', got: {s}"
        );
    }

    // ── Task 5.2 tests ────────────────────────────────────────────────────────

    fn make_env(dir: &str) -> LocalExecutionEnv {
        LocalExecutionEnv::new(dir)
    }

    #[tokio::test]
    async fn write_read_round_trip() {
        let td = tempfile::TempDir::new().unwrap();
        let env = make_env(td.path().to_str().unwrap());
        let path = td.path().join("test.txt").to_string_lossy().into_owned();
        env.write_file(&path, b"hello world", None).await.unwrap();
        let content = env.read_text_file(&path, None).await.unwrap();
        assert_eq!(content.trim(), "hello world");
    }

    #[tokio::test]
    async fn read_text_lines_respects_max_lines() {
        let td = tempfile::TempDir::new().unwrap();
        let env = make_env(td.path().to_str().unwrap());
        let path = td.path().join("lines.txt").to_string_lossy().into_owned();
        let content = "line1\nline2\nline3\nline4\nline5\n";
        env.write_file(&path, content.as_bytes(), None)
            .await
            .unwrap();
        let lines = env.read_text_lines(&path, Some(3), None).await.unwrap();
        assert_eq!(lines.len(), 3, "Expected 3 lines, got: {:?}", lines);
        assert_eq!(lines[0], "line1");
        assert_eq!(lines[2], "line3");
    }

    #[tokio::test]
    async fn list_dir_returns_entries_with_kinds() {
        let td = tempfile::TempDir::new().unwrap();
        let env = make_env(td.path().to_str().unwrap());
        let file_path = td.path().join("file.txt").to_string_lossy().into_owned();
        let dir_path = td.path().join("subdir").to_string_lossy().into_owned();
        env.write_file(&file_path, b"content", None).await.unwrap();
        env.create_dir(&dir_path, false).await.unwrap();

        let entries = env
            .list_dir(td.path().to_str().unwrap(), None)
            .await
            .unwrap();
        let has_file = entries.iter().any(|e| e.kind == FileKind::File);
        let has_dir = entries.iter().any(|e| e.kind == FileKind::Directory);
        assert!(has_file, "Should have a file entry");
        assert!(has_dir, "Should have a directory entry");
    }

    #[tokio::test]
    async fn file_info_on_dir_gives_directory() {
        let td = tempfile::TempDir::new().unwrap();
        let env = make_env(td.path().to_str().unwrap());
        let info = env.file_info(td.path().to_str().unwrap()).await.unwrap();
        assert_eq!(info.kind, FileKind::Directory);
    }

    #[tokio::test]
    async fn read_missing_file_returns_not_found() {
        let td = tempfile::TempDir::new().unwrap();
        let env = make_env(td.path().to_str().unwrap());
        let missing = td
            .path()
            .join("no_such_file.txt")
            .to_string_lossy()
            .into_owned();
        let result = env.read_text_file(&missing, None).await;
        assert!(result.is_err());
        assert_eq!(result.unwrap_err().code, FileErrorCode::NotFound);
    }

    #[tokio::test]
    async fn exists_false_for_missing() {
        let td = tempfile::TempDir::new().unwrap();
        let env = make_env(td.path().to_str().unwrap());
        let missing = td.path().join("no_such.txt").to_string_lossy().into_owned();
        let result = env.exists(&missing).await.unwrap();
        assert!(!result);
    }

    #[tokio::test]
    async fn create_dir_and_remove_recursive() {
        let td = tempfile::TempDir::new().unwrap();
        let env = make_env(td.path().to_str().unwrap());
        let nested = td.path().join("a/b/c").to_string_lossy().into_owned();
        env.create_dir(&nested, true).await.unwrap();
        assert!(env.exists(&nested).await.unwrap());
        let top = td.path().join("a").to_string_lossy().into_owned();
        env.remove(&top, true, false).await.unwrap();
        assert!(!env.exists(&top).await.unwrap());
    }

    #[tokio::test]
    async fn create_temp_dir_returns_existing_dir() {
        let td = tempfile::TempDir::new().unwrap();
        let env = make_env(td.path().to_str().unwrap());
        let dir = env.create_temp_dir("test-").await.unwrap();
        assert!(env.exists(&dir).await.unwrap());
        // cleanup
        env.remove(&dir, true, false).await.unwrap();
    }

    // ── Task 5.3 tests ────────────────────────────────────────────────────────

    async fn make_shell_env() -> LocalExecutionEnv {
        LocalExecutionEnv::new(std::env::temp_dir().to_str().unwrap())
    }

    async fn require_shell(env: &LocalExecutionEnv) {
        let result = env.exec("echo ping", ExecOptions::default()).await;
        if let Err(e) = &result {
            if e.code == ExecutionErrorCode::ShellUnavailable {
                panic!("Shell not available on this machine — cannot run shell test: {e}");
            }
        }
    }

    #[tokio::test]
    async fn exec_echo_hello() {
        let env = make_shell_env().await;
        require_shell(&env).await;
        let output = env
            .exec("echo hello", ExecOptions::default())
            .await
            .unwrap();
        assert!(
            output.stdout.contains("hello"),
            "Expected 'hello' in stdout, got: {:?}",
            output.stdout
        );
        assert_eq!(output.exit_code, 0);
    }

    #[tokio::test]
    async fn exec_exit_code() {
        let env = make_shell_env().await;
        require_shell(&env).await;
        let output = env.exec("exit 3", ExecOptions::default()).await.unwrap();
        assert_eq!(
            output.exit_code, 3,
            "Expected exit code 3, got: {}",
            output.exit_code
        );
    }

    #[tokio::test]
    async fn exec_stderr_captured() {
        let env = make_shell_env().await;
        require_shell(&env).await;
        let output = env
            .exec("echo err >&2", ExecOptions::default())
            .await
            .unwrap();
        assert!(
            output.stderr.contains("err"),
            "Expected 'err' in stderr, got: {:?}",
            output.stderr
        );
    }

    #[tokio::test]
    async fn exec_on_stdout_callback() {
        use std::sync::{Arc, Mutex};
        let env = make_shell_env().await;
        require_shell(&env).await;
        let received: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let received_clone = Arc::clone(&received);
        let opts = ExecOptions {
            on_stdout: Some(Box::new(move |line| {
                received_clone.lock().unwrap().push(line.to_string());
            })),
            ..Default::default()
        };
        env.exec("echo hello", opts).await.unwrap();
        let lines = received.lock().unwrap();
        let joined = lines.join(" ");
        assert!(
            joined.contains("hello"),
            "Callback should have received 'hello', got: {:?}",
            *lines
        );
    }

    #[tokio::test]
    async fn exec_pre_cancelled() {
        let env = make_shell_env().await;
        let ct = CancellationToken::new();
        ct.cancel();
        let opts = ExecOptions {
            cancel: Some(ct),
            ..Default::default()
        };
        let result = env.exec("echo should_not_run", opts).await;
        assert!(result.is_err());
        let err = result.unwrap_err();
        assert_eq!(
            err.code,
            ExecutionErrorCode::Aborted,
            "Expected Aborted, got: {:?}",
            err.code
        );
    }

    #[tokio::test]
    async fn exec_timeout() {
        let env = make_shell_env().await;
        require_shell(&env).await;
        let opts = ExecOptions {
            timeout: Some(Duration::from_millis(150)),
            ..Default::default()
        };
        // Long-running command (10s); the 150ms timeout must fire well before it finishes.
        let start = std::time::Instant::now();
        let result = env.exec("sleep 10", opts).await;
        let elapsed = start.elapsed();

        let err = result.expect_err("expected exec to fail with a timeout");
        assert_eq!(
            err.code,
            ExecutionErrorCode::Timeout,
            "Expected Timeout, got: {:?} ({err})",
            err.code
        );
        assert!(
            elapsed < Duration::from_secs(5),
            "exec should return promptly after timeout, took {elapsed:?}"
        );
    }

    #[tokio::test]
    async fn exec_cancel_during_exec() {
        let env = make_shell_env().await;
        require_shell(&env).await;
        let ct = CancellationToken::new();
        let opts = ExecOptions {
            cancel: Some(ct.clone()),
            ..Default::default()
        };

        // Cancel the token mid-flight from a separate task, after a short delay.
        let canceller = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(50)).await;
            ct.cancel();
        });

        // Long-running command (10s); cancellation must abort it well before it finishes.
        let start = std::time::Instant::now();
        let (result, _) = tokio::join!(env.exec("sleep 10", opts), canceller);
        let elapsed = start.elapsed();

        let err = result.expect_err("expected exec to fail with abort");
        assert_eq!(
            err.code,
            ExecutionErrorCode::Aborted,
            "Expected Aborted, got: {:?} ({err})",
            err.code
        );
        assert!(
            elapsed < Duration::from_secs(5),
            "exec should return promptly after cancel, took {elapsed:?}"
        );
    }
}
