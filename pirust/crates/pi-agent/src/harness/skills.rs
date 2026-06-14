//! Skill discovery, loading, validation, and formatting.
//!
//! Faithfully ports `packages/agent/src/harness/skills.ts`.
//! Skill loading uses the Phase-5 `ExecutionEnv` (filesystem-agnostic).

use std::sync::Arc;

use crate::harness::agent_harness::Skill;
use crate::harness::env::{ExecutionEnv, FileErrorCode, FileInfo, FileKind};

const MAX_NAME_LENGTH: usize = 64;
const MAX_DESCRIPTION_LENGTH: usize = 1024;
const IGNORE_FILE_NAMES: &[&str] = &[".gitignore", ".ignore", ".fdignore"];

// ---------------------------------------------------------------------------
// Diagnostics
// ---------------------------------------------------------------------------

/// Stable diagnostic code emitted during skill loading. Ports `SkillDiagnosticCode`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SkillDiagnosticCode {
    FileInfoFailed,
    ListFailed,
    ReadFailed,
    ParseFailed,
    InvalidMetadata,
}

/// Warning produced while loading skills. Ports `SkillDiagnostic`.
#[derive(Debug, Clone, PartialEq)]
pub struct SkillDiagnostic {
    /// Severity — currently always `"warning"`.
    pub kind: &'static str,
    /// Stable code for programmatic handling.
    pub code: SkillDiagnosticCode,
    /// Human-readable message.
    pub message: String,
    /// Path associated with the diagnostic.
    pub path: String,
}

impl SkillDiagnostic {
    fn warning(
        code: SkillDiagnosticCode,
        message: impl Into<String>,
        path: impl Into<String>,
    ) -> Self {
        SkillDiagnostic {
            kind: "warning",
            code,
            message: message.into(),
            path: path.into(),
        }
    }
}

// ---------------------------------------------------------------------------
// Frontmatter parsing
// ---------------------------------------------------------------------------

struct SkillFrontmatter {
    name: Option<String>,
    description: Option<String>,
    disable_model_invocation: bool,
}

/// Parse YAML frontmatter fenced by `---` lines.
///
/// Ports `parseFrontmatter` from skills.ts exactly:
/// - CRLF-normalize first.
/// - If the content does not start with `---`, return `(empty_frontmatter, whole_content)`.
/// - Find the closing `\n---`; if missing, return `(empty_frontmatter, whole_content)`.
/// - Parse YAML between the fences; trim the body.
fn parse_frontmatter(content: &str) -> Result<(serde_yaml::Value, String), String> {
    let normalized = content.replace("\r\n", "\n").replace('\r', "\n");
    if !normalized.starts_with("---") {
        return Ok((serde_yaml::Value::Mapping(Default::default()), normalized));
    }
    let end_index = match normalized[3..].find("\n---") {
        Some(i) => i + 3, // offset relative to normalized start
        None => return Ok((serde_yaml::Value::Mapping(Default::default()), normalized)),
    };
    let yaml_string = &normalized[4..end_index]; // slice 4..end (skip "---\n")
    let body = normalized[end_index + 4..].trim().to_string(); // skip "\n---"
    let value: serde_yaml::Value = serde_yaml::from_str(yaml_string).map_err(|e| e.to_string())?;
    let fm = match value {
        serde_yaml::Value::Null => serde_yaml::Value::Mapping(Default::default()),
        other => other,
    };
    Ok((fm, body))
}

fn skill_frontmatter_from_yaml(v: &serde_yaml::Value) -> SkillFrontmatter {
    let name = v.get("name").and_then(|v| v.as_str()).map(str::to_string);
    let description = v
        .get("description")
        .and_then(|v| v.as_str())
        .map(str::to_string);
    let disable_model_invocation = v
        .get("disable-model-invocation")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    SkillFrontmatter {
        name,
        description,
        disable_model_invocation,
    }
}

// ---------------------------------------------------------------------------
// Ignore-file handling
// ---------------------------------------------------------------------------

/// A collected set of gitignore-style patterns built from ignore files in the tree.
/// We manage patterns manually (rather than the `ignore` crate's builder) so that
/// we can prefix patterns for subdirectory ignore files, exactly matching the TS
/// `prefixIgnorePattern` + npm `ignore` semantics.
struct IgnoreMatcher {
    patterns: Vec<String>,
}

impl IgnoreMatcher {
    fn new() -> Self {
        IgnoreMatcher {
            patterns: Vec::new(),
        }
    }

    fn add_patterns(&mut self, patterns: Vec<String>) {
        self.patterns.extend(patterns);
    }

    /// Return `true` when `path` (a forward-slash relative path, optionally
    /// trailing `/` for directories) is ignored by the collected patterns.
    ///
    /// We use the `ignore` crate's `GitignoreBuilder` to evaluate each batch of
    /// accumulated patterns: build a gitignore from all accumulated patterns and
    /// ask it to match.
    fn ignores(&self, path: &str) -> bool {
        if self.patterns.is_empty() {
            return false;
        }
        // Build a temporary gitignore from all patterns.
        let mut builder = ignore::gitignore::GitignoreBuilder::new("/");
        for pat in &self.patterns {
            // Lines that are blank or comment-only are already filtered out before
            // being added to `patterns`, so we add them all directly.
            let _ = builder.add_line(None, pat);
        }
        let Ok(gi) = builder.build() else {
            return false;
        };
        let is_dir = path.ends_with('/');
        let clean = path.trim_end_matches('/');
        gi.matched(clean, is_dir).is_ignore()
    }
}

/// Port of `prefixIgnorePattern(line, prefix)`.
///
/// Returns `None` for blank lines and comments; otherwise prefixes the pattern
/// so it matches relative to a subdirectory root.
fn prefix_ignore_pattern(line: &str, prefix: &str) -> Option<String> {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return None;
    }
    // Comments: starts with `#` unless escaped with `\#`
    if trimmed.starts_with('#') && !trimmed.starts_with("\\#") {
        return None;
    }

    let mut pattern = line.to_string();
    let mut negated = false;
    if pattern.starts_with('!') {
        negated = true;
        pattern = pattern[1..].to_string();
    } else if pattern.starts_with("\\!") {
        pattern = pattern[1..].to_string();
    }
    if pattern.starts_with('/') {
        pattern = pattern[1..].to_string();
    }
    let prefixed = if !prefix.is_empty() {
        format!("{}{}", prefix, pattern)
    } else {
        pattern
    };
    Some(if negated {
        format!("!{}", prefixed)
    } else {
        prefixed
    })
}

// ---------------------------------------------------------------------------
// Path helpers (forward-slash semantics, matching the TS helpers)
// ---------------------------------------------------------------------------

/// Normalize a path to forward slashes (for consistent string-based path ops on Windows).
fn normalize_path(path: &str) -> String {
    path.replace('\\', "/")
}

fn join_env_path(base: &str, child: &str) -> String {
    let base = base.trim_end_matches('/');
    let child = child.trim_start_matches('/');
    format!("{}/{}", base, child)
}

fn dirname_env_path(path: &str) -> String {
    let normalized = path.trim_end_matches('/');
    let slash = normalized.rfind('/');
    match slash {
        None | Some(0) => "/".to_string(),
        Some(i) => normalized[..i].to_string(),
    }
}

fn basename_env_path(path: &str) -> String {
    let normalized = path.trim_end_matches('/');
    match normalized.rfind('/') {
        None => normalized.to_string(),
        Some(i) => normalized[i + 1..].to_string(),
    }
}

fn relative_env_path(root: &str, path: &str) -> String {
    let root = root.trim_end_matches('/');
    let path = path.trim_end_matches('/');
    if path == root {
        return String::new();
    }
    let prefix = format!("{}/", root);
    if path.starts_with(&prefix) {
        path[prefix.len()..].to_string()
    } else {
        path.trim_start_matches('/').to_string()
    }
}

// ---------------------------------------------------------------------------
// Symlink resolution
// ---------------------------------------------------------------------------

/// Resolve the effective kind of a `FileInfo`, following symlinks via `canonical_path`.
/// Ports `resolveKind`.
async fn resolve_kind(
    env: &Arc<dyn ExecutionEnv>,
    info: &FileInfo,
    diagnostics: &mut Vec<SkillDiagnostic>,
) -> Option<FileKind> {
    if info.kind == FileKind::File || info.kind == FileKind::Directory {
        return Some(info.kind);
    }
    // Symlink — follow it.
    let canonical = env.canonical_path(&info.path).await;
    let canonical = match canonical {
        Ok(p) => p,
        Err(e) => {
            if e.code != FileErrorCode::NotFound {
                diagnostics.push(SkillDiagnostic::warning(
                    SkillDiagnosticCode::FileInfoFailed,
                    e.to_string(),
                    info.path.clone(),
                ));
            }
            return None;
        }
    };
    let target = env.file_info(&canonical).await;
    match target {
        Ok(ti) => {
            if ti.kind == FileKind::File || ti.kind == FileKind::Directory {
                Some(ti.kind)
            } else {
                None
            }
        }
        Err(e) => {
            if e.code != FileErrorCode::NotFound {
                diagnostics.push(SkillDiagnostic::warning(
                    SkillDiagnosticCode::FileInfoFailed,
                    e.to_string(),
                    info.path.clone(),
                ));
            }
            None
        }
    }
}

// ---------------------------------------------------------------------------
// Ignore rule loading
// ---------------------------------------------------------------------------

/// Load ignore rules from `.gitignore`/`.ignore`/`.fdignore` in `dir`, prefixing
/// patterns so they work relative to `root_dir`. Ports `addIgnoreRules`.
async fn add_ignore_rules(
    env: &Arc<dyn ExecutionEnv>,
    matcher: &mut IgnoreMatcher,
    dir: &str,
    root_dir: &str,
    diagnostics: &mut Vec<SkillDiagnostic>,
) {
    let relative_dir = relative_env_path(root_dir, dir);
    let prefix = if relative_dir.is_empty() {
        String::new()
    } else {
        format!("{}/", relative_dir)
    };

    for filename in IGNORE_FILE_NAMES {
        let ignore_path = join_env_path(dir, filename);
        let info = env.file_info(&ignore_path).await;
        match info {
            Err(e) => {
                if e.code != FileErrorCode::NotFound {
                    diagnostics.push(SkillDiagnostic::warning(
                        SkillDiagnosticCode::FileInfoFailed,
                        e.to_string(),
                        ignore_path,
                    ));
                }
                continue;
            }
            Ok(fi) => {
                if fi.kind != FileKind::File {
                    continue;
                }
            }
        }
        let content = env.read_text_file(&ignore_path, None).await;
        match content {
            Err(e) => {
                diagnostics.push(SkillDiagnostic::warning(
                    SkillDiagnosticCode::ReadFailed,
                    e.to_string(),
                    ignore_path,
                ));
                continue;
            }
            Ok(text) => {
                let patterns: Vec<String> = text
                    .lines()
                    .filter_map(|line| prefix_ignore_pattern(line, &prefix))
                    .collect();
                if !patterns.is_empty() {
                    matcher.add_patterns(patterns);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Name / description validation
// ---------------------------------------------------------------------------

/// Validate skill name. Ports `validateName`.
fn validate_name(name: &str, parent_dir_name: &str) -> Vec<String> {
    let mut errors = Vec::new();
    if name != parent_dir_name {
        errors.push(format!(
            "name \"{}\" does not match parent directory \"{}\"",
            name, parent_dir_name
        ));
    }
    if name.len() > MAX_NAME_LENGTH {
        errors.push(format!(
            "name exceeds {} characters ({})",
            MAX_NAME_LENGTH,
            name.len()
        ));
    }
    if !name
        .chars()
        .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-')
    {
        errors.push(
            "name contains invalid characters (must be lowercase a-z, 0-9, hyphens only)"
                .to_string(),
        );
    }
    if name.starts_with('-') || name.ends_with('-') {
        errors.push("name must not start or end with a hyphen".to_string());
    }
    if name.contains("--") {
        errors.push("name must not contain consecutive hyphens".to_string());
    }
    errors
}

/// Validate skill description. Ports `validateDescription`.
fn validate_description(description: Option<&str>) -> Vec<String> {
    let mut errors = Vec::new();
    match description {
        None | Some("") => {
            errors.push("description is required".to_string());
        }
        Some(d) if d.trim().is_empty() => {
            errors.push("description is required".to_string());
        }
        Some(d) if d.len() > MAX_DESCRIPTION_LENGTH => {
            errors.push(format!(
                "description exceeds {} characters ({})",
                MAX_DESCRIPTION_LENGTH,
                d.len()
            ));
        }
        _ => {}
    }
    errors
}

// ---------------------------------------------------------------------------
// Single-file loading
// ---------------------------------------------------------------------------

async fn load_skill_from_file(
    env: &Arc<dyn ExecutionEnv>,
    file_path: &str,
) -> (Option<Skill>, Vec<SkillDiagnostic>) {
    let mut diagnostics = Vec::new();

    let raw = match env.read_text_file(file_path, None).await {
        Err(e) => {
            diagnostics.push(SkillDiagnostic::warning(
                SkillDiagnosticCode::ReadFailed,
                e.to_string(),
                file_path,
            ));
            return (None, diagnostics);
        }
        Ok(text) => text,
    };

    let (fm_value, body) = match parse_frontmatter(&raw) {
        Err(e) => {
            diagnostics.push(SkillDiagnostic::warning(
                SkillDiagnosticCode::ParseFailed,
                e,
                file_path,
            ));
            return (None, diagnostics);
        }
        Ok(pair) => pair,
    };

    let fm = skill_frontmatter_from_yaml(&fm_value);
    let skill_dir = dirname_env_path(file_path);
    let parent_dir_name = basename_env_path(&skill_dir);

    // Validate description first (mirrors skills.ts order)
    let desc_ref = fm.description.as_deref();
    for err in validate_description(desc_ref) {
        diagnostics.push(SkillDiagnostic::warning(
            SkillDiagnosticCode::InvalidMetadata,
            err,
            file_path,
        ));
    }

    // Determine name (frontmatter name OR parent dir name)
    let name = fm.name.as_deref().unwrap_or(&parent_dir_name).to_string();
    for err in validate_name(&name, &parent_dir_name) {
        diagnostics.push(SkillDiagnostic::warning(
            SkillDiagnosticCode::InvalidMetadata,
            err,
            file_path,
        ));
    }

    // Skip skill if no description (matches "no description → skip" rule)
    let description = match fm.description.as_deref() {
        None | Some("") => return (None, diagnostics),
        Some(d) if d.trim().is_empty() => return (None, diagnostics),
        Some(d) => d.to_string(),
    };

    let skill = Skill {
        name,
        description,
        content: body,
        file_path: file_path.to_string(),
        disable_model_invocation: fm.disable_model_invocation,
    };
    (Some(skill), diagnostics)
}

// ---------------------------------------------------------------------------
// Directory traversal (internal recursive)
// ---------------------------------------------------------------------------

/// Internal recursive traversal. Ports `loadSkillsFromDirInternal`.
///
/// - `include_root_files`: true only for the top-level call (loads direct `.md`
///   files at the root). Subdirectory recursion passes `false`.
/// - `ignore_matcher`: a mutable reference to the shared ignore state.
/// - `root_dir`: the original top-level directory (for relative-path computation).
async fn load_skills_from_dir_internal(
    env: &Arc<dyn ExecutionEnv>,
    dir: &str,
    include_root_files: bool,
    ignore_matcher: &mut IgnoreMatcher,
    root_dir: &str,
) -> (Vec<Skill>, Vec<SkillDiagnostic>) {
    let mut skills = Vec::new();
    let mut diagnostics = Vec::new();

    let dir_info = match env.file_info(dir).await {
        Err(e) => {
            if e.code != FileErrorCode::NotFound {
                diagnostics.push(SkillDiagnostic::warning(
                    SkillDiagnosticCode::FileInfoFailed,
                    e.to_string(),
                    dir,
                ));
            }
            return (skills, diagnostics);
        }
        Ok(mut fi) => {
            fi.path = normalize_path(&fi.path);
            fi
        }
    };
    if resolve_kind(env, &dir_info, &mut diagnostics).await != Some(FileKind::Directory) {
        return (skills, diagnostics);
    }

    add_ignore_rules(env, ignore_matcher, dir, root_dir, &mut diagnostics).await;

    let entries = match env.list_dir(dir, None).await {
        Err(e) => {
            diagnostics.push(SkillDiagnostic::warning(
                SkillDiagnosticCode::ListFailed,
                e.to_string(),
                dir,
            ));
            return (skills, diagnostics);
        }
        Ok(e) => e
            .into_iter()
            .map(|mut fi| {
                fi.path = normalize_path(&fi.path);
                fi
            })
            .collect::<Vec<_>>(),
    };

    // SKILL.md-first short-circuit: if a SKILL.md exists in this directory, load
    // only it and stop descending. Port of skills.ts:137–149.
    for entry in &entries {
        if entry.name != "SKILL.md" {
            continue;
        }
        let full_path = entry.path.clone();
        let kind = resolve_kind(env, entry, &mut diagnostics).await;
        if kind != Some(FileKind::File) {
            continue;
        }
        let rel_path = relative_env_path(root_dir, &full_path);
        if ignore_matcher.ignores(&rel_path) {
            continue;
        }
        let (skill, diags) = load_skill_from_file(env, &full_path).await;
        if let Some(s) = skill {
            skills.push(s);
        }
        diagnostics.extend(diags);
        return (skills, diagnostics); // short-circuit
    }

    // Sort entries (matches skills.ts `entries.sort((a, b) => a.name.localeCompare(b.name))`)
    let mut sorted_entries = entries;
    sorted_entries.sort_by(|a, b| a.name.cmp(&b.name));

    for entry in sorted_entries {
        // Skip dotfiles and node_modules
        if entry.name.starts_with('.') || entry.name == "node_modules" {
            continue;
        }
        let full_path = entry.path.clone();
        let kind = resolve_kind(env, &entry, &mut diagnostics).await;
        let kind = match kind {
            None => continue,
            Some(k) => k,
        };

        let rel_path = relative_env_path(root_dir, &full_path);
        let ignore_path = if kind == FileKind::Directory {
            format!("{}/", rel_path)
        } else {
            rel_path
        };
        if ignore_matcher.ignores(&ignore_path) {
            continue;
        }

        if kind == FileKind::Directory {
            let (sub_skills, sub_diags) = Box::pin(load_skills_from_dir_internal(
                env,
                &full_path,
                false,
                ignore_matcher,
                root_dir,
            ))
            .await;
            skills.extend(sub_skills);
            diagnostics.extend(sub_diags);
            continue;
        }

        // kind == File
        if !include_root_files || !entry.name.ends_with(".md") {
            continue;
        }
        let (skill, diags) = load_skill_from_file(env, &full_path).await;
        if let Some(s) = skill {
            skills.push(s);
        }
        diagnostics.extend(diags);
    }

    (skills, diagnostics)
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// Load skills from one or more directories. Ports `loadSkills`.
pub async fn load_skills(
    env: Arc<dyn ExecutionEnv>,
    dirs: &[String],
) -> (Vec<Skill>, Vec<SkillDiagnostic>) {
    let mut skills = Vec::new();
    let mut diagnostics = Vec::new();

    for dir in dirs {
        let root_info = match env.file_info(dir).await {
            Err(e) => {
                if e.code != FileErrorCode::NotFound {
                    diagnostics.push(SkillDiagnostic::warning(
                        SkillDiagnosticCode::FileInfoFailed,
                        e.to_string(),
                        dir.as_str(),
                    ));
                }
                continue;
            }
            Ok(fi) => fi,
        };

        let mut tmp_diags = Vec::new();
        let kind = resolve_kind(&env, &root_info, &mut tmp_diags).await;
        diagnostics.extend(tmp_diags);
        if kind != Some(FileKind::Directory) {
            continue;
        }

        let mut ignore_matcher = IgnoreMatcher::new();
        let (dir_skills, dir_diags) =
            load_skills_from_dir_internal(&env, dir, true, &mut ignore_matcher, dir).await;
        skills.extend(dir_skills);
        diagnostics.extend(dir_diags);
    }

    (skills, diagnostics)
}

/// Format a skill invocation prompt. Ports `formatSkillInvocation`.
///
/// `<skill name="…" location="…">\nReferences are relative to …\n\n{content}\n</skill>`
/// optionally followed by `\n\n{additional_instructions}`.
pub fn format_skill_invocation(skill: &Skill, additional_instructions: Option<&str>) -> String {
    let skill_dir = dirname_env_path(&skill.file_path);
    let skill_block = format!(
        "<skill name=\"{}\" location=\"{}\">\nReferences are relative to {}.\n\n{}\n</skill>",
        skill.name, skill.file_path, skill_dir, skill.content
    );
    match additional_instructions {
        Some(extra) if !extra.is_empty() => format!("{}\n\n{}", skill_block, extra),
        _ => skill_block,
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::harness::env::LocalExecutionEnv;
    use std::fs;
    use tempfile::TempDir;

    fn local_env() -> Arc<dyn ExecutionEnv> {
        Arc::new(LocalExecutionEnv::new("/"))
    }

    /// Convert a Windows absolute path to forward-slash form for the env path API.
    fn to_fwd(path: &std::path::Path) -> String {
        path.to_string_lossy().replace('\\', "/")
    }

    // ── parse_frontmatter ────────────────────────────────────────────────────

    #[test]
    fn frontmatter_no_fence_returns_full_body() {
        let (fm, body) = parse_frontmatter("hello world").unwrap();
        assert!(fm.is_mapping());
        assert_eq!(body, "hello world");
    }

    #[test]
    fn frontmatter_with_fence_parses_yaml() {
        let content = "---\nname: foo\ndescription: A skill\n---\nBody text";
        let (fm, body) = parse_frontmatter(content).unwrap();
        assert_eq!(fm["name"].as_str(), Some("foo"));
        assert_eq!(body, "Body text");
    }

    #[test]
    fn frontmatter_unterminated_fence_returns_full_body() {
        let content = "---\nname: foo\n";
        let (fm, body) = parse_frontmatter(content).unwrap();
        assert!(fm.is_mapping());
        assert_eq!(body, content); // no end fence → whole content
    }

    #[test]
    fn frontmatter_crlf_normalized() {
        let content = "---\r\nname: bar\r\n---\r\nBody";
        let (fm, body) = parse_frontmatter(content).unwrap();
        assert_eq!(fm["name"].as_str(), Some("bar"));
        assert_eq!(body, "Body");
    }

    // ── validate_name ────────────────────────────────────────────────────────

    #[test]
    fn validate_name_valid() {
        assert!(validate_name("my-skill", "my-skill").is_empty());
    }

    #[test]
    fn validate_name_mismatch() {
        let errs = validate_name("foo", "bar");
        assert!(errs.iter().any(|e| e.contains("does not match")));
    }

    #[test]
    fn validate_name_invalid_chars() {
        let errs = validate_name("My_Skill", "My_Skill");
        assert!(errs.iter().any(|e| e.contains("invalid characters")));
    }

    #[test]
    fn validate_name_starts_with_hyphen() {
        let errs = validate_name("-skill", "-skill");
        assert!(errs.iter().any(|e| e.contains("start or end")));
    }

    #[test]
    fn validate_name_consecutive_hyphens() {
        let errs = validate_name("a--b", "a--b");
        assert!(errs.iter().any(|e| e.contains("consecutive")));
    }

    #[test]
    fn validate_name_too_long() {
        let long = "a".repeat(MAX_NAME_LENGTH + 1);
        let errs = validate_name(&long, &long);
        assert!(errs.iter().any(|e| e.contains("exceeds")));
    }

    // ── validate_description ─────────────────────────────────────────────────

    #[test]
    fn validate_description_empty() {
        assert!(!validate_description(None).is_empty());
        assert!(!validate_description(Some("")).is_empty());
        assert!(!validate_description(Some("   ")).is_empty());
    }

    #[test]
    fn validate_description_too_long() {
        let long = "x".repeat(MAX_DESCRIPTION_LENGTH + 1);
        assert!(!validate_description(Some(&long)).is_empty());
    }

    #[test]
    fn validate_description_valid() {
        assert!(validate_description(Some("A good description")).is_empty());
    }

    // ── format_skill_invocation ──────────────────────────────────────────────

    #[test]
    fn format_skill_invocation_no_additional() {
        let skill = Skill {
            name: "my-skill".to_string(),
            description: "Does things".to_string(),
            content: "Do something cool.".to_string(),
            file_path: "/skills/my-skill/SKILL.md".to_string(),
            disable_model_invocation: false,
        };
        let out = format_skill_invocation(&skill, None);
        assert!(out.contains("<skill name=\"my-skill\" location=\"/skills/my-skill/SKILL.md\">"));
        assert!(out.contains("References are relative to /skills/my-skill."));
        assert!(out.contains("Do something cool."));
        assert!(out.ends_with("</skill>"));
    }

    #[test]
    fn format_skill_invocation_with_additional() {
        let skill = Skill {
            name: "foo".to_string(),
            description: "bar".to_string(),
            content: "Content.".to_string(),
            file_path: "/a/foo/SKILL.md".to_string(),
            disable_model_invocation: false,
        };
        let out = format_skill_invocation(&skill, Some("Extra instructions."));
        assert!(out.contains("</skill>\n\nExtra instructions."));
    }

    // ── load_skills (temp dir integration) ──────────────────────────────────

    #[tokio::test]
    async fn load_skills_valid_skill_md() {
        let tmp = TempDir::new().unwrap();
        let skill_dir = tmp.path().join("foo");
        fs::create_dir_all(&skill_dir).unwrap();
        fs::write(
            skill_dir.join("SKILL.md"),
            "---\ndescription: Does foo things\n---\nFoo skill body.",
        )
        .unwrap();

        let env = local_env();
        let dirs = vec![to_fwd(tmp.path())];
        let (skills, diagnostics) = load_skills(env, &dirs).await;
        assert_eq!(skills.len(), 1, "diagnostics: {:?}", diagnostics);
        assert_eq!(skills[0].name, "foo");
        assert_eq!(skills[0].description, "Does foo things");
        assert_eq!(skills[0].content, "Foo skill body.");
        assert!(
            diagnostics.is_empty(),
            "unexpected diagnostics: {:?}",
            diagnostics
        );
    }

    #[tokio::test]
    async fn load_skills_missing_description_skipped() {
        let tmp = TempDir::new().unwrap();
        let skill_dir = tmp.path().join("nodesc");
        fs::create_dir_all(&skill_dir).unwrap();
        fs::write(
            skill_dir.join("SKILL.md"),
            "# No frontmatter here\nJust content.",
        )
        .unwrap();

        let env = local_env();
        let dirs = vec![to_fwd(tmp.path())];
        let (skills, diagnostics) = load_skills(env, &dirs).await;
        assert!(skills.is_empty());
        // Should have a diagnostic for missing description
        assert!(diagnostics
            .iter()
            .any(|d| d.code == SkillDiagnosticCode::InvalidMetadata));
    }

    #[tokio::test]
    async fn load_skills_gitignore_excludes_skill() {
        let tmp = TempDir::new().unwrap();
        let skill_dir = tmp.path().join("secret");
        fs::create_dir_all(&skill_dir).unwrap();
        fs::write(
            skill_dir.join("SKILL.md"),
            "---\ndescription: Secret skill\n---\nSecret.",
        )
        .unwrap();
        // Write a .gitignore in the root that ignores `secret/`
        fs::write(tmp.path().join(".gitignore"), "secret/\n").unwrap();

        let env = local_env();
        let dirs = vec![to_fwd(tmp.path())];
        let (skills, diagnostics) = load_skills(env, &dirs).await;
        assert!(
            skills.is_empty(),
            "skill should be ignored; diagnostics: {:?}",
            diagnostics
        );
    }

    #[tokio::test]
    async fn load_skills_dot_ignore_excludes_skill() {
        let tmp = TempDir::new().unwrap();
        let skill_dir = tmp.path().join("secret");
        fs::create_dir_all(&skill_dir).unwrap();
        fs::write(
            skill_dir.join("SKILL.md"),
            "---\ndescription: Secret skill\n---\nSecret.",
        )
        .unwrap();
        // `.ignore` (not `.gitignore`) ignores `secret/`
        fs::write(tmp.path().join(".ignore"), "secret/\n").unwrap();

        let env = local_env();
        let dirs = vec![to_fwd(tmp.path())];
        let (skills, diagnostics) = load_skills(env, &dirs).await;
        assert!(
            skills.is_empty(),
            "skill should be ignored by .ignore; diagnostics: {:?}",
            diagnostics
        );
    }

    #[tokio::test]
    async fn load_skills_fdignore_excludes_skill() {
        let tmp = TempDir::new().unwrap();
        let skill_dir = tmp.path().join("secret");
        fs::create_dir_all(&skill_dir).unwrap();
        fs::write(
            skill_dir.join("SKILL.md"),
            "---\ndescription: Secret skill\n---\nSecret.",
        )
        .unwrap();
        // `.fdignore` (not `.gitignore`) ignores `secret/`
        fs::write(tmp.path().join(".fdignore"), "secret/\n").unwrap();

        let env = local_env();
        let dirs = vec![to_fwd(tmp.path())];
        let (skills, diagnostics) = load_skills(env, &dirs).await;
        assert!(
            skills.is_empty(),
            "skill should be ignored by .fdignore; diagnostics: {:?}",
            diagnostics
        );
    }

    #[tokio::test]
    async fn load_skills_root_md_loads_but_subdir_md_does_not() {
        // Locks the `include_root_files=true` rule: a root-level `.md` file (no
        // SKILL.md at the root) loads as a skill, but a `.md` file inside a
        // subdirectory that lacks a SKILL.md is NOT loaded (only SKILL.md or
        // recursion applies there).
        let tmp = TempDir::new().unwrap();
        let root_name = tmp
            .path()
            .file_name()
            .unwrap()
            .to_string_lossy()
            .to_string();

        // Root-level .md — name must match the parent dir (the temp root) to load
        // cleanly. The skill's parent dir is the temp root, so name == root_name.
        fs::write(
            tmp.path().join("rootskill.md"),
            format!(
                "---\nname: {}\ndescription: A root-level skill\n---\nRoot body.",
                root_name
            ),
        )
        .unwrap();

        // A subdirectory WITHOUT a SKILL.md, containing a plain .md file.
        let sub = tmp.path().join("sub");
        fs::create_dir_all(&sub).unwrap();
        fs::write(
            sub.join("note.md"),
            "---\nname: note\ndescription: A subdir note\n---\nNote body.",
        )
        .unwrap();

        let env = local_env();
        let dirs = vec![to_fwd(tmp.path())];
        let (skills, diagnostics) = load_skills(env, &dirs).await;

        // The root-level .md is loaded as a skill...
        assert_eq!(
            skills.len(),
            1,
            "exactly the root-level .md should load; diagnostics: {:?}",
            diagnostics
        );
        assert_eq!(skills[0].name, root_name);
        assert_eq!(skills[0].content, "Root body.");
        // ...and the subdir `.md` (no SKILL.md, non-root) is NOT loaded.
        assert!(
            !skills.iter().any(|s| s.content == "Note body."),
            "subdir .md without SKILL.md must NOT load as a skill"
        );
    }

    #[tokio::test]
    async fn load_skills_missing_dir_skipped() {
        let env = local_env();
        let dirs = vec!["/no/such/directory/exists/anywhere".to_string()];
        let (skills, diagnostics) = load_skills(env, &dirs).await;
        assert!(skills.is_empty());
        assert!(diagnostics.is_empty()); // missing dir is silently skipped
    }

    #[tokio::test]
    async fn load_skills_skill_md_short_circuits_subdirs() {
        let tmp = TempDir::new().unwrap();
        let skill_dir = tmp.path().join("myskill");
        fs::create_dir_all(&skill_dir).unwrap();
        fs::write(
            skill_dir.join("SKILL.md"),
            "---\ndescription: My skill\n---\nContent.",
        )
        .unwrap();
        // Also place a .md at the root — should NOT be loaded because SKILL.md short-circuits
        let sub = skill_dir.join("sub");
        fs::create_dir_all(&sub).unwrap();
        fs::write(
            sub.join("SKILL.md"),
            "---\ndescription: Sub skill\n---\nSub content.",
        )
        .unwrap();

        let env = local_env();
        let dirs = vec![to_fwd(tmp.path())];
        let (skills, _) = load_skills(env, &dirs).await;
        // myskill/SKILL.md is found first → short-circuit → no sub loaded
        assert_eq!(skills.len(), 1);
        assert_eq!(skills[0].name, "myskill");
    }

    #[tokio::test]
    async fn load_skills_invalid_name_produces_diagnostic() {
        let tmp = TempDir::new().unwrap();
        let skill_dir = tmp.path().join("Bad_Name");
        fs::create_dir_all(&skill_dir).unwrap();
        fs::write(
            skill_dir.join("SKILL.md"),
            "---\ndescription: Has an invalid name\n---\nContent.",
        )
        .unwrap();

        let env = local_env();
        let dirs = vec![to_fwd(tmp.path())];
        let (skills, diagnostics) = load_skills(env, &dirs).await;
        // Skill is still loaded (name validation emits warnings, doesn't suppress the skill)
        // But description was valid, so it IS loaded
        assert_eq!(skills.len(), 1, "skill should load despite name warnings");
        assert!(
            diagnostics
                .iter()
                .any(|d| d.code == SkillDiagnosticCode::InvalidMetadata),
            "expected name-validation diagnostic; got: {:?}",
            diagnostics
        );
    }

    // ── prefix_ignore_pattern ────────────────────────────────────────────────

    #[test]
    fn prefix_ignore_pattern_blank_returns_none() {
        assert_eq!(prefix_ignore_pattern("", ""), None);
        assert_eq!(prefix_ignore_pattern("   ", ""), None);
    }

    #[test]
    fn prefix_ignore_pattern_comment_returns_none() {
        assert_eq!(prefix_ignore_pattern("# comment", ""), None);
    }

    #[test]
    fn prefix_ignore_pattern_with_prefix() {
        let result = prefix_ignore_pattern("secret/", "sub/");
        assert_eq!(result, Some("sub/secret/".to_string()));
    }

    #[test]
    fn prefix_ignore_pattern_negated() {
        let result = prefix_ignore_pattern("!keep/", "sub/");
        assert_eq!(result, Some("!sub/keep/".to_string()));
    }

    #[test]
    fn prefix_ignore_pattern_leading_slash_stripped() {
        let result = prefix_ignore_pattern("/secret", "");
        assert_eq!(result, Some("secret".to_string()));
    }
}
