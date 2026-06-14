//! Optional config file so the CLI works without depending on terminal env vars.
//!
//! Read from `~/.pi/config` (Windows: `%USERPROFILE%\.pi\config`). Format is simple
//! `key = value` lines; `#` comments and blank lines ignored. Recognized keys:
//!
//! ```text
//! base_url          = https://api.groq.com/openai/v1
//! model             = openai/gpt-oss-120b
//! api_key           = sk-...            # OpenAI-compatible key
//! anthropic_api_key = sk-ant-...
//! ```
//!
//! Precedence everywhere is: CLI flag > environment variable > config file > default.

use std::collections::HashMap;
use std::path::PathBuf;

/// Values loaded from `~/.pi/config` (all optional).
#[derive(Debug, Default, Clone)]
pub struct PiConfig {
    pub base_url: Option<String>,
    pub model: Option<String>,
    pub api_key: Option<String>,
    pub anthropic_api_key: Option<String>,
}

impl PiConfig {
    /// Load the config file, returning defaults (all `None`) if it is missing or unreadable.
    pub fn load() -> Self {
        match config_path().and_then(|p| std::fs::read_to_string(p).ok()) {
            Some(content) => Self::parse(&content),
            None => Self::default(),
        }
    }

    /// Parse the `key = value` config text.
    pub fn parse(content: &str) -> Self {
        let mut map: HashMap<String, String> = HashMap::new();
        for line in content.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            if let Some((k, v)) = line.split_once('=') {
                let key = k.trim().to_ascii_lowercase();
                let val = v.trim().trim_matches(['"', '\'']).to_string();
                if !val.is_empty() {
                    map.insert(key, val);
                }
            }
        }
        PiConfig {
            base_url: map
                .remove("base_url")
                .or_else(|| map.remove("openai_base_url")),
            model: map.remove("model").or_else(|| map.remove("pi_model")),
            api_key: map
                .remove("api_key")
                .or_else(|| map.remove("openai_api_key")),
            anthropic_api_key: map.remove("anthropic_api_key"),
        }
    }
}

/// `~/.pi/config` — `%USERPROFILE%\.pi\config` on Windows, `$HOME/.pi/config` elsewhere.
fn config_path() -> Option<PathBuf> {
    let home = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME"))?;
    Some(PathBuf::from(home).join(".pi").join("config"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_keys_comments_and_quotes() {
        let cfg = PiConfig::parse(
            "# groq\nbase_url = https://api.groq.com/openai/v1\n\nmodel=\"openai/gpt-oss-120b\"\napi_key = 'secret'\n",
        );
        assert_eq!(
            cfg.base_url.as_deref(),
            Some("https://api.groq.com/openai/v1")
        );
        assert_eq!(cfg.model.as_deref(), Some("openai/gpt-oss-120b"));
        assert_eq!(cfg.api_key.as_deref(), Some("secret"));
        assert!(cfg.anthropic_api_key.is_none());
    }

    #[test]
    fn empty_values_and_aliases_ignored_or_mapped() {
        let cfg = PiConfig::parse("OPENAI_BASE_URL = https://x\nPI_MODEL = m\napi_key =\n");
        assert_eq!(cfg.base_url.as_deref(), Some("https://x"));
        assert_eq!(cfg.model.as_deref(), Some("m"));
        assert!(cfg.api_key.is_none(), "empty value must be ignored");
    }

    #[test]
    fn blank_config_is_all_none() {
        let cfg = PiConfig::parse("# nothing here\n\n");
        assert!(cfg.base_url.is_none());
        assert!(cfg.model.is_none());
        assert!(cfg.api_key.is_none());
        assert!(cfg.anthropic_api_key.is_none());
    }
}
