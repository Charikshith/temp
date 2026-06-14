//! Argument parsing for the pi CLI.

/// Parsed CLI arguments for pi-coding-agent.
#[derive(Debug, Clone)]
pub struct Args {
    /// Model to use (e.g. "claude-3-5-sonnet-20241022", "gpt-4o")
    pub model: Option<String>,
    /// Prompt for print mode (runs one turn and exits)
    pub print: Option<String>,
    /// Use the faux (scripted mock) provider instead of a real one
    pub faux: bool,
    /// Working directory for file operations (default: current directory)
    pub cwd: Option<String>,
    /// Custom OpenAI-compatible base URL (e.g. Groq: "https://api.groq.com/openai").
    /// When set, the OpenAI-compatible provider is used regardless of the model name.
    /// A trailing "/v1" is stripped automatically (the provider appends "/v1/chat/completions").
    pub base_url: Option<String>,
}

impl Args {
    /// Parse CLI arguments from std::env::args().
    pub fn parse() -> Self {
        let raw: Vec<String> = std::env::args().skip(1).collect();
        Self::parse_from(&raw)
    }

    /// Parse from a slice of strings (useful for testing).
    pub fn parse_from(args: &[String]) -> Self {
        let mut result = Args {
            model: None,
            print: None,
            faux: false,
            cwd: None,
            base_url: None,
        };

        let mut i = 0;
        while i < args.len() {
            match args[i].as_str() {
                "--model" => {
                    i += 1;
                    if i < args.len() {
                        result.model = Some(args[i].clone());
                    }
                }
                "-p" | "--print" => {
                    i += 1;
                    if i < args.len() {
                        result.print = Some(args[i].clone());
                    }
                }
                "--faux" => {
                    result.faux = true;
                }
                "--cwd" => {
                    i += 1;
                    if i < args.len() {
                        result.cwd = Some(args[i].clone());
                    }
                }
                "--base-url" => {
                    i += 1;
                    if i < args.len() {
                        result.base_url = Some(args[i].clone());
                    }
                }
                arg if arg.starts_with("--base-url=") => {
                    result.base_url = Some(arg["--base-url=".len()..].to_string());
                }
                arg if arg.starts_with("--model=") => {
                    result.model = Some(arg["--model=".len()..].to_string());
                }
                arg if arg.starts_with("--print=") => {
                    result.print = Some(arg["--print=".len()..].to_string());
                }
                arg if arg.starts_with("--cwd=") => {
                    result.cwd = Some(arg["--cwd=".len()..].to_string());
                }
                _ => {}
            }
            i += 1;
        }

        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(args: &[&str]) -> Args {
        let owned: Vec<String> = args.iter().map(|s| s.to_string()).collect();
        Args::parse_from(&owned)
    }

    #[test]
    fn parse_print_short() {
        let a = parse(&["-p", "hello world"]);
        assert_eq!(a.print, Some("hello world".to_string()));
        assert!(!a.faux);
    }

    #[test]
    fn parse_print_long() {
        let a = parse(&["--print", "my prompt"]);
        assert_eq!(a.print, Some("my prompt".to_string()));
    }

    #[test]
    fn parse_model() {
        let a = parse(&["--model", "claude-3-5-sonnet-20241022"]);
        assert_eq!(a.model, Some("claude-3-5-sonnet-20241022".to_string()));
    }

    #[test]
    fn parse_faux() {
        let a = parse(&["--faux"]);
        assert!(a.faux);
    }

    #[test]
    fn parse_cwd() {
        let a = parse(&["--cwd", "/tmp/myproject"]);
        assert_eq!(a.cwd, Some("/tmp/myproject".to_string()));
    }

    #[test]
    fn parse_model_eq_syntax() {
        let a = parse(&["--model=gpt-4o"]);
        assert_eq!(a.model, Some("gpt-4o".to_string()));
    }

    #[test]
    fn parse_all_flags() {
        let a = parse(&[
            "--faux",
            "--model",
            "claude-3-5-sonnet-20241022",
            "-p",
            "test",
        ]);
        assert!(a.faux);
        assert_eq!(a.model, Some("claude-3-5-sonnet-20241022".to_string()));
        assert_eq!(a.print, Some("test".to_string()));
    }

    #[test]
    fn defaults_are_none_and_false() {
        let a = parse(&[]);
        assert!(a.model.is_none());
        assert!(a.print.is_none());
        assert!(!a.faux);
        assert!(a.cwd.is_none());
        assert!(a.base_url.is_none());
    }

    #[test]
    fn parse_base_url_both_syntaxes() {
        let a = parse(&["--base-url", "https://api.groq.com/openai/v1"]);
        assert_eq!(
            a.base_url,
            Some("https://api.groq.com/openai/v1".to_string())
        );
        let b = parse(&["--base-url=https://api.groq.com/openai"]);
        assert_eq!(b.base_url, Some("https://api.groq.com/openai".to_string()));
    }
}
