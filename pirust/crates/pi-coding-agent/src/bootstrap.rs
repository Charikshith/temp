//! Bootstrap: resolve provider, build LocalExecutionEnv, build AgentHarness.

use std::sync::Arc;

use pi_agent::{
    AgentHarness, AgentHarnessOptions, LocalExecutionEnv, MemorySessionCreateOptions,
    MemorySessionRepo, SessionRepo,
};
use pi_ai::{FauxProvider, LlmProvider, Model};

use crate::args::Args;
use crate::config_file::PiConfig;
use crate::tools::build_tools;

/// The harness type alias used throughout the binary.
pub type HarnessType = AgentHarness<Arc<pi_agent::MemorySessionStorage>>;

const SYSTEM_PROMPT: &str = "\
You are pi, an AI coding agent. \
You can read, write, and edit files, run bash commands, \
search for files and patterns, and list directories. \
Be precise and helpful. \
When performing file operations, prefer relative paths unless absolute paths are needed.";

/// Resolve the model from args + env + config file. Returns the Model to use.
fn resolve_model(args: &Args, cfg: &PiConfig) -> Model {
    let model_id = args
        .model
        .clone()
        // Precedence: --model flag > PI_MODEL env > config file > key-based default.
        .or_else(|| std::env::var("PI_MODEL").ok().filter(|s| !s.is_empty()))
        .or_else(|| cfg.model.clone())
        .unwrap_or_else(|| {
            if std::env::var("ANTHROPIC_API_KEY").is_ok() {
                "claude-3-5-sonnet-20241022".to_string()
            } else if std::env::var("OPENAI_API_KEY").is_ok() {
                "gpt-4o".to_string()
            } else {
                "claude-3-5-sonnet-20241022".to_string()
            }
        });

    // A custom base URL (flag, OPENAI_BASE_URL, or config file) means an
    // OpenAI-compatible endpoint (Groq, etc.), so force the OpenAI provider
    // regardless of model name.
    let has_openai_base = args.base_url.is_some()
        || std::env::var("OPENAI_BASE_URL").is_ok()
        || cfg.base_url.is_some();
    let provider = if args.faux {
        "faux"
    } else if has_openai_base
        || model_id.starts_with("gpt-")
        || model_id.starts_with("o1")
        || model_id.starts_with("o3")
    {
        "openai"
    } else {
        "anthropic"
    };

    Model {
        id: model_id,
        provider: provider.to_string(),
        context_window: 200_000,
        max_tokens: 8192,
        supports_thinking: false,
        supports_images: false,
    }
}

/// Build an LlmProvider from args + env + config file.
fn resolve_provider(args: &Args, model: &Model, cfg: &PiConfig) -> Arc<dyn LlmProvider> {
    if args.faux {
        return Arc::new(FauxProvider::new());
    }

    if model.provider == "openai" {
        let key = std::env::var("OPENAI_API_KEY")
            .ok()
            .filter(|s| !s.is_empty())
            .or_else(|| cfg.api_key.clone())
            .unwrap_or_default();
        let base = args
            .base_url
            .clone()
            .or_else(|| std::env::var("OPENAI_BASE_URL").ok())
            .or_else(|| cfg.base_url.clone());
        if let Some(base) = base {
            // Provider appends "/v1/chat/completions"; strip a trailing "/v1" so a
            // pasted "https://api.groq.com/openai/v1" resolves correctly.
            let base = base.trim_end_matches('/');
            let base = base.strip_suffix("/v1").unwrap_or(base);
            Arc::new(pi_ai_providers::OpenAiProvider::with_base_url(
                key,
                base.to_string(),
            ))
        } else {
            Arc::new(pi_ai_providers::OpenAiProvider::new(key))
        }
    } else {
        let key = std::env::var("ANTHROPIC_API_KEY")
            .ok()
            .filter(|s| !s.is_empty())
            .or_else(|| cfg.anthropic_api_key.clone())
            .unwrap_or_default();
        Arc::new(pi_ai_providers::AnthropicProvider::new(key))
    }
}

/// Build the AgentHarness, wiring up provider + tools + session.
pub async fn build_harness(args: &Args) -> Result<HarnessType, String> {
    let cwd = args.cwd.clone().unwrap_or_else(|| {
        std::env::current_dir()
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_else(|_| ".".to_string())
    });

    let cfg = PiConfig::load();
    let model = resolve_model(args, &cfg);
    let provider = resolve_provider(args, &model, &cfg);
    let env: Arc<dyn pi_agent::ExecutionEnv> = Arc::new(LocalExecutionEnv::new(&cwd));

    let tools = build_tools(cwd.clone());

    let repo = MemorySessionRepo::new();
    let session = repo
        .create(MemorySessionCreateOptions::default())
        .await
        .map_err(|e| format!("Failed to create session: {}", e))?;

    let mut opts = AgentHarnessOptions::new(env, session, provider, model);
    opts.system_prompt = Some(SYSTEM_PROMPT.to_string());
    opts.tools = tools;

    AgentHarness::new(opts).map_err(|e| format!("Failed to create harness: {}", e))
}
