# pirust

A faithful Rust port of [pi-agent-core](https://github.com/earendil-works/pi) — a durable, tool-using LLM agent runtime with a terminal UI.

## Prerequisites

- [Rust stable toolchain](https://rustup.rs/) (pinned via `rust-toolchain.toml`)

```sh
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
```

Verify:

```sh
rustc --version   # should print stable
```

## Build

```sh
cd pirust
cargo build --release
```

The binary is at `target/release/pi-coding-agent`.

## Configuration

Precedence: **CLI flag > environment variable > config file > default**

### Environment variables

| Variable | Description |
|---|---|
| `ANTHROPIC_API_KEY` | API key for Anthropic (Claude models) |
| `OPENAI_API_KEY` | API key for OpenAI-compatible providers |

### Config file (optional)

Create `~/.pi/config` (Windows: `%USERPROFILE%\.pi\config`):

```ini
# Anthropic
anthropic_api_key = sk-ant-...

# OpenAI-compatible (e.g. Groq)
base_url = https://api.groq.com/openai/v1
api_key  = sk-...
model    = openai/gpt-oss-120b
```

`#` comments and blank lines are ignored. Values can optionally be quoted.

## Run

### Interactive TUI mode (default)

```sh
cargo run --release -p pi-coding-agent
```

Or after building:

```sh
./target/release/pi-coding-agent
```

### Print mode (single turn, then exit)

```sh
pi-coding-agent --print "Explain this codebase"
# or short form
pi-coding-agent -p "Explain this codebase"
```

## CLI flags

| Flag | Description |
|---|---|
| `--model <name>` | Model to use (e.g. `claude-sonnet-4-6`, `gpt-4o`) |
| `-p` / `--print <prompt>` | Run one turn non-interactively and exit |
| `--cwd <path>` | Working directory for file operations (default: current dir) |
| `--base-url <url>` | OpenAI-compatible base URL (e.g. `https://api.groq.com/openai`) |
| `--faux` | Use the in-memory mock provider (no API key needed, for testing) |

Flags also accept `=` syntax: `--model=claude-sonnet-4-6`.

## LLM providers

### Using a built-in provider

#### Anthropic (Claude)

Set your key and run — the default model is `claude-3-5-sonnet-20241022`:

```sh
export ANTHROPIC_API_KEY=sk-ant-...
pi-coding-agent
```

To pick a different Claude model:

```sh
pi-coding-agent --model claude-3-5-haiku-20241022
```

#### OpenAI

```sh
export OPENAI_API_KEY=sk-...
pi-coding-agent --model gpt-4o
```

The provider is inferred from the model name: any model starting with `gpt-` or `o1`/`o3` uses `OpenAiProvider`.

#### Any OpenAI-compatible API (Groq, Together, OpenRouter, local Ollama…)

Pass `--base-url` and the provider switches to `OpenAiProvider` regardless of the model name:

```sh
# Groq
pi-coding-agent \
  --base-url https://api.groq.com/openai \
  --model llama-3.1-70b-versatile \
  OPENAI_API_KEY=gsk_...

# Ollama (no key needed)
pi-coding-agent \
  --base-url http://localhost:11434/openai \
  --model llama3.2
```

A trailing `/v1` in the URL is stripped automatically; both `https://api.groq.com/openai` and `https://api.groq.com/openai/v1` work.

You can also set these permanently in `~/.pi/config`:

```ini
base_url = https://api.groq.com/openai/v1
api_key  = gsk_...
model    = llama-3.1-70b-versatile
```

### Provider selection logic (summary)

| Condition | Provider used |
|---|---|
| `--faux` flag | `FauxProvider` (mock, no network) |
| `--base-url` set, or `OPENAI_BASE_URL` set, or `base_url` in config | `OpenAiProvider` with that base URL |
| Model starts with `gpt-`, `o1`, or `o3` | `OpenAiProvider` at `api.openai.com` |
| Anything else | `AnthropicProvider` at `api.anthropic.com` |

### Adding a new provider

All providers implement one trait in `pi-ai`:

```rust
#[async_trait]
pub trait LlmProvider: Send + Sync {
    async fn stream(&self, request: StreamRequest) -> EventStream;
}
```

`EventStream` is a `Pin<Box<dyn Stream<Item = AssistantMessageEvent> + Send>>`. The events you must send are:

| Event | When to send |
|---|---|
| `AssistantMessageEvent::Start` | Once, before any content |
| `TextStart { index }` | When a new text block begins |
| `TextDelta { index, delta }` | For each text fragment |
| `TextEnd { index }` | When the text block finishes |
| `ToolCallStart { index, id, name }` | When a tool call begins |
| `ToolCallDelta { index, args_delta }` | For each JSON fragment of the arguments |
| `ToolCallEnd { index }` | When the tool call finishes |
| `Done { message }` | Terminal — carries the final `AssistantMessage` |
| `Error { message }` | Terminal — on any failure |

**Step 1 — Add a file in `crates/pi-ai-providers/src/`**, e.g. `my_provider.rs`:

```rust
use async_trait::async_trait;
use futures::StreamExt;
use pi_ai::{
    AssistantMessage, AssistantMessageEvent, Content, EventStream,
    LlmProvider, StopReason, StreamRequest, Usage,
};
use tokio::sync::mpsc;

pub struct MyProvider {
    pub api_key: String,
}

#[async_trait]
impl LlmProvider for MyProvider {
    async fn stream(&self, request: StreamRequest) -> EventStream {
        let (tx, rx) = mpsc::unbounded_channel::<AssistantMessageEvent>();
        let api_key = self.api_key.clone();

        tokio::spawn(async move {
            if let Err(msg) = run_my_stream(api_key, request, &tx).await {
                let _ = tx.send(AssistantMessageEvent::Error { message: msg });
            }
        });

        Box::pin(tokio_stream::wrappers::UnboundedReceiverStream::new(rx))
    }
}

async fn run_my_stream(
    api_key: String,
    request: StreamRequest,
    tx: &mpsc::UnboundedSender<AssistantMessageEvent>,
) -> Result<(), String> {
    // 1. Build the request body for your API
    // 2. POST it with reqwest, check the HTTP status
    // 3. Parse the SSE stream, send AssistantMessageEvents through tx
    // 4. Send Done { message } at the end

    let _ = tx.send(AssistantMessageEvent::Start);

    // ... your SSE parsing loop ...

    let message = AssistantMessage {
        content: vec![],      // fill from your accumulated blocks
        model: None,
        provider: Some("my_provider".into()),
        usage: Usage::default(),
        stop_reason: Some(StopReason::EndTurn),
        timestamp: None,
    };
    let _ = tx.send(AssistantMessageEvent::Done { message });
    Ok(())
}
```

**Step 2 — Export it** from `crates/pi-ai-providers/src/lib.rs`:

```rust
pub mod my_provider;
pub use my_provider::MyProvider;
```

**Step 3 — Wire it into `crates/pi-coding-agent/src/bootstrap.rs`** inside `resolve_provider`:

```rust
if model.provider == "my_provider" {
    return Arc::new(pi_ai_providers::MyProvider { api_key: "...".into() });
}
```

And update `resolve_model` to set `provider: "my_provider".to_string()` when your model name is detected.

Look at [crates/pi-ai-providers/src/anthropic.rs](crates/pi-ai-providers/src/anthropic.rs) and [crates/pi-ai-providers/src/openai.rs](crates/pi-ai-providers/src/openai.rs) for complete, tested examples of the SSE parsing pattern.

## Tests

```sh
cargo test
```

All tests run against the built-in faux provider — no API key or network required.

## Lint & format

```sh
cargo fmt --check
cargo clippy -- -D warnings
```

## Workspace structure

```
pirust/
├── crates/
│   ├── pi-ai/              # LLM contract: types, LlmProvider trait, FauxProvider mock
│   ├── pi-ai-providers/    # Real providers: AnthropicProvider, OpenAiProvider
│   ├── pi-agent/           # Agent loop, actor, durable harness, session, compaction, skills
│   ├── pi-tui/             # Terminal UI components
│   └── pi-coding-agent/    # CLI binary (wires everything together)
└── docs/
    ├── specs/              # Architecture design doc
    └── plans/              # Per-phase implementation plans
```

Dependency direction: `pi-coding-agent` → `pi-agent` + `pi-tui` + `pi-ai-providers` → `pi-ai`
