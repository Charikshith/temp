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
