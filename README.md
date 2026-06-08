# TONY

> A tool-using coding agent, built from scratch in eight small stages — from a plain chat call to a conversational CLI that reads, searches, edits files, and runs shell commands.

![TONY — your own coding agent, right in the terminal](docs/assets/tony-repl.png)

## What is this?

A from-scratch coding agent — a tiny cousin of Claude Code — built one capability at a time as a learning project. It streams responses from any **OpenAI-compatible** LLM, calls **tools** to explore and modify a codebase, **remembers** the conversation across turns, and **asks before** doing anything destructive.

The whole step-by-step journey is written up in **[docs/notes.md](docs/notes.md)** (a styled HTML version, `docs/notes.html`, is generated from it).

## Features

- **Six tools** — `read_file`, `read_directory`, `glob`, `grep`, `write_file`, `bash`
- **A real agent loop** — the model calls tools, sees the results, and keeps going until it has an answer
- **Interactive REPL** with persistent conversation memory and a `rich` + `pyfiglet` startup banner
- **Token streaming** — responses appear as they're generated
- **Human-in-the-loop safety** — confirms (with a diff) before overwriting a file, and before running any risky or unrecognized shell command
- Works with OpenAI, a local server (llama.cpp / Ollama), or any OpenAI-compatible endpoint

## The build, stage by stage

```mermaid
flowchart LR
    S1["1 · Chat"] --> S2["2 · Advertise tool"]
    S2 --> S3["3 · Execute + loop"]
    S3 --> S4["4 · Multi-tool explore"]
    S4 --> S5["5 · write_file + safety"]
    S5 --> S6["6 · bash"]
    S6 --> S7["7 · REPL"]
    S7 --> S8["8 · Modularize + CLI"]
    classDef done fill:#1f883d,stroke:#1a7f37,color:#fff;
    class S1,S2,S3,S4,S5,S6,S7,S8 done;
```

## Quick start

**1. Install** (with [uv](https://docs.astral.sh/uv/)):

```bash
uv sync
```

or with pip:

```bash
pip install openai python-dotenv rich pyfiglet
```

**2. Configure** — copy the sample env and fill it in (`.env` is git-ignored):

```bash
cp .env.sample .env
```

```env
OPENAI_API_KEY=your-key-here
OPENAI_BASE_URL=https://api.openai.com/v1   # or a local / 3rd-party endpoint
OPENAI_MODEL=gpt-4o                          # or kimi-k2.5, a local model, etc.
```

**3. Run** — `uv sync` installs a `tony` command:

```bash
tony                                          # interactive REPL (the banner above)
tony --prompt "read config.py and explain it" # single prompt, then exit
```

No install yet? `python main.py` works too. Want `tony` available in any terminal? `uv tool install .`. Quit the REPL with `/exit`, `/quit`, or `Ctrl+C`.

## How it works

```mermaid
flowchart TD
    U(["Your prompt"]) --> M["main.py · REPL"]
    M -->|"messages + tools"| L["llm_client · stream"]
    L <-->|HTTPS| API[("OpenAI-compatible endpoint")]
    L -->|"text / tool calls"| A["agent · agent_turn()"]
    A -->|"tool name + args"| T{"TOOLS"}
    T --> X["read · glob · grep · write · bash"]
    X -->|result| A
    A -->|"final answer"| U
```

One **turn** = stream the model → if it requested tools, run them and append the results → loop until it gives a final answer. The REPL keeps appending to a single `messages` list, so the agent remembers the whole conversation.

## Architecture

| Module | Responsibility |
|---|---|
| `config.py` | Loads `OPENAI_*` settings from `.env` into a `Config`. |
| `llm_client.py` | Async streaming client; reassembles fragmented tool calls into events. |
| `tools.py` | Tool executors, the `TOOLS` registry, the `TOOL_DEFINITIONS` schemas, and the shell safety lists. |
| `agent.py` | `SYSTEM_PROMPT` and `agent_turn()` — the tool loop. |
| `banner.py` | `show_banner()` — the neon `rich` + `pyfiglet` splash (themed Iron-Man gold & red). |
| `main.py` | CLI args, wire-up, and the REPL (~45 lines). |

## Tools & safety

| Tool | Does | Safety |
|---|---|---|
| `read_file`, `read_directory`, `glob`, `grep` | read-only exploration | runs freely |
| `write_file` | create / edit files | shows a diff and confirms before overwriting an existing file |
| `bash` | run shell commands | runs read-only commands freely; confirms before anything destructive or unrecognized |

> ⚠️ This is a learning project. The tools are **not sandboxed** — they can read, write, and run anywhere your user account can. Run it on code you trust, and read the confirmation prompts.

## Credits

Built as a learning exercise, inspired by **NANO CLAUDE** and the *"build your own Claude Code"* approach. See **[docs/notes.md](docs/notes.md)** for the full eight-stage build log.
