"""Tool definitions (the JSON schemas the model sees) and their executors.

Adding a tool = write an executor, register it in TOOLS, and add a schema to
TOOL_DEFINITIONS. The agent loop in agent.py stays untouched.
"""

import difflib
import os
import re
import subprocess
from pathlib import Path

# Shell commands safe to run without confirmation. Anything whose first word
# isn't here — or that contains a DANGEROUS token — gets a y/n gate.
READ_ONLY = {
    "ls", "dir", "cat", "type", "echo", "pwd", "whoami", "head", "tail",
    "grep", "find", "findstr", "wc", "date", "where", "which", "python", "pip", "git",
}
DANGEROUS = ("rm", "del", "rmdir", "rd", "mv", "move", "format", "dd", ">",
             "shutdown", "reboot", "kill", "mkfs")


# --------------------------------------------------------------------------- #
# Executors — each takes the model's parsed args and returns a string result.
# --------------------------------------------------------------------------- #
def read_file(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read()
    except Exception as e:
        return f"Error reading {path}: {e}"


def read_directory(path="."):
    try:
        entries = sorted(os.listdir(path))
    except Exception as e:
        return f"Error listing {path}: {e}"
    lines = [f"{e}/" if os.path.isdir(os.path.join(path, e)) else e for e in entries]
    return f"{path} ({len(entries)} entries):\n" + "\n".join(lines)


def glob_files(pattern, path="."):
    matches = sorted(str(p) for p in Path(path).glob(pattern))
    if not matches:
        return f"No files match {pattern!r} in {path}"
    return f"{len(matches)} match(es) for {pattern!r}:\n" + "\n".join(matches)


def grep(pattern, directory="."):
    try:
        regex = re.compile(pattern)
    except re.error as e:
        return f"Invalid regex {pattern!r}: {e}"
    results = []
    for root, dirs, files in os.walk(directory):
        dirs[:] = [d for d in dirs
                   if not d.startswith(".") and d not in {"__pycache__", "node_modules", "venv", ".venv"}]
        for fn in files:
            fp = os.path.join(root, fn)
            try:
                with open(fp, encoding="utf-8", errors="replace") as f:
                    for i, line in enumerate(f, 1):
                        if regex.search(line):
                            results.append(f"{fp}:{i}: {line.rstrip()}")
                            if len(results) >= 100:
                                return "\n".join(results) + "\n[truncated at 100 matches]"
            except OSError:
                continue
    return "\n".join(results) if results else f"No matches for {pattern!r}"


def write_file(path, content):
    p = Path(path)
    if p.exists():  # existing file -> show a diff and confirm before overwriting
        try:
            old = p.read_text(encoding="utf-8", errors="replace")
        except Exception as e:
            return f"Error reading existing {path}: {e}"
        diff = "".join(difflib.unified_diff(
            old.splitlines(keepends=True),
            content.splitlines(keepends=True),
            fromfile=path, tofile=path,
        ))
        print(f"\n--- proposed changes to {path} ---")
        print(diff or "(no textual changes)")
        try:
            answer = input(f"Overwrite {path}? [y/n] ").strip().lower()
        except EOFError:
            return f"No confirmation available (non-interactive); skipped overwrite of {path}."
        if answer != "y":
            return f"User declined to overwrite {path}."
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    except Exception as e:
        return f"Error writing {path}: {e}"
    return f"Wrote {len(content)} characters to {path}."


def run_bash(command):
    cmd = command.strip()
    first = cmd.split()[0].lower() if cmd.split() else ""
    risky = first not in READ_ONLY or any(tok in cmd.lower() for tok in DANGEROUS)
    if risky:
        print(f"\n--- about to run a non-read-only command ---\n  {cmd}")
        try:
            answer = input("Run this command? [y/n] ").strip().lower()
        except EOFError:
            return f"No confirmation available (non-interactive); skipped: {cmd}"
        if answer != "y":
            return f"User declined to run: {cmd}"
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=30)
    except subprocess.TimeoutExpired:
        return f"Command timed out after 30s: {cmd}"
    out = ((r.stdout or "") + (r.stderr or "")).strip()
    return f"exit code {r.returncode}\n{out or '(no output)'}"


# Tool name (what the model calls) -> the function that runs it.
TOOLS = {
    "read_file": read_file,
    "read_directory": read_directory,
    "glob": glob_files,
    "grep": grep,
    "write_file": write_file,
    "bash": run_bash,
}

# Schemas advertised to the model (OpenAI function-calling format).
TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file from the local filesystem.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string", "description": "Path to the file."}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_directory",
            "description": "List files and subdirectories in a directory.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string", "description": "Directory path. Defaults to current dir."}},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "glob",
            "description": "Find files matching a glob pattern, e.g. '**/*.py'.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Glob pattern; ** recurses."},
                    "path": {"type": "string", "description": "Base directory. Defaults to current dir."},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep",
            "description": "Search file contents with a regex; returns file:line: matches.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Regex to search for."},
                    "directory": {"type": "string", "description": "Directory to search. Defaults to current dir."},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write content to a file. Creates it if missing; overwriting an existing file asks the user to confirm first.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path to the file to write."},
                    "content": {"type": "string", "description": "The full content to write."},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run a shell command and return its output. Read-only commands run immediately; destructive or unknown commands ask the user to confirm first.",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string", "description": "The shell command to run."}},
                "required": ["command"],
            },
        },
    },
]
