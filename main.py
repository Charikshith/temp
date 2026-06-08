"""TONY — a small tool-using coding agent. CLI entry point."""

import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # emoji/box-art on any console

import argparse
import asyncio

from config import Config
from llm_client import LLMClient
from agent import SYSTEM_PROMPT, agent_turn
from banner import show_banner


async def main():
    parser = argparse.ArgumentParser(description="TONY — a tool-using coding agent")
    parser.add_argument("--prompt", type=str, default=None, help="Run one prompt and exit.")
    args = parser.parse_args()

    cfg = Config.from_env()
    client = LLMClient(cfg.api_key, cfg.base_url, cfg.model)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    # Single-shot mode: one prompt, then exit.
    if args.prompt:
        messages.append({"role": "user", "content": args.prompt})
        await agent_turn(client, messages)
        return

    # Interactive REPL: banner, then keep the conversation alive.
    show_banner(model=cfg.model)
    while True:
        try:
            user = input("\n❯ ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye")
            break
        if not user:
            continue
        if user in ("/exit", "/quit"):
            print("Bye")
            break
        messages.append({"role": "user", "content": user})
        await agent_turn(client, messages)


def cli():
    """Console-script entry point — lets the `tony` command launch the agent."""
    asyncio.run(main())


if __name__ == "__main__":
    cli()
