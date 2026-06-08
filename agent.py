import json

from tools import TOOL_DEFINITIONS, TOOLS

SYSTEM_PROMPT = (
    "You are a coding assistant. You can explore the project with read_file, "
    "read_directory, glob, and grep, create or edit files with write_file, and run "
    "shell commands with bash. Call tools as needed; I run them and return results, then you answer."
)

MAX_STEPS = 5  # a tool-happy model can't loop forever

async def agent_turn(client, messages):
    """Run one assistant turn, mutating `messages` in place."""
    for _ in range(MAX_STEPS):
        text = ""
        tool_calls = []
        async for event_type, data in client.chat_stream(messages=messages, tools=TOOL_DEFINITIONS):
            if event_type == "text":
                text += data
                print(data, end="", flush=True)
            elif event_type == "tool_call":
                tool_calls.append(data)

        if not tool_calls:
            messages.append({"role": "assistant", "content": text})
            break

        for tc in tool_calls:
            messages.append({
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": tc["id"],
                    "type": "function",
                    "function": {"name": tc["name"], "arguments": json.dumps(tc["arguments"])},
                }],
            })
            name, tool_args = tc["name"], tc["arguments"]
            print(f"\n[running {name}: {tool_args}]")
            fn = TOOLS.get(name)
            result = fn(**tool_args) if fn else f"Error: unknown tool '{name}'"
            messages.append({"role": "tool", "tool_call_id": tc["id"], "content": result})

    print()