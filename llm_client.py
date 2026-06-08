from openai import AsyncOpenAI
import json
from collections.abc import AsyncIterator
from typing import Any

class LLMClient:
    def __init__(self, api_key, base_url, model):
        self.model = model
        self._client = AsyncOpenAI(api_key = api_key, base_url= base_url)


    async def chat_stream(self, messages, tools=None) -> AsyncIterator[tuple[str, Any]]:
        kwargs= {"model": self.model, "messages": messages, "stream": True} 
        if tools: 
            kwargs["tools"] = tools

        stream = await self._client.chat.completions.create(**kwargs)

        tools_buffers ={} # index -> {id, name, args_string}

        async for chunk in stream:
            if not chunk.choices:  # covers both None and an empty list
                continue
            delta = chunk.choices[0].delta

            if delta.content:
                yield("text", delta.content)
            
            if delta.tool_calls:
                for tc in delta.tool_calls:
                    idx = tc.index
                    if idx not in tools_buffers:
                        tools_buffers[idx] = {"id":"","name":"","args":""}
                    if tc.id:
                        tools_buffers[idx]["id"] = tc.id
                    if tc.function and tc.function.name:
                        tools_buffers[idx]['name'] += tc.function.name
                    if tc.function and tc.function.arguments:
                        tools_buffers[idx]["args"] += tc.function.arguments
            
        # After stream ends, emit completed tool calls
        for buf in tools_buffers.values():
            try:
                args = json.loads(buf["args"])
            except json.JSONDecodeError:
                args = {}  # empty/partial args string — don't crash the stream
            yield ("tool_call", {"id": buf["id"], "name": buf["name"], "arguments": args})

        yield("done", None)