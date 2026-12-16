"""Acceptance check 2: send one streaming request to the local Agent Server with the official SDK.

Studio is for debugging; the SDK / a frontend is
for production integration — same server, same stream of events, two ways
to consume it.
"""
import asyncio

from langgraph_sdk import get_client

client = get_client(url="http://127.0.0.1:2024")


async def main():
    async for chunk in client.runs.stream(
        None,  # thread_id=None: a stateless one-shot call (enters no checkpointer thread)
        "rag_agent",  # the graph name registered in langgraph.json
        input={"messages": [{"role": "user", "content": "What TDS does the SCA recommend for brewing water?"}]},
        stream_mode="values",  # a full state snapshot per step; the last one's messages end with the answer
    ):
        if chunk.data and chunk.data.get("messages"):
            last = chunk.data["messages"][-1]
            print(type(last).__name__, str(last.get("content", ""))[:120])


asyncio.run(main())