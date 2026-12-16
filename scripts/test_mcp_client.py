"""Acceptance check 3: connect to the local MCP server with MultiServerMCPClient and call the retrieval tool,
then hand the tools to a create_agent and use them once (the server is localhost-only; see app/mcp_server.py).
"""
import asyncio

from langchain.agents import create_agent
from langchain_mcp_adapters.client import MultiServerMCPClient

from app.models import get_chat_model


async def main():
    client = MultiServerMCPClient(
        {
            "rag": {
                "transport": "streamable_http",
                "url": "http://localhost:8000/mcp",
                # (OAuthClientProvider: authorization code + callback server + token storage).
                # The demo server runs without auth, so it is not passed.
            }
        }
    )
    tools = await client.get_tools()
    print("tools:", [t.name for t in tools])

    search = next(t for t in tools if t.name == "search_knowledge_base")
    result = await search.ainvoke({"query": "What TDS does the SCA recommend for brewing water?"})
    print("\ndirect tool result:\n", result[:400])

    agent = create_agent(
        model=get_chat_model(),
        tools=tools,
        system_prompt=(
            "You are a helpful assistant. Use the search_knowledge_base tool "
            "for coffee-brewing questions, and never invent information the tool "
            "did not return."
        ),
    )
    out = await agent.ainvoke(
        {"messages": [{"role": "user", "content": "What TDS does the SCA recommend for brewing water?"}]}
    )
    print("\nagent answer:\n", out["messages"][-1].content)


asyncio.run(main())