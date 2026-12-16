"""MCP server: expose the demo's retrieval capability to any MCP client over the standard protocol.

Structure with no OAuth.
this demo listens on localhost only and never leaves the machine, so OAuth is omitted. The day
it needs external exposure, the first step is to bring
auth_server_provider + AuthSettings back verbatim.

Launch: python -m app.mcp_server (listens on http://localhost:8000/mcp)
"""
from __future__ import annotations

from mcp.server.fastmcp import FastMCP

from app.rag import format_context, _get_retriever

mcp = FastMCP("rag-demo", host="127.0.0.1", port=8000)


@mcp.tool()
def search_knowledge_base(query: str, top_k: int = 5) -> str:
    """Search the coffee-brewing knowledge base (hybrid retrieval + rerank).
    Read-only: returns source-labeled passages for the given query."""
    docs = _get_retriever().retrieve(query, k=top_k)
    if not docs:
        return "No relevant passages found."
    return format_context(docs)


if __name__ == "__main__":
    mcp.run(transport="streamable-http")