from __future__ import annotations

from typing import List

from app.rag import Retriever, _get_retriever, make_retrieve_information_tool

def get_tool_belt(retriever: Retriever | None = None) -> List:
    """Collect all of the project's tools into one list for the agent.

    The retriever is passed in; omit it and the default hybrid instance
    is used. Today there is only the retrieval tool. To add a tool later,
    append it to this list — the agent side needs no changes.
    """
    retriever = retriever or _get_retriever()
    return [make_retrieve_information_tool(retriever)]