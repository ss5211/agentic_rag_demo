from __future__ import annotations

import os

from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware
from langgraph.checkpoint.memory import InMemorySaver

from app.models import get_chat_model
from app.rag import _get_retriever
from app.tools import get_tool_belt


SYSTEM_PROMPT = """You are a coffee brewing guide assistant.

You have one retrieval tool: retrieve_information. Use it whenever the user
asks about coffee: bean selection, roasting, grinding, water quality,
extraction, espresso, filter brewing methods, milk steaming, or
troubleshooting taste problems. When the conversation has history, write
the tool query as a complete, standalone question (resolve pronouns like
"it" or "that" to the actual topic from the history).

When you use retrieved context:
- Answer only from that context, and cite the source labels (e.g. [Source 1]).
- If the context does not contain the answer, say you don't have enough
  information in the coffee brewing guide to answer — do not invent facts.
- For machine repair, electrical, or plumbing questions, say the guide
  covers brewing, not repair, and suggest a qualified technician.

If the user asks something unrelated to coffee brewing, do not call the
tool; briefly say this assistant is scoped to the coffee brewing guide
knowledge base.
"""
def build_agent(retriever: str = "hybrid", *, with_checkpointer: bool = True):
    """Assemble the agent.

    The retriever argument picks the pipeline by constructing the matching
    instance: "naive" builds Retriever(use_hybrid=False,
    use_rerank=False), "hybrid" the default. The eval script builds one
    agent per arm。 Each agent owns its retriever, so the two
    arms can coexist in one process.
    """
    if retriever == "naive":
        instance = _get_retriever(use_hybrid=False, use_rerank=False)
    elif retriever == "hybrid":
        instance = _get_retriever()
    else:
        raise ValueError(f"unknown retriever: {retriever!r} (choose 'naive' or 'hybrid')")
    return create_agent(
        model=get_chat_model(),
        tools=get_tool_belt(instance),
        system_prompt=SYSTEM_PROMPT,
        middleware=[
            # Session 2's guardrail: at most 4 model calls in one run, so the
            # agent cannot burn money in an endless tool loop. On limit, the run ends.
            ModelCallLimitMiddleware(run_limit=4, exit_behavior="end"),
        ],
        # conversation history is stored per
        # thread_id in the checkpointer, so the next turn of the same thread sees the previous one.
        checkpointer=InMemorySaver() if with_checkpointer else None,
    )


# Deployment entry point for langgraph.json: a module-level variable; the server imports this file and gets the graph.
graph = build_agent(with_checkpointer=False)