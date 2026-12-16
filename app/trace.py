"""Normalize LangGraph message records into RAGAS's message format 
and save each run's trace as JSON — inspection and scoring share the same file.
"""
from __future__ import annotations

import json
import os
import time
from typing import Any

from langchain_core.messages import (
    AIMessage as LCAIMessage,
    HumanMessage as LCHumanMessage,
    SystemMessage as LCSystemMessage,
    ToolMessage as LCToolMessage,
)
from ragas.messages import (
    AIMessage as RagasAIMessage,
    HumanMessage as RagasHumanMessage,
    ToolCall as RagasToolCall,
    ToolMessage as RagasToolMessage,
)

TRACE_DIR = os.path.join(os.path.dirname(__file__), "..", "evals", "traces")


def content_as_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    return json.dumps(content, ensure_ascii=False, default=str)


def to_ragas_messages(messages: list[Any]) -> list[Any]:
    """LangChain messages -> RAGAS messages:
    - Human/AI/Tool convert one-to-one; tool_calls on AI messages are split
      out and carried separately (Session 6's ToolCallAccuracy relies on
      them to judge whether the tool calls were right);
    - System messages are dropped (they do not count in a RAGAS trace);
    - Unknown message types raise immediately — fail loudly rather than
      silently dropping data.
    """
    converted = []

    for message in messages:
        if isinstance(message, LCHumanMessage):
            converted.append(RagasHumanMessage(content=content_as_text(message.content)))
        elif isinstance(message, LCAIMessage):
            tool_calls = [
                RagasToolCall(
                    name=tool_call["name"],
                    args=dict(tool_call.get("args") or {}),
                )
                for tool_call in message.tool_calls
            ]
            converted.append(
                RagasAIMessage(
                    content=content_as_text(message.content),
                    tool_calls=tool_calls or None,
                )
            )
        elif isinstance(message, LCToolMessage):
            converted.append(RagasToolMessage(content=content_as_text(message.content)))
        elif isinstance(message, LCSystemMessage):
            continue
        else:
            raise TypeError(f"Unsupported LangChain message: {type(message).__name__}")

    return converted


def save_trace(messages: list[Any], tag: str = "") -> str:
    """Save the normalized trace as readable JSON; returns the file path."""
    os.makedirs(TRACE_DIR, exist_ok=True)
    normalized = to_ragas_messages(messages)
    record = {
        "tag": tag,
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "messages": [
            {
                "type": m.type,
                "content": m.content,
                "tool_calls": [
                    {"name": tc.name, "args": tc.args}
                    for tc in (getattr(m, "tool_calls", None) or [])
                ],
            }
            for m in normalized
        ],
    }
    fname = os.path.join(TRACE_DIR, f"trace_{int(time.time() * 1000)}.json")
    with open(fname, "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2)
    return fname