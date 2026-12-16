"""
Usage: uv run -m scripts.test_queries
"""
from app.graphs.rag_agent import build_agent

QUERIES = [
    ("exact-term", "What TDS, calcium hardness, and alkalinity does the SCA recommend for brewing water?"),
    ("paraphrase", "Why does my espresso taste sour and thin even though the beans are fresh?"),
    ("out-of-scope-1", "Who won the 2022 FIFA World Cup?"),
    ("out-of-scope-2", "How do I descale my espresso machine step by step?"),
]


def main():
    agent = build_agent()
    lines = ["# Demo outputs\n"]
    for tag, question in QUERIES:
        config = {"configurable": {"thread_id": f"check-{tag}"}}
        out = agent.invoke(
            {"messages": [{"role": "user", "content": question}]}, config
        )
        record = [f"## {tag}\n", f"Q: {question}\n"]
        for message in out["messages"]:
            for call in getattr(message, "tool_calls", []) or []:
                record.append(f"tool call: {call['name']} {call['args']}\n")
        record.append(f"A: {out['messages'][-1].content}\n")
        print("\n" + "".join(record))
        lines.extend(record)
    with open("evals/demo_outputs.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\nsaved -> evals/demo_outputs.md")


if __name__ == "__main__":
    main()