"""CLI demo: ask two turns on the same thread; the second turn is a follow-up,
verifying memory + the agent's query rewriting.

Usage: python scripts/run_demo.py
"""
from app.graphs.rag_agent import build_agent

agent = build_agent()
config = {"configurable": {"thread_id": "demo-thread-1"}}

q1 = "What do TDS and extraction yield mean in coffee brewing?"
out1 = agent.invoke(
    {"messages": [{"role": "user", "content": q1}]}, config
)
print("Q1:", q1)
print("A1:", out1["messages"][-1].content)

q2 = "What ranges should they fall in for a good filter coffee?"  # deliberate "they" — it refers to Q1's TDS and extraction yield
out2 = agent.invoke(
    {"messages": [{"role": "user", "content": q2}]}, config
)
print("\nQ2:", q2)
# Print the tool-call arguments from turn two: that is the standalone query the agent rewrote (the evidence of rewriting)
for message in out2["messages"]:
    for call in getattr(message, "tool_calls", []) or []:
        print("tool call:", call["name"], call["args"])
print("A2:", out2["messages"][-1].content)