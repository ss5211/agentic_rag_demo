"""RAGAS baseline + controlled comparison.

Same golden set, same agent, same metrics — flip exactly one variable:
  naive_dense (build_agent(retriever="naive"))
  vs hybrid (build_agent(retriever="hybrid"))
Metrics: faithfulness / context recall / factual correctness.
"""
import asyncio
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import instructor
from openai import OpenAI
from ragas.llms import llm_factory
from ragas.metrics.collections import ContextRecall, FactualCorrectness, Faithfulness

from app.graphs.rag_agent import build_agent
from app.trace import save_trace

HERE = os.path.dirname(__file__)
GATEWAY_BASE_URL = os.environ.get("AIM_GATEWAY_BASE_URL", "https://ai-gateway.vercel.sh/v1")
JUDGE_MODEL_NAME = os.environ.get("AIM_JUDGE_MODEL", "openai/gpt-5.4-mini")


def build_sync_judge_llm():
    """build the judge synchronously, then bridge its agenerate onto a thread."""
    gateway_api_key = os.environ.get("AI_GATEWAY_API_KEY") or os.environ.get("VERCEL_OIDC_TOKEN")
    judge = llm_factory(
        JUDGE_MODEL_NAME,
        provider="openai",
        client=OpenAI(api_key=gateway_api_key, base_url=GATEWAY_BASE_URL),
        mode=instructor.Mode.TOOLS,
        max_tokens=1024,
    )
    judge.model_args = {"max_tokens": 1024, "max_retries": 3}

    async def agenerate_from_sync(prompt, response_model):
        return await asyncio.to_thread(judge.generate, prompt=prompt, response_model=response_model)

    judge.agenerate = agenerate_from_sync
    return judge


def run_rag_over_testset(agent, tag: str) -> list[dict]:
    """Feed the golden set to the agent one item at a time and collect the rows that scoring needs."""
    golden = json.load(open(os.path.join(HERE, "golden_set.json"), encoding="utf-8"))
    rows = []
    for i, item in enumerate(golden):
        if tag == "hybrid" and i > 0:
            time.sleep(6.5)
        t0 = time.perf_counter()
        out = agent.invoke(
            {"messages": [{"role": "user", "content": item["question"]}]},
            {"configurable": {"thread_id": f"eval-{tag}-{i}"}},  # one fresh thread per item, so items cannot contaminate each other
        )
        latency = time.perf_counter() - t0
        messages = out["messages"]
        # Take the last tool message's content — that is exactly the retrieved
        # context the model actually saw. The scoring target is the context the
        # model really consumed: the "same trace" discipline, in code.
        tool_texts = [m.content for m in messages if m.__class__.__name__ == "ToolMessage"]
        save_trace(messages, tag=tag)
        rows.append(
            {
                "user_input": item["question"],
                "retrieved_contexts": [tool_texts[-1]] if tool_texts else [""],
                "response": messages[-1].content,
                "reference": item["ground_truth"],
                "latency_s": round(latency, 2),
            }
        )
        print(f"[{tag}] {i + 1}/{len(golden)} done ({latency:.1f}s)")
    return rows


async def score_rag_rows(rows: list[dict]) -> dict:
    judge_llm = build_sync_judge_llm()
    metrics = {
        "faithfulness": Faithfulness(llm=judge_llm),
        "context_recall": ContextRecall(llm=judge_llm),
        "factual_correctness": FactualCorrectness(llm=judge_llm),
    }
    totals = {name: 0.0 for name in metrics}
    for row in rows:
        totals["faithfulness"] += (
            await metrics["faithfulness"].ascore(
                user_input=row["user_input"],
                response=row["response"],
                retrieved_contexts=row["retrieved_contexts"],
            )
        ).value
        totals["context_recall"] += (
            await metrics["context_recall"].ascore(
                user_input=row["user_input"],
                retrieved_contexts=row["retrieved_contexts"],
                reference=row["reference"],
            )
        ).value
        totals["factual_correctness"] += (
            await metrics["factual_correctness"].ascore(
                response=row["response"],
                reference=row["reference"],
            )
        ).value
    n = len(rows)
    return {
        **{name: round(total / n, 3) for name, total in totals.items()},
        "avg_latency_s": round(sum(r["latency_s"] for r in rows) / n, 2),
    }


def main():
    summary = {}
    for tag, retriever_name in [
        ("naive_dense", "naive"),
        ("hybrid", "hybrid"),
    ]:
        agent = build_agent(retriever=retriever_name)
        rows = run_rag_over_testset(agent, tag)
        with ThreadPoolExecutor(max_workers=1) as executor:
            summary[tag] = executor.submit(asyncio.run, score_rag_rows(rows)).result()
        print(tag, summary[tag])

    out = os.path.join(HERE, "results_baseline.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\nsaved -> {out}")
    print("\n| config | faithfulness | context recall | factual correctness | avg latency |")
    print("|---|---|---|---|---|")
    for tag, s in summary.items():
        print(f"| {tag} | {s['faithfulness']} | {s['context_recall']} | {s['factual_correctness']} | {s['avg_latency_s']}s |")


if __name__ == "__main__":
    main()