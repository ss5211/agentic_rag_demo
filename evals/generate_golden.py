"""Generate a golden-set draft: sample child chunks -> the LLM writes questions -> save the draft for human review.

The question rules are hardcoded in the prompts:
a question must be answerable from its chunk alone, and the ground_truth
may only come from the chunk's own text.
"""
import json
import os
import random

from app.models import get_chat_model
from app.rag import _get_retriever

random.seed(42)
N_FOCUSED = 16   # answerable from a single chunk
N_MULTIHOP = 4   # requires combining facts from two different sections
# Hand-picked related section pairs for multi-hop: the two facts must be
# combinable into one question (random cross-section pairs mostly cannot).
# section ids are sec-NN with sec-01 = Introduction (see _load_sections).
MULTIHOP_SECTION_PAIRS = [
    ("sec-09", "sec-14"),  # extraction science + troubleshooting
    ("sec-08", "sec-10"),  # water + espresso parameters
    ("sec-05", "sec-07"),  # roasting + grinding
    ("sec-10", "sec-13"),  # espresso parameters + milk
]

FOCUSED_PROMPT = """Based ONLY on the passage below, write one question that can
be answered completely from this passage, plus the correct answer.

Passage:
{passage}

Respond in JSON with exactly two keys: "question" and "ground_truth".
The ground_truth must be a complete answer (2-4 sentences) using only facts
from the passage."""

MULTIHOP_PROMPT = """Based ONLY on the two passages below (from two different sections),
write one question whose answer requires combining facts from BOTH passages.
The question must need facts from both passages — it must not be answerable from either passage alone.
plus the correct answer.

Passage 1:
{p1}

Passage 2:
{p2}

Respond in JSON with exactly two keys: "question" and "ground_truth".
The ground_truth must be a complete answer (2-4 sentences) using only facts
from the two passages."""


def ask(prompt: str) -> dict:
    resp = get_chat_model().invoke(prompt)
    # LLMs often wrap JSON in ``` fences: strip the backticks first, then a leading "json" tag if one remains.
    text = resp.content.strip().strip("`").strip()
    if text.startswith("json"):
        text = text[4:].strip()
    return json.loads(text)


def main():
    # The chunks come from the shared Retriever; the first
    # _get_retriever() call builds the indexes once.
    children = _get_retriever().children
    items = []

    for child in random.sample(children, N_FOCUSED):
        item = ask(FOCUSED_PROMPT.format(passage=child.page_content))
        item["source_chunk"] = child.metadata["chunk_id"]
        item["relevant_evidence_ids"] = [child.metadata["section_id"]]
        item["type"] = "focused"
        items.append(item)
        print("focused:", item["question"][:70])

    # multi-hop: one chunk from each of two different, related sections.
    # Same-section pairs are NOT multi-hop: both facts would live in one
    # parent, and retrieving that parent alone would answer the question.
    by_section: dict[str, list] = {}
    for child in children:
        by_section.setdefault(child.metadata["section_id"], []).append(child)
    for s1, s2 in random.sample(MULTIHOP_SECTION_PAIRS, min(N_MULTIHOP, len(MULTIHOP_SECTION_PAIRS))):
        c1 = random.choice(by_section[s1])
        c2 = random.choice(by_section[s2])
        item = ask(MULTIHOP_PROMPT.format(p1=c1.page_content, p2=c2.page_content))
        item["source_chunk"] = [c1.metadata["chunk_id"], c2.metadata["chunk_id"]]
        item["relevant_evidence_ids"] = [s1, s2]
        item["type"] = "multi-hop"
        items.append(item)
        print("multi-hop:", item["question"][:70])

    out = os.path.join(os.path.dirname(__file__), "golden_set_draft.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=2)
    print(f"\nwrote {len(items)} draft items -> {out}")


if __name__ == "__main__":
    main()