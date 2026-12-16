"""Manual retrieval test: run the same questions through the naive and hybrid pipelines and compare with print_results."""

from app.rag import Retriever, print_results

QUESTIONS = [
    "What TDS, calcium hardness, and alkalinity does the SCA recommend for brewing water?",  # exact-term question: BM25's home turf
    "Why does my espresso taste sour and thin even though the beans are fresh?",  # paraphrase question: dense's home turf
]

naive = Retriever(
    use_hybrid=False, use_rerank=False
)  # one instance per arm, config fixed at construction
hybrid = Retriever(use_hybrid=True, use_rerank=True)

for q in QUESTIONS:
    print("=" * 100)
    print("Q:", q)
    print("\n--- naive (parent-child dense) ---")
    print_results(naive.retrieve(q, k=3), text_limit=200)
    print("\n--- hybrid + rerank ---")
    print_results(hybrid.retrieve(q, k=3), text_limit=200)
