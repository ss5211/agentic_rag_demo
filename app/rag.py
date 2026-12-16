from __future__ import annotations

import os
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from typing import Any

from langchain_cohere import CohereRerank
from langchain_community.document_loaders import TextLoader
from langchain_core.documents import Document
from langchain_core.tools import tool
from langchain_qdrant import QdrantVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi

from app.models import get_embedding

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "coffee_brewing_guide.md"
COLLECTION_NAME = "agentic_rag_demo"
CHILD_CHUNK_SIZE = 800
CHILD_CHUNK_OVERLAP = 120
RERANK_MODEL = os.environ.get("AIM_RERANK_MODEL", "rerank-v4.0-fast")
FIRST_STAGE_K = 8  # candidates recalled per route in stage one
RERANK_CANDIDATE_K = 8  # parent candidates handed to the reranker


@dataclass
class RetrievedDocument:
    """The unified retrieval-result shape for the whole project.

    id: the child's chunk_id (recognizes the same chunk during fusion/dedup)
    text: the text content
    score: the score given by one retrieval route (scores are not comparable across routes; see the RRF part)
    evidence_ids: where the evidence lives (here, the section id); eval uses it to judge whether recall was right
    metadata: the original metadata (section title, source, etc.)
    """

    id: str
    text: str
    score: float | None = None
    evidence_ids: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @property
    def canonical_evidence_ids(self) -> tuple[str, ...]:
        return self.evidence_ids or (self.id,)


def tokenize(text: str) -> list[str]:
    """lowercase, then extract alphanumeric runs. BM25 is term matching, so the tokenizer defines what counts as a term."""
    return re.findall(r"[a-z0-9]+", text.lower())


def load_sections() -> list[Document]:
    """Split the Markdown corpus into parent sections by ## heading.

    TextLoader loads the whole .md as a single Document; scan line by line
    and start a new section at each '## ' line. The H1 title plus the
    introduction form their own Introduction section (it is the book's
    overview, and it is what scope questions retrieve).
    """
    raw = TextLoader(str(DATA_PATH), encoding="utf-8").load()[0].page_content
    sections: list[tuple[str, list[str]]] = []
    current_title = "Introduction"
    current_lines: list[str] = []
    for line in raw.splitlines():
        if line.startswith("## "):
            sections.append((current_title, current_lines))
            current_title = line[3:].strip()
            current_lines = [line]
        else:
            current_lines.append(line)
    sections.append((current_title, current_lines))

    parents = []
    for index, (title, lines) in enumerate(sections, start=1):
        text = "\n".join(lines).strip()
        if not text:
            continue
        parents.append(
            Document(
                page_content=text,
                metadata={
                    "source": DATA_PATH.name,
                    "section": title,
                    "section_id": f"sec-{index:02d}",
                    "document_type": "coffee_brewing_guide",
                },
            )
        )
    return parents


def split_children(parents: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHILD_CHUNK_SIZE,
        chunk_overlap=CHILD_CHUNK_OVERLAP,
        add_start_index=True,
    )
    children = splitter.split_documents(parents)
    for index, child in enumerate(children):
        child.metadata["chunk_id"] = f"child-{index:03d}"
    return children


class Retriever:
    """Bundles the corpus, both indexes, and the retrieval methods into one object.

    Why a class instead of loose functions: the indexes (the Qdrant
    collection, BM25, the parent lookup table) are stateful and every
    retrieval method needs them, so packaging them into one object is
    cleanest; eval can also swap configs (hybrid off) by building a fresh
    instance, without touching any global state.
    """

    def __init__(self, use_hybrid: bool = True, use_rerank: bool = True):
        self.use_hybrid = use_hybrid
        self.use_rerank = use_rerank
        self.parents = load_sections()
        self.children = split_children(self.parents)
        self.parents_by_id = {
            parent.metadata["section_id"]: parent for parent in self.parents
        }
        self.vector_store = QdrantVectorStore.from_documents(
            documents=self.children,
            embedding=get_embedding(),
            location=":memory:",
            collection_name=COLLECTION_NAME,
        )
        self.bm25 = BM25Okapi([tokenize(child.page_content) for child in self.children])

    def as_retrieved_document(
        self, document: Document, score: float | None = None
    ) -> RetrievedDocument:
        return RetrievedDocument(
            id=document.metadata["chunk_id"],
            text=document.page_content,
            score=float(score) if score is not None else None,
            evidence_ids=(document.metadata["section_id"],),
            metadata=dict(document.metadata),
        )

    # --- Stage one: two-route recall -----------------------------------------
    def dense_retrieve(self, question: str, k: int = 5) -> list[RetrievedDocument]:
        matches = self.vector_store.similarity_search_with_score(question, k=k)
        return [self.as_retrieved_document(doc, score) for doc, score in matches]

    def bm25_retrieve(self, question: str, k: int = 5) -> list[RetrievedDocument]:
        scores = self.bm25.get_scores(tokenize(question))
        ranked_indices = sorted(
            range(len(scores)), key=lambda index: scores[index], reverse=True
        )
        return [
            self.as_retrieved_document(self.children[index], float(scores[index]))
            for index in ranked_indices[:k]
        ]

    # --- Parent recovery ------------------------------------------------------
    def recover_parent_documents(
        self, child_candidates: list[RetrievedDocument], k: int
    ) -> list[RetrievedDocument]:
        """Trade child candidates for their parent sections.

        "Search small, return large": retrieval runs on small child chunks, but
        what comes back is the whole parent section each child came from. Each
        parent is returned at most once, in candidate order, keeping the
        child's score.
        """
        parents_retrieved: list[RetrievedDocument] = []
        seen_parent_ids: set[str] = set()
        for child in child_candidates:
            section_id = child.metadata["section_id"]
            if section_id in seen_parent_ids:
                continue
            parent = self.parents_by_id[section_id]
            parents_retrieved.append(
                RetrievedDocument(
                    id=section_id,
                    text=parent.page_content,
                    score=child.score,
                    evidence_ids=(section_id,),
                    metadata={
                        **parent.metadata,
                        "retrieved_from_child": child.id,
                        "first_stage_score": child.score,
                    },
                )
            )
            seen_parent_ids.add(section_id)
            if len(parents_retrieved) == k:
                break
        return parents_retrieved

    # --- Stage two: fusion and reranking ---------------------------------------

    def hybrid_children_retrieve(
        self, question: str, k: int = 5
    ) -> list[RetrievedDocument]:
        """Reciprocal_rank_fusion: fuse by rank only, never by raw score.

        score(d) = sum over routes r of 1 / (60 + rank_r(d))
        Dense cosine scores and BM25 term weights live on different scales;
        adding them directly would let the larger-scale route dictate the
        result. Ranks are dimensionless, so RRF is immune to scale.
        The constant 60 is the common default: it sets how steep the
        advantage of the top ranks is.
        """
        rankings = [
            self.dense_retrieve(question, k=FIRST_STAGE_K),
            self.bm25_retrieve(question, k=FIRST_STAGE_K),
        ]
        return reciprocal_rank_fusion(rankings, limit=k)

    def rerank_parent_candidates(
        self, quesiton: str, candidates: list[RetrievedDocument], k: int
    ) -> list[RetrievedDocument]:
        """Cohere reranking: a dedicated ranking model scores each candidate's relevance.

        Rerank scores are comparable only within one query's candidate set.
        The cost is one extra model call, so reranking runs after stage one,
        over at most RERANK_CANDIDATE_K parents — two-stage retrieval.
        Cohere's compressor only accepts LangChain Documents, so the
        conversion in and out uses Session 7's own converter functions
        (to_langchain_document / to_reranked_document, module level).
        """
        compressor = CohereRerank(
            model=RERANK_MODEL,
            top_n=k,
        )
        reranked_documents = compressor.compress_documents(
            documents=[to_langchain_document(candidate) for candidate in candidates],
            query=quesiton,
        )
        return [to_reranked_document(document) for document in reranked_documents]

    def retrieve(self, query: str, k: int = 5) -> list[RetrievedDocument]:
        """Main entry point: run this instance's pipeline, return parent sections.

        The pipeline is fixed at construction time by the two flags:
        use_hybrid picks the first stage (hybrid children vs dense children),
        use_rerank picks the second stage (rerank or not). Parent recovery is
        identical in both arms, so the measured difference comes only from
        hybrid fusion and reranking — a controlled change.
        """
        if self.use_hybrid:
            child_candidates = self.hybrid_children_retrieve(
                query, k=RERANK_CANDIDATE_K
            )
            parent_candidates = self.recover_parent_documents(
                child_candidates, k=RERANK_CANDIDATE_K
            )
        else:
            child_candidates = self.dense_retrieve(query, k=FIRST_STAGE_K)
            parent_candidates = self.recover_parent_documents(child_candidates, k=k)
        if self.use_rerank:
            return self.rerank_parent_candidates(query, parent_candidates, k)
        return parent_candidates


# ---- Helper Function ----------------------------------------
def print_results(results: Sequence[RetrievedDocument], text_limit: int = 260) -> None:
    """Result printer (section in place of page)."""
    for rank, result in enumerate(results, start=1):
        section = result.metadata.get("section", "?")
        score = "n/a" if result.score is None else f"{result.score:.4f}"
        print(f"#{rank} | {result.id} | section={section} | score={score}")
        print(result.text[:text_limit].replace("\n", " "))
        print()


def reciprocal_rank_fusion(
    ranked_lists: Iterable[Sequence[RetrievedDocument]],
    *,
    limit: int,
    rrf_constant: int = 60,
) -> list[RetrievedDocument]:
    """Fuse ranked lists by rank only, never by raw score.

    score(d) = sum over routes r of 1 / (rrf_constant + rank_r(d)). Dense
    cosine scores and BM25 term weights live on different scales, so they
    are never added directly; ranks are dimensionless, which makes RRF
    immune to scale. The fused score is written back with replace(), so
    the input documents are never mutated.
    """
    scores: dict[str, float] = {}
    documents_by_id: dict[str, RetrievedDocument] = {}

    for ranked_list in ranked_lists:
        for rank, document in enumerate(ranked_list, start=1):
            documents_by_id.setdefault(document.id, document)
            scores[document.id] = scores.get(document.id, 0.0) + 1 / (
                rrf_constant + rank
            )

    return [
        replace(
            documents_by_id[document_id],
            score=score,
            metadata={
                **documents_by_id[document_id].metadata,
                "rrf_score": score,
            },
        )
        for document_id, score in sorted(
            scores.items(), key=lambda item: item[1], reverse=True
        )[:limit]
    ]


# --- helper functions to convert data between the two systems ------------------


def to_langchain_document(candidate: RetrievedDocument) -> Document:
    """RetrievedDocument -> LangChain Document for the reranker."""
    return Document(
        page_content=candidate.text,
        metadata={
            **candidate.metadata,
            "retrieved_id": candidate.id,
            "evidence_ids": list(candidate.canonical_evidence_ids),
            "first_stage_score": candidate.score,
        },
    )


def to_reranked_document(document: Document) -> RetrievedDocument:
    """Reranked LangChain Document -> RetrievedDocument."""
    relevance_score = document.metadata.get("relevance_score")
    return RetrievedDocument(
        id=document.metadata["retrieved_id"],
        text=document.page_content,
        score=float(relevance_score) if relevance_score is not None else None,
        evidence_ids=tuple(document.metadata["evidence_ids"]),
        metadata=dict(document.metadata),
    )


@lru_cache(maxsize=4)
def _get_retriever(use_hybrid: bool = True, use_rerank: bool = True) -> Retriever:
    """Build the Retriever for one config once, lazily.

    lru_cache keys on the two flags, so each flag combination gets its own
    cached instance (maxsize=4 covers all four combinations). The first call for a
    config pays for loading + embedding the corpus; later calls return the
    cached instance. Nothing is built at import time, so scripts that only
    import this module pay nothing.
    """
    return Retriever(use_hybrid=use_hybrid, use_rerank=use_rerank)


def format_context(documents: Sequence[RetrievedDocument]) -> str:
    """Assemble retrieval results into the text the model sees.

    The model's citations line up with the
    labels.
    """
    blocks = []
    for index, doc in enumerate(documents, start=1):
        section = doc.metadata.get("section", "unknown")
        score = "n/a" if doc.score is None else f"{doc.score:.3f}"
        blocks.append(
            f"[Source {index}: coffee_brewing_guide.md, section={section}, score={score}]\n{doc.text.strip()}"
        )
    return "\n\n".join(blocks)


def make_retrieve_information_tool(retriever: Retriever):
    """Build the retrieve_information tool bound to one Retriever instance.

    The tool closes over the given instance, so each agent owns
    its pipeline config — a naive agent and a hybrid agent can coexist in
    one process without interfering. The default instance (hybrid) is what
    the demo and the MCP server use; the eval builds one tool per arm.
    """

    @tool
    def retrieve_information(query: str) -> str:
        """Retrieve information about coffee brewing, including bean selection,
        roasting, grinding, water quality, extraction science, espresso and
        filter brewing parameters, milk steaming, and troubleshooting."""
        docs = retriever.retrieve(query)
        if not docs:
            return "No relevant information found in the knowledge base."
        return format_context(docs)

    return retrieve_information
