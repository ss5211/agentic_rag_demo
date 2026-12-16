# Agentic RAG Demo

A coffee-brewing assistant built with LangGraph, hybrid retrieval, Cohere
reranking, and MCP.

The project demonstrates a complete agentic RAG path: parent-child document
retrieval, dense and lexical search, rank fusion, reranking, tool use,
multi-turn memory, local Agent Server deployment, and MCP integration.

## Features

- Parent-child chunking based on Markdown `##` sections
- Dense retrieval with OpenAI embeddings and in-memory Qdrant
- Lexical retrieval with BM25
- Reciprocal Rank Fusion (RRF) across both retrieval routes
- Parent-section recovery followed by Cohere reranking
- LangGraph agent with source citations and model-call limits
- Per-thread short-term memory for local CLI conversations
- LangGraph SDK and MCP client examples
- MCP tool server for reusing retrieval from external agents

## Architecture

```mermaid
flowchart LR
    User[User question] --> Agent[LangGraph agent]
    Agent --> Tool[retrieve_information tool]
    Tool --> Dense[Dense retrieval]
    Tool --> BM25[BM25 retrieval]
    Dense --> RRF[RRF fusion]
    BM25 --> RRF
    RRF --> Parent[Recover parent sections]
    Parent --> Rerank[Cohere rerank]
    Rerank --> Agent
    Agent --> Answer[Answer with source citations]

    SDK[LangGraph SDK client] --> Server[Agent Server :2024]
    Server --> Agent
    MCPClient[MCP client] --> MCPServer[MCP Server :8000]
    MCPServer --> Tool
```

The two first-stage retrievers operate on child chunks. RRF combines their
rankings without mixing incompatible cosine and BM25 score scales. The pipeline
then restores complete parent sections and reranks the smaller candidate set.

## Requirements

- Python 3.13 or 3.14
- [uv](https://docs.astral.sh/uv/)
- OpenAI API key
- Cohere API key

## Quick start

Install the dependencies:

```bash
uv sync
```

Create the environment file:

```bash
cp .env.example .env
```

At minimum, configure:

```dotenv
OPENAI_API_KEY=your-openai-key
COHERE_API_KEY=your-cohere-key
```

`OPENAI_CHAT_MODEL` and `OPENAI_EMBEDDING_MODEL` are optional. The remaining
variables in `.env.example` are reserved for evaluation and tracing workflows.

## Run locally

### CLI demo

Run a two-turn conversation in one Python process:

```bash
uv run python -m scripts.run_demo
```

The local agent uses an `InMemorySaver` and reuses the same `thread_id` across
both turns.

### LangGraph Agent Server

Start the server and LangGraph Studio:

```bash
uv run langgraph dev
```

The server is available at `http://127.0.0.1:2024`. In a second terminal, test
it through the official SDK:

```bash
uv run python -m scripts.test_sdk
```

The server supplies persistence for the graph configured in `langgraph.json`;
the deployed graph therefore does not attach its own checkpointer.

### MCP server

Expose retrieval as a Streamable HTTP MCP tool:

```bash
uv run python -m app.mcp_server
```

The MCP endpoint is `http://127.0.0.1:8000/mcp`. With the server still running,
test direct tool invocation and Agent-driven tool use in another terminal:

```bash
uv run python -m scripts.test_mcp_client
```

The MCP server binds only to localhost and does not enable OAuth.

## Test retrieval

Compare the naive parent-child dense pipeline with the hybrid and reranked
pipeline:

```bash
uv run python -m scripts.test_retrieval
```

Run lint and formatting checks:

```bash
uv run ruff check .
uv run ruff format --check .
```

## Project structure

```text
app/
├── graphs/rag_agent.py   # LangGraph agent and deployment entry point
├── mcp_server.py         # Streamable HTTP MCP server
├── models.py             # Chat model and embedding factories
├── rag.py                # Chunking, retrieval, fusion, reranking, formatting
├── tools.py              # Agent tool collection
└── trace.py              # LangChain-to-RAGAS trace conversion
data/
└── coffee_brewing_guide.md
evals/
├── generate_golden.py    # Evaluation scaffold
└── run_eval.py           # Evaluation scaffold
scripts/
├── run_demo.py
├── test_mcp_client.py
├── test_retrieval.py
└── test_sdk.py
langgraph.json
pyproject.toml
```

## Design notes

- A Markdown section is one parent document; child chunks use an 800-character
  size with 120-character overlap.
- BM25 handles exact terms and abbreviations, while dense retrieval handles
  semantic paraphrases.
- RRF uses rank rather than raw scores because dense and BM25 scores are not
  directly comparable.
- Cohere reranks only the recovered parent candidates, keeping the expensive
  second stage small.
- Multi-query retrieval is intentionally excluded from v1 to avoid additional
  latency and noisy candidates.
- The agent rewrites conversational follow-ups through its prompt and message
  history rather than through a dedicated graph node.

## Evaluation baseline

Golden set: 20 questions over the coffee-brewing corpus (16 focused,
4 multi-hop cross-section), scored with RAGAS. Three metrics, one per
pipeline stage: context recall (retrieval coverage), faithfulness
(generation groundedness), factual correctness (end-to-end). Full
artifacts: `evals/golden_set.json`, `evals/results_baseline.json`,
`evals/demo_outputs.md`.

| Arm | Context recall | Faithfulness | Factual correctness | Mean latency |
|---|---|---|---|---|
| Naive dense (parent-child) | 0.983 | 0.976 | 0.783 | 2.02s |
| Hybrid (BM25 + RRF) | 1.000 | 0.973 | 0.816 | 2.27s |

Interpretation: hybrid retrieval closes the remaining retrieval gap
(context recall 1.000) and lifts end-to-end factual correctness by
+3.3 points, at a small latency cost (+0.25s). Faithfulness is flat
across arms — generation stays grounded in both; the naive arm's
errors are retrieval misses, not hallucinations. `app/trace.py`
normalizes LangChain messages into RAGAS-compatible trace records
for the per-item scoring runs.

## Known limitations

- Qdrant runs in memory, so its index is rebuilt after every process restart.
- Local CLI memory uses `InMemorySaver` and is not durable.
- The MCP server has no authentication and must not be exposed publicly as-is.
- The corpus is a single demonstration guide rather than a production
  knowledge base.
- Persistent storage, authorization, caching, guardrails, and a completed
  evaluation suite remain future work.