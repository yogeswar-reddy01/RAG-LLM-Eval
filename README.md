# 🔎 RAG & LLM Evaluation Platform

![CI](https://github.com/yogeswar-reddy01/RAG-LLM-Eval/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-009688)
![License](https://img.shields.io/badge/license-MIT-green)

A full-stack **Retrieval-Augmented Generation** service with a built-in **automated evaluation harness**.
Ask questions over your documents through a FastAPI API, and measure answer quality, retrieval quality,
latency and token usage with one command, in CI or via an endpoint.

**Stack:** Python · FastAPI · LangChain · LangSmith · Docker · Render

## ✨ What makes it different

| Capability | How it works |
|---|---|
| **Semantic query rewriting** | An LLM turns the user question into a standalone search query (resolves chat history, expands abbreviations). Falls back to deterministic rules without an LLM. |
| **Multi-query expansion** | Generates several differently-worded queries; each is searched and results are merged. |
| **Hybrid retrieval + RRF** | Dense vectors **and** BM25 are run per query and merged with Reciprocal Rank Fusion. |
| **Context-relevance scoring** | Every retrieved chunk gets a relevance score (embedding cosine blended with query-term coverage). Chunks below a threshold are dropped. |
| **Abstention** | If nothing relevant survives filtering, the service answers "I don't know" instead of hallucinating. |
| **Automated evaluation** | Hit rate@k, MRR, keyword coverage, faithfulness, answer relevance, context relevance, abstention accuracy, p50/p95 latency. Optional LLM-as-judge. |
| **Observability** | Per-stage latency, p50/p95, token counters, request IDs, `/metrics`, and **LangSmith** tracing (`@traceable`). |
| **Production packaging** | Dockerfile (non-root, healthcheck), `render.yaml`, `/health`, index loaded once at startup, CI quality gate. |

## 🏗️ Architecture

```mermaid
flowchart LR
    Q[User question] --> RW[Query rewrite]
    RW --> EX[Multi-query expansion]
    EX --> D[Dense search]
    EX --> B[BM25 search]
    D --> F[RRF fusion]
    B --> F
    F --> R[Context relevance filter]
    R -->|none relevant| A[Abstain]
    R -->|relevant chunks| G[Grounded generation with citations]
    G --> OUT[Answer + sources + latency + tokens]
    subgraph Observability
      M[/metrics/]
      T[LangSmith traces]
    end
    OUT -.-> M
    OUT -.-> T
```

## 🚀 Quick start

```bash
git clone https://github.com/yogeswar-reddy01/RAG-LLM-Eval.git && cd RAG-LLM-Eval
pip install -r requirements-dev.txt
pytest -q                       # unit tests + retrieval quality gate
python scripts/run_eval.py      # writes reports/eval_report.{json,md}
uvicorn rag_platform.main:app --reload
```

Out of the box it runs **fully offline** (hashing embedder + extractive answerer), so there are no API keys
or model downloads. For real answers, configure providers in `.env` (see `.env.example`):

```bash
pip install -r requirements-llm.txt
export LLM_PROVIDER=openai OPENAI_API_KEY=sk-...        # or LLM_PROVIDER=bedrock
export EMBEDDING_PROVIDER=sentence-transformers
export LANGSMITH_TRACING=true LANGSMITH_API_KEY=...     # optional tracing
```

### API

```bash
curl -s localhost:8000/query -H 'content-type: application/json' \
  -d '{"question": "What is reciprocal rank fusion?"}' | jq
```

| Endpoint | Purpose |
|---|---|
| `GET /health` | Liveness + index stats + active providers |
| `POST /ingest` | Add/replace documents (`{"documents":[{"doc_id","text"}]}`) |
| `POST /query` | Answer with citations, rewritten/expanded queries, per-stage latency, token counts |
| `POST /evaluate` | Run the evaluation suite (bundled set or your own cases) |
| `GET /metrics` | Counters and latency percentiles |

## 📊 Evaluation

Run `python scripts/run_eval.py`. Results on the bundled sample (8 documents, 19 questions: 16 answerable, 3 deliberately unanswerable),
using the **offline** configuration (hashing embedder + extractive answerer):

| Metric | Value |
|---|---|
| Hit rate@4 | 1.00 |
| MRR | 0.90 |
| Keyword coverage | 0.81 |
| Abstention accuracy (unanswerable questions) | 1.00 |
| False-abstention rate (answerable questions) | 0.00 |
| Latency p50 / p95 | ~0.5 ms / ~2 ms |

**Read these numbers honestly.** The sample corpus is tiny and was written alongside the questions, so retrieval is easy;
latency is for in-memory retrieval with no network calls; and faithfulness is trivially 1.0 for the extractive answerer
because it only quotes the context. The value of the harness is that you can point it at **your** documents and eval set, swap in a real
LLM and embedding model, and watch these metrics for regressions. CI fails if hit rate or abstention accuracy drop below the gate.

### Bring your own eval set

```json
{"id": "q1", "question": "...", "expected_docs": ["doc_id"], "must_include": ["key phrase"], "answerable": true}
```

## 🧱 Project layout

```
rag_platform/
  chunking.py        paragraph-aware chunking with overlap + headings
  embeddings.py      hashing (offline) / sentence-transformers
  bm25.py            Okapi BM25
  vectorstore.py     dense + lexical index, persistence
  query_transform.py rewrite + multi-query expansion
  retrieval.py       hybrid retrieval, RRF, relevance scoring
  llm.py             extractive fallback; LangChain wrapper (OpenAI / Bedrock)
  rag.py             pipeline orchestration, abstention, telemetry
  evaluation.py      metrics + LLM-as-judge
  observability.py   latency/token metrics, LangSmith tracing
  main.py            FastAPI app
scripts/run_eval.py  CLI evaluation with CI quality gates
tests/               unit tests, quality gate, API test
```

## 🚢 Deploy to Render

1. Push to GitHub. 2. In Render choose **New → Blueprint** and select the repo (`render.yaml` is picked up).
3. Add `OPENAI_API_KEY` (and switch `LLM_PROVIDER`) if you want a real LLM. 4. Health checks hit `/health`.

## ⚠️ Limitations & next steps

- The in-memory index suits thousands of chunks; swap `VectorStore` for pgvector/Qdrant/FAISS at larger scale.
- The lexical faithfulness check is a heuristic; use `--judge` with a real LLM for a stronger signal.
- Add a cross-encoder reranker, streaming responses, auth and rate limiting for production use.

## 📄 License
MIT
