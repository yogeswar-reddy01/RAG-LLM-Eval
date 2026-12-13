from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .chunking import chunk_document
from .config import Settings
from .embeddings import Embedder
from .llm import ABSTAIN_TEXT, BaseLLM
from .observability import Metrics, traceable
from .query_transform import expand_queries, rewrite_query
from .retrieval import HybridRetriever, Retrieved
from .text_utils import estimate_tokens
from .vectorstore import VectorStore


@dataclass
class RAGResponse:
    question: str
    answer: str
    abstained: bool
    rewritten_query: str
    queries: list[str]
    sources: list[dict] = field(default_factory=list)
    retrieved_doc_ids: list[str] = field(default_factory=list)  # before relevance filtering, in rank order
    stage_latency_ms: dict = field(default_factory=dict)
    total_latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


class RAGPipeline:
    def __init__(self, settings: Settings, embedder: Embedder, llm: BaseLLM,
                 store: VectorStore | None = None, metrics: Metrics | None = None):
        self.settings, self.embedder, self.llm = settings, embedder, llm
        self.store = store or VectorStore()
        self.metrics = metrics or Metrics()
        self.retriever = HybridRetriever(self.store, self.embedder)

    # ---------- ingestion ----------
    def ingest_document(self, doc_id: str, text: str) -> int:
        """Idempotent: re-ingesting a doc_id replaces its old chunks."""
        self.store.remove_doc(doc_id)
        chunks = chunk_document(doc_id, text, self.settings.chunk_words, self.settings.chunk_overlap)
        if chunks:
            self.store.add(chunks, self.embedder.embed([c.text for c in chunks]))
        self.metrics.incr("documents_ingested")
        return len(chunks)

    def ingest_directory(self, directory: str) -> dict[str, int]:
        counts = {}
        for path in sorted(Path(directory).glob("**/*")):
            if path.suffix.lower() in {".md", ".txt"} and path.is_file():
                counts[path.stem] = self.ingest_document(path.stem, path.read_text(encoding="utf-8"))
        return counts

    def save(self) -> None:
        self.store.save(self.settings.index_dir)

    # ---------- query ----------
    @traceable(name="rag_answer")
    def answer(self, question: str, k: int | None = None, history: list[str] | None = None) -> RAGResponse:
        k = k or self.settings.top_k
        stages: dict[str, float] = {}
        t0 = time.perf_counter()
        self.metrics.incr("queries")

        with self.metrics.timer("rewrite", stages):
            rewritten = rewrite_query(self.llm, question, history)
        with self.metrics.timer("expand", stages):
            queries = expand_queries(self.llm, rewritten, self.settings.expand_queries)
        with self.metrics.timer("retrieve", stages):
            retrieved = self.retriever.retrieve(queries, top_k=k)
        kept: list[Retrieved] = [r for r in retrieved if r.relevance >= self.settings.min_relevance]

        prompt_tokens = completion_tokens = 0
        if not kept:
            answer, abstained = ABSTAIN_TEXT, True
            self.metrics.incr("abstentions")
        else:
            with self.metrics.timer("generate", stages):
                result = self.llm.generate_answer(question, [r.chunk.text for r in kept])
            answer, abstained = result.text, False
            prompt_tokens, completion_tokens = result.prompt_tokens, result.completion_tokens
            if answer.strip().startswith("I don't know"):
                abstained = True
                self.metrics.incr("abstentions")
        self.metrics.incr("prompt_tokens", prompt_tokens or estimate_tokens(question))
        self.metrics.incr("completion_tokens", completion_tokens)

        total_ms = (time.perf_counter() - t0) * 1000
        self.metrics.observe("total", total_ms)
        sources = [
            {
                "n": i,
                "doc_id": r.chunk.doc_id,
                "chunk_id": r.chunk.id,
                "heading": r.chunk.meta.get("heading", ""),
                "relevance": r.relevance,
                "dense_score": r.dense_score,
                "rrf_score": r.rrf_score,
                "text": r.chunk.text,
            }
            for i, r in enumerate(kept, 1)
        ]
        return RAGResponse(question, answer, abstained, rewritten, queries, sources,
                           [r.chunk.doc_id for r in retrieved], stages,
                           round(total_ms, 2), prompt_tokens, completion_tokens)
