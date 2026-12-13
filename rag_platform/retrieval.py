from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .chunking import Chunk
from .embeddings import Embedder
from .text_utils import tokenize
from .vectorstore import VectorStore


@dataclass
class Retrieved:
    chunk: Chunk
    rrf_score: float
    dense_score: float
    relevance: float = 0.0


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = 60) -> dict[int, float]:
    """RRF: score(d) = sum over rankings of 1 / (k + rank). Robust way to merge dense + lexical lists."""
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking, start=1):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + rank)
    return fused


def context_relevance(query: str, query_vec: np.ndarray, chunk_text: str, chunk_vec: np.ndarray) -> float:
    """Blend of embedding cosine and query-term coverage, in [0, 1]. Used to filter weak context."""
    q_terms = set(tokenize(query))
    coverage = len(q_terms & set(tokenize(chunk_text))) / len(q_terms) if q_terms else 0.0
    cosine = max(0.0, float(chunk_vec @ query_vec))
    return round(0.5 * cosine + 0.5 * coverage, 4)


class HybridRetriever:
    def __init__(self, store: VectorStore, embedder: Embedder, rrf_k: int = 60, per_query_k: int = 8):
        self.store, self.embedder = store, embedder
        self.rrf_k, self.per_query_k = rrf_k, per_query_k

    def retrieve(self, queries: list[str], top_k: int = 4) -> list[Retrieved]:
        """queries[0] is the primary (rewritten) query; the rest are expansions."""
        if not len(self.store) or not queries:
            return []
        qvecs = self.embedder.embed(queries)
        rankings: list[list[int]] = []
        for q, v in zip(queries, qvecs):
            rankings.append([i for i, _ in self.store.dense_search(v, self.per_query_k)])
            rankings.append([i for i, _ in self.store.lexical_search(q, self.per_query_k)])
        fused = reciprocal_rank_fusion([r for r in rankings if r], self.rrf_k)
        order = sorted(fused, key=fused.get, reverse=True)[:top_k]
        primary = qvecs[0]
        results = []
        for i in order:
            chunk_vec = self.store.matrix[i]
            results.append(
                Retrieved(
                    chunk=self.store.chunks[i],
                    rrf_score=round(fused[i], 5),
                    dense_score=round(float(chunk_vec @ primary), 4),
                    relevance=context_relevance(queries[0], primary, self.store.chunks[i].text, chunk_vec),
                )
            )
        return results
