from __future__ import annotations

import zlib
from collections import Counter
from math import log
from typing import Protocol

import numpy as np

from .text_utils import tokenize


class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str]) -> np.ndarray:  # (n, dim), L2-normalised
        ...


class HashingEmbedder:
    """Deterministic, offline, zero-download embedder (signed feature hashing of unigrams + bigrams).

    It is lexical rather than semantic. It exists so the whole pipeline, tests and CI run without
    model downloads or API keys. Use SentenceTransformerEmbedder for real semantic search.
    """

    name = "hashing"

    def __init__(self, dim: int = 768, bigram_weight: float = 0.5):
        self.dim = dim
        self.bigram_weight = bigram_weight

    def _vector(self, text: str) -> np.ndarray:
        toks = tokenize(text)
        feats: Counter[str] = Counter(toks)
        bigrams = Counter(f"{a}_{b}" for a, b in zip(toks, toks[1:]))
        vec = np.zeros(self.dim, dtype=np.float32)
        for feat, count in feats.items():
            h = zlib.crc32(feat.encode())
            vec[h % self.dim] += (1 if (h >> 16) & 1 else -1) * (1 + log(count))
        for feat, count in bigrams.items():
            h = zlib.crc32(feat.encode())
            vec[h % self.dim] += (1 if (h >> 16) & 1 else -1) * self.bigram_weight * (1 + log(count))
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.vstack([self._vector(t) for t in texts]).astype(np.float32)


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer  # lazy: heavy optional dependency

        self.name = f"sentence-transformers:{model_name}"
        self._model = SentenceTransformer(model_name)

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self._model.encode(texts, normalize_embeddings=True), dtype=np.float32)


def get_embedder(provider: str, model: str = "all-MiniLM-L6-v2") -> Embedder:
    if provider == "hashing":
        return HashingEmbedder()
    if provider in ("sentence-transformers", "st"):
        return SentenceTransformerEmbedder(model)
    raise ValueError(f"Unknown embedding provider: {provider!r}")
