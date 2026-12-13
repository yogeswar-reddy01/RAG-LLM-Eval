from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .bm25 import BM25
from .chunking import Chunk
from .text_utils import tokenize


class VectorStore:
    """In-memory dense + BM25 index with on-disk persistence (chunks.json + vectors.npy)."""

    def __init__(self) -> None:
        self.chunks: list[Chunk] = []
        self.matrix: np.ndarray | None = None
        self._bm25: BM25 | None = None

    def __len__(self) -> int:
        return len(self.chunks)

    @property
    def doc_ids(self) -> list[str]:
        return sorted({c.doc_id for c in self.chunks})

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")
        if not chunks:
            return
        self.chunks.extend(chunks)
        self.matrix = vectors if self.matrix is None else np.vstack([self.matrix, vectors])
        self._bm25 = None

    def remove_doc(self, doc_id: str) -> int:
        keep = [i for i, c in enumerate(self.chunks) if c.doc_id != doc_id]
        removed = len(self.chunks) - len(keep)
        if removed:
            self.chunks = [self.chunks[i] for i in keep]
            self.matrix = self.matrix[keep] if keep and self.matrix is not None else None
            self._bm25 = None
        return removed

    def dense_search(self, query_vec: np.ndarray, k: int) -> list[tuple[int, float]]:
        if self.matrix is None or not len(self.chunks):
            return []
        scores = self.matrix @ query_vec
        order = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in order]

    def lexical_search(self, query: str, k: int) -> list[tuple[int, float]]:
        if not self.chunks:
            return []
        if self._bm25 is None:
            self._bm25 = BM25([tokenize(c.text) for c in self.chunks])
        scores = self._bm25.scores(tokenize(query))
        order = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in order if scores[i] > 0]

    def save(self, directory: str) -> None:
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        payload = [{"id": c.id, "doc_id": c.doc_id, "text": c.text, "meta": c.meta} for c in self.chunks]
        (path / "chunks.json").write_text(json.dumps(payload, ensure_ascii=False))
        if self.matrix is not None:
            np.save(path / "vectors.npy", self.matrix)

    @classmethod
    def load(cls, directory: str) -> "VectorStore":
        path = Path(directory)
        store = cls()
        chunks_file, vec_file = path / "chunks.json", path / "vectors.npy"
        if chunks_file.exists() and vec_file.exists():
            raw = json.loads(chunks_file.read_text())
            store.chunks = [Chunk(**r) for r in raw]
            store.matrix = np.load(vec_file)
        return store
