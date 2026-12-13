"""Paragraph-aware, overlap-based chunking that keeps the nearest markdown heading with each chunk."""
from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass
class Chunk:
    id: str
    doc_id: str
    text: str
    meta: dict = field(default_factory=dict)


def chunk_document(doc_id: str, text: str, max_words: int = 110, overlap: int = 20) -> list[Chunk]:
    if max_words <= overlap:
        raise ValueError("max_words must be greater than overlap")

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[Chunk] = []
    heading = ""
    buf: list[str] = []
    title = ""

    def flush() -> None:
        if not buf:
            return
        body = " ".join(buf)
        full = f"{heading}\n{body}" if heading else body
        chunks.append(
            Chunk(
                id=f"{doc_id}::{len(chunks)}",
                doc_id=doc_id,
                text=full,
                meta={"heading": heading, "title": title, "n_words": len(buf)},
            )
        )

    for para in paragraphs:
        if para.startswith("#"):
            flush()
            buf = []
            heading = para.lstrip("#").strip()
            if not title:
                title = heading
            continue
        words = para.split()
        # Oversized paragraph: window it.
        while len(words) > max_words:
            if len(buf) + len(words) > max_words and buf:
                flush()
                buf = buf[-overlap:] if overlap else []
            take = max_words - len(buf)
            buf.extend(words[:take])
            words = words[take:]
            flush()
            buf = buf[-overlap:] if overlap else []
        if len(buf) + len(words) > max_words and buf:
            flush()
            buf = buf[-overlap:] if overlap else []
        buf.extend(words)
    flush()
    return chunks
