from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env(name: str, default: str) -> str:
    return os.getenv(name, default)


@dataclass(frozen=True)
class Settings:
    # Providers: "hashing" | "sentence-transformers"   and   "extractive" | "openai" | "bedrock"
    embedding_provider: str = field(default_factory=lambda: _env("EMBEDDING_PROVIDER", "hashing"))
    embedding_model: str = field(default_factory=lambda: _env("EMBEDDING_MODEL", "all-MiniLM-L6-v2"))
    llm_provider: str = field(default_factory=lambda: _env("LLM_PROVIDER", "extractive"))
    llm_model: str = field(default_factory=lambda: _env("LLM_MODEL", "gpt-4o-mini"))
    index_dir: str = field(default_factory=lambda: _env("INDEX_DIR", ".index"))
    docs_dir: str = field(default_factory=lambda: _env("DOCS_DIR", "data/docs"))
    chunk_words: int = field(default_factory=lambda: int(_env("CHUNK_WORDS", "110")))
    chunk_overlap: int = field(default_factory=lambda: int(_env("CHUNK_OVERLAP", "20")))
    top_k: int = field(default_factory=lambda: int(_env("TOP_K", "4")))
    min_relevance: float = field(default_factory=lambda: float(_env("MIN_RELEVANCE", "0.2")))
    expand_queries: int = field(default_factory=lambda: int(_env("EXPAND_QUERIES", "3")))


def get_settings() -> Settings:
    return Settings()
