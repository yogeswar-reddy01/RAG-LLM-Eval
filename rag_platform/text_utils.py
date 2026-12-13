"""Small, dependency-free text helpers shared by retrieval, query transforms and evaluation."""
from __future__ import annotations

import re

STOPWORDS = frozenset(
    """a an the is are was were be been being of to in on for with as by at from and or but if
    then so than that this these those it its into about can could should would will do does did
    how what why when where which who whom you your i we they he she them our their please tell
    me explain give show""".split()
)

# Expands common abbreviations so keyword and embedding search both see the long form.
GLOSSARY = {
    "rag": "retrieval augmented generation",
    "llm": "large language model",
    "llms": "large language models",
    "rrf": "reciprocal rank fusion",
    "mrr": "mean reciprocal rank",
    "ann": "approximate nearest neighbor",
    "p95": "95th percentile latency",
}

_TOKEN = re.compile(r"[a-z0-9]+")
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


def stem(token: str) -> str:
    """Very light suffix stripping (plural handling) - enough to match 'queries' with 'query'."""
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def tokenize(text: str, drop_stopwords: bool = True, do_stem: bool = True) -> list[str]:
    tokens = _TOKEN.findall(text.lower())
    if drop_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    return [stem(t) for t in tokens] if do_stem else tokens


def split_sentences(text: str) -> list[str]:
    cleaned = re.sub(r"^\s*(#+|[-*])\s*", "", text, flags=re.MULTILINE)
    return [s.strip() for s in _SENT_SPLIT.split(cleaned) if len(s.strip()) > 2]


def estimate_tokens(text: str) -> int:
    """Rough token estimate (~1.3 tokens per word) used when a provider reports no usage."""
    return max(1, int(len(text.split()) * 1.3))
