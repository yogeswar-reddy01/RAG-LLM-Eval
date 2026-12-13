"""Semantic query rewriting and multi-query expansion.

With a generative LLM both steps are LLM-driven. Without one, deterministic rules (filler stripping,
abbreviation expansion, keyword extraction) are used so behaviour stays testable and offline-friendly.
"""
from __future__ import annotations

import re

from .llm import BaseLLM
from .observability import traceable
from .text_utils import GLOSSARY, tokenize

_FILLER = re.compile(
    r"^\s*(hey|hi|hello)?[, ]*(can|could|would) you (please )?(tell|explain|show|give) me\s+|"
    r"^\s*(please\s+)?(tell|explain|show|give) me\s+|^\s*i (want|need) to (know|understand)\s+",
    re.IGNORECASE,
)

REWRITE_SYSTEM = (
    "Rewrite the user's question as a single, self-contained search query. Resolve pronouns using the chat "
    "history, expand abbreviations, and drop filler. Output only the rewritten query."
)
EXPAND_SYSTEM = (
    "Generate {n} alternative search queries for the question below, using different wording. "
    "Output one query per line, no numbering, nothing else."
)


def _rule_rewrite(question: str) -> str:
    q = _FILLER.sub("", question).strip().rstrip("?!. ")
    extras = []
    lowered = set(re.findall(r"[a-z0-9]+", q.lower()))
    for short, long in GLOSSARY.items():
        if short in lowered and long.split()[0] not in lowered:
            extras.append(long)
    return " ".join([q, *extras]).strip()


@traceable(name="rewrite_query")
def rewrite_query(llm: BaseLLM, question: str, history: list[str] | None = None) -> str:
    if llm.is_generative:
        try:
            hist = "\n".join(history or [])
            out = llm.complete(REWRITE_SYSTEM, f"Chat history:\n{hist}\n\nQuestion: {question}").text.strip()
            if out:
                return out.splitlines()[0].strip()
        except Exception:  # never let a transform failure break retrieval
            pass
    return _rule_rewrite(question)


@traceable(name="expand_queries")
def expand_queries(llm: BaseLLM, query: str, n: int = 3) -> list[str]:
    queries = [query]
    if n <= 1:
        return queries
    if llm.is_generative:
        try:
            raw = llm.complete(EXPAND_SYSTEM.format(n=n - 1), query).text
            queries += [ln.strip(" -*0123456789.") for ln in raw.splitlines() if ln.strip()]
        except Exception:
            pass
    if len(queries) < n:
        keywords = " ".join(tokenize(query, do_stem=False))
        queries.append(keywords)
    seen: set[str] = set()
    unique = []
    for q in queries:
        key = q.lower().strip()
        if key and key not in seen:
            seen.add(key)
            unique.append(q)
    return unique[:n]
