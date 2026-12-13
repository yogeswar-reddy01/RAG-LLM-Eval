"""Automated evaluation: retrieval quality, groundedness, relevance, abstention and latency.

Reference-free metrics (faithfulness, relevance) run on any question; reference-based metrics
(hit@k, MRR, keyword coverage) use the labelled eval set. An optional LLM-as-judge replaces the
lexical faithfulness heuristic when a generative LLM is configured.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from .embeddings import Embedder
from .llm import BaseLLM
from .observability import percentile
from .rag import RAGPipeline, RAGResponse
from .text_utils import split_sentences, tokenize

_CITATION = re.compile(r"\[\d+\]")

JUDGE_SYSTEM = (
    "You grade whether an ANSWER is fully supported by the CONTEXT. Reply with one integer from 1 to 5 "
    "(5 = every claim is supported, 1 = unsupported or contradicted). Output only the integer."
)


def load_eval_set(path: str) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def faithfulness_lexical(answer: str, contexts: list[str], threshold: float = 0.7) -> float:
    """Share of answer sentences whose content words are (mostly) present in the retrieved context."""
    ctx_terms = set(tokenize(" ".join(contexts)))
    sentences = [s for s in split_sentences(_CITATION.sub("", answer)) if tokenize(s)]
    if not sentences:
        return 0.0
    supported = 0
    for s in sentences:
        terms = tokenize(s)
        if sum(t in ctx_terms for t in terms) / len(terms) >= threshold:
            supported += 1
    return supported / len(sentences)


def llm_judge_faithfulness(llm: BaseLLM, answer: str, contexts: list[str]) -> float | None:
    if not llm.is_generative:
        return None
    try:
        out = llm.complete(JUDGE_SYSTEM, "CONTEXT:\n" + "\n---\n".join(contexts) + f"\n\nANSWER:\n{answer}").text
    except Exception:
        return None
    m = re.search(r"[1-5]", out)
    return (int(m.group()) - 1) / 4 if m else None


def answer_relevance(embedder: Embedder, question: str, answer: str) -> float:
    q, a = embedder.embed([question, _CITATION.sub("", answer)])
    return max(0.0, float(q @ a))


def keyword_coverage(answer: str, must_include: list[str]) -> float:
    if not must_include:
        return 1.0
    answer_terms = set(tokenize(answer, drop_stopwords=False))
    hits = sum(all(t in answer_terms for t in tokenize(term, drop_stopwords=False)) for term in must_include)
    return hits / len(must_include)


def reciprocal_rank(retrieved_docs: list[str], expected: list[str]) -> float:
    for rank, doc in enumerate(retrieved_docs, start=1):
        if doc in expected:
            return 1.0 / rank
    return 0.0


def _mean(values: list[float]) -> float:
    return round(float(np.mean(values)), 4) if values else 0.0


def evaluate(pipeline: RAGPipeline, eval_set: list[dict], k: int | None = None,
             use_llm_judge: bool = False) -> dict:
    items, latencies = [], []
    for case in eval_set:
        resp: RAGResponse = pipeline.answer(case["question"], k=k)
        latencies.append(resp.total_latency_ms)
        contexts = [s["text"] for s in resp.sources]
        row: dict = {
            "id": case.get("id"),
            "question": case["question"],
            "answerable": case.get("answerable", True),
            "abstained": resp.abstained,
            "answer": resp.answer,
            "latency_ms": resp.total_latency_ms,
        }
        if row["answerable"]:
            expected = case.get("expected_docs", [])
            row["hit"] = float(any(d in expected for d in resp.retrieved_doc_ids))
            row["rr"] = reciprocal_rank(resp.retrieved_doc_ids, expected)
            row["keyword_coverage"] = keyword_coverage(resp.answer, case.get("must_include", []))
            if not resp.abstained:
                judged = llm_judge_faithfulness(pipeline.llm, resp.answer, contexts) if use_llm_judge else None
                row["faithfulness"] = judged if judged is not None else faithfulness_lexical(resp.answer, contexts)
                row["answer_relevance"] = answer_relevance(pipeline.embedder, case["question"], resp.answer)
                row["context_relevance"] = _mean([s["relevance"] for s in resp.sources])
        items.append(row)

    ans = [r for r in items if r["answerable"]]
    unans = [r for r in items if not r["answerable"]]
    answered = [r for r in ans if not r["abstained"]]
    lat = sorted(latencies)
    summary = {
        "n_questions": len(items),
        "n_answerable": len(ans),
        "n_unanswerable": len(unans),
        "hit_rate@k": _mean([r["hit"] for r in ans]),
        "mrr": _mean([r["rr"] for r in ans]),
        "keyword_coverage": _mean([r["keyword_coverage"] for r in ans]),
        "faithfulness": _mean([r["faithfulness"] for r in answered]),
        "answer_relevance": _mean([r["answer_relevance"] for r in answered]),
        "context_relevance": _mean([r["context_relevance"] for r in answered]),
        "abstention_accuracy": _mean([float(r["abstained"]) for r in unans]),
        "false_abstention_rate": _mean([float(r["abstained"]) for r in ans]),
        "latency_p50_ms": round(percentile(lat, 50), 2),
        "latency_p95_ms": round(percentile(lat, 95), 2),
        "embedder": pipeline.embedder.name,
        "llm": pipeline.llm.name,
    }
    return {"summary": summary, "items": items}


def to_markdown(report: dict) -> str:
    s = report["summary"]
    lines = ["| Metric | Value |", "|---|---|"]
    for key, value in s.items():
        lines.append(f"| {key} | {value} |")
    return "\n".join(lines)
