from rag_platform.query_transform import expand_queries, rewrite_query
from rag_platform.llm import ExtractiveLLM

from helpers import make_pipeline


def test_rule_based_rewrite_strips_filler_and_expands_abbreviations():
    out = rewrite_query(ExtractiveLLM(), "Can you please tell me what RAG is?")
    assert out.lower().startswith("what rag is")
    assert "retrieval augmented generation" in out


def test_expand_queries_dedupes_and_keeps_primary_first():
    qs = expand_queries(ExtractiveLLM(), "chunk overlap size", n=3)
    assert qs[0] == "chunk overlap size"
    assert len({q.lower() for q in qs}) == len(qs)


def test_answer_has_citations_and_sources():
    resp = make_pipeline().answer("How much overlap should neighbouring chunks have?")
    assert not resp.abstained
    assert "[1]" in resp.answer
    assert resp.sources and resp.sources[0]["doc_id"] == "chunking_strategies"
    assert set(resp.stage_latency_ms) >= {"rewrite", "expand", "retrieve", "generate"}


def test_out_of_scope_question_abstains():
    resp = make_pipeline().answer("What is the capital of France?")
    assert resp.abstained
    assert resp.sources == []
    assert resp.answer.startswith("I don't know")


def test_metrics_are_recorded():
    p = make_pipeline()
    p.answer("What is faithfulness in RAG evaluation?")
    snap = p.metrics.snapshot()
    assert snap["counters"]["queries"] == 1
    assert snap["latency"]["total"]["count"] == 1
