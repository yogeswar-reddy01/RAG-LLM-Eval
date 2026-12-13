import json
from pathlib import Path

from rag_platform.evaluation import (evaluate, faithfulness_lexical, keyword_coverage,
                                     load_eval_set, reciprocal_rank)

from helpers import ROOT, make_pipeline


def test_reciprocal_rank():
    assert reciprocal_rank(["a", "b", "c"], ["b"]) == 0.5
    assert reciprocal_rank(["a"], ["z"]) == 0.0


def test_keyword_coverage_is_stem_aware():
    assert keyword_coverage("Chunks overlap by 20 words", ["chunk overlap"]) == 1.0
    assert keyword_coverage("nothing here", ["chunk overlap"]) == 0.0


def test_faithfulness_detects_unsupported_claims():
    ctx = ["Reciprocal rank fusion merges ranked lists using ranks."]
    assert faithfulness_lexical("Reciprocal rank fusion merges ranked lists. [1]", ctx) == 1.0
    assert faithfulness_lexical("Quantum computers factor primes exponentially faster.", ctx) == 0.0


def test_quality_gates_on_bundled_eval_set():
    """Regression gate: retrieval and abstention must not silently degrade."""
    report = evaluate(make_pipeline(), load_eval_set(str(ROOT / "data" / "eval_set.json")))
    s = report["summary"]
    assert s["hit_rate@k"] >= 0.9
    assert s["mrr"] >= 0.7
    assert s["abstention_accuracy"] == 1.0
    assert s["false_abstention_rate"] <= 0.1
    json.dumps(report)  # report must be JSON-serialisable
