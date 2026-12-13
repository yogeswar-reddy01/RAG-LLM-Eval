import numpy as np

from rag_platform.bm25 import BM25
from rag_platform.embeddings import HashingEmbedder
from rag_platform.retrieval import reciprocal_rank_fusion
from rag_platform.text_utils import tokenize

from helpers import make_pipeline


def test_embedder_is_normalised_and_deterministic():
    e = HashingEmbedder()
    a = e.embed(["reciprocal rank fusion"])
    b = e.embed(["reciprocal rank fusion"])
    assert np.allclose(a, b)
    assert abs(float(np.linalg.norm(a[0])) - 1.0) < 1e-5


def test_bm25_prefers_matching_document():
    docs = [tokenize(t) for t in ["cats and dogs", "vector search with embeddings", "docker health checks"]]
    scores = BM25(docs).scores(tokenize("embedding vector"))
    assert int(np.argmax(scores)) == 1


def test_rrf_rewards_agreement_across_rankings():
    fused = reciprocal_rank_fusion([[1, 2, 3], [3, 1, 4]])
    ranked = sorted(fused, key=fused.get, reverse=True)
    assert ranked[0] == 1 and set(ranked) == {1, 2, 3, 4}


def test_hybrid_retrieval_finds_expected_document():
    p = make_pipeline()
    resp = p.answer("How does reciprocal rank fusion merge dense and lexical results?")
    assert resp.retrieved_doc_ids[0] == "hybrid_search_and_fusion"


def test_reingest_replaces_chunks():
    p = make_pipeline()
    before = len(p.store)
    p.ingest_document("rag_overview", "# New\n\nOnly one short paragraph.")
    assert len(p.store) < before
    assert sum(c.doc_id == "rag_overview" for c in p.store.chunks) == 1


def test_store_roundtrip(tmp_path=None):
    import tempfile

    from rag_platform.vectorstore import VectorStore

    p = make_pipeline()
    with tempfile.TemporaryDirectory() as d:
        p.store.save(d)
        loaded = VectorStore.load(d)
    assert len(loaded) == len(p.store)
    assert np.allclose(loaded.matrix, p.store.matrix)
