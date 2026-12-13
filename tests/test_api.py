import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from rag_platform.main import app  # noqa: E402


def test_api_end_to_end():
    with TestClient(app) as client:  # runs lifespan -> indexes bundled docs
        h = client.get("/health").json()
        assert h["status"] == "ok" and h["indexed_chunks"] > 0

        r = client.post("/query", json={"question": "What is reciprocal rank fusion?"})
        assert r.status_code == 200
        body = r.json()
        assert body["sources"] and "X-Process-Time-ms" in r.headers

        assert client.post("/query", json={"question": "hi"}).status_code == 422  # too short

        ing = client.post("/ingest", json={"documents": [{"doc_id": "note", "text": "# Note\n\nZebras sleep standing up."}]})
        assert ing.status_code == 200

        m = client.get("/metrics").json()
        assert m["counters"]["queries"] >= 1
