"""FastAPI service: /health, /ingest, /query, /evaluate, /metrics."""
from __future__ import annotations

import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request

from . import __version__
from .config import get_settings
from .embeddings import get_embedder
from .evaluation import evaluate, load_eval_set
from .llm import build_llm
from .observability import Metrics
from .rag import RAGPipeline
from .schemas import EvaluateRequest, IngestRequest, QueryRequest
from .vectorstore import VectorStore

EVAL_SET_PATH = "data/eval_set.json"


def build_pipeline() -> RAGPipeline:
    settings = get_settings()
    embedder = get_embedder(settings.embedding_provider, settings.embedding_model)
    llm = build_llm(settings.llm_provider, settings.llm_model)
    store = VectorStore.load(settings.index_dir)
    pipeline = RAGPipeline(settings, embedder, llm, store=store, metrics=Metrics())
    if len(store) == 0 and Path(settings.docs_dir).exists():  # first boot: index the bundled sample docs
        pipeline.ingest_directory(settings.docs_dir)
        pipeline.save()
    return pipeline


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.pipeline = build_pipeline()  # load the index once, at startup
    app.state.started = time.time()
    yield


app = FastAPI(title="RAG & LLM Evaluation Platform", version=__version__, lifespan=lifespan)


@app.middleware("http")
async def add_request_telemetry(request: Request, call_next):
    request_id = request.headers.get("x-request-id", uuid.uuid4().hex[:12])
    start = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - start) * 1000
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Process-Time-ms"] = f"{elapsed_ms:.2f}"
    pipeline: RAGPipeline | None = getattr(request.app.state, "pipeline", None)
    if pipeline:
        pipeline.metrics.observe(f"http:{request.url.path}", elapsed_ms)
    return response


@app.get("/health")
def health(request: Request) -> dict[str, object]:
    p: RAGPipeline = request.app.state.pipeline
    return {
        "status": "ok",
        "version": __version__,
        "uptime_s": round(time.time() - request.app.state.started, 1),
        "indexed_chunks": len(p.store),
        "documents": p.store.doc_ids,
        "embedder": p.embedder.name,
        "llm": p.llm.name,
    }


@app.post("/ingest")
def ingest(body: IngestRequest, request: Request) -> dict[str, object]:
    p: RAGPipeline = request.app.state.pipeline
    counts = {d.doc_id: p.ingest_document(d.doc_id, d.text) for d in body.documents}
    p.save()
    return {"chunks_added": counts, "total_chunks": len(p.store)}


@app.post("/query")
def query(body: QueryRequest, request: Request) -> dict[str, object]:
    p: RAGPipeline = request.app.state.pipeline
    if len(p.store) == 0:
        raise HTTPException(status_code=409, detail="Index is empty. POST documents to /ingest first.")
    return p.answer(body.question, k=body.k, history=body.history).to_dict()


@app.post("/evaluate")
def run_evaluation(body: EvaluateRequest, request: Request) -> dict[str, object]:
    p: RAGPipeline = request.app.state.pipeline
    if len(p.store) == 0:
        raise HTTPException(status_code=409, detail="Index is empty. POST documents to /ingest first.")
    cases = [c.model_dump() for c in body.cases] if body.cases else load_eval_set(EVAL_SET_PATH)
    return evaluate(p, cases, k=body.k, use_llm_judge=body.use_llm_judge)


@app.get("/metrics")
def metrics(request: Request) -> dict[str, object]:
    return request.app.state.pipeline.metrics.snapshot()
