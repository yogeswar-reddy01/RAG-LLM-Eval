from pathlib import Path

from rag_platform.config import Settings
from rag_platform.embeddings import HashingEmbedder
from rag_platform.llm import ExtractiveLLM
from rag_platform.rag import RAGPipeline

ROOT = Path(__file__).resolve().parent.parent


def make_pipeline() -> RAGPipeline:
    p = RAGPipeline(Settings(), HashingEmbedder(), ExtractiveLLM())
    p.ingest_directory(str(ROOT / "data" / "docs"))
    return p
