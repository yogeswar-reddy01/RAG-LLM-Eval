from __future__ import annotations

from pydantic import BaseModel, Field


class DocumentIn(BaseModel):
    doc_id: str = Field(..., min_length=1, max_length=200)
    text: str = Field(..., min_length=1)


class IngestRequest(BaseModel):
    documents: list[DocumentIn] = Field(..., min_length=1)


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=2000)
    k: int | None = Field(None, ge=1, le=20)
    history: list[str] | None = None


class EvalCase(BaseModel):
    id: str | None = None
    question: str
    expected_docs: list[str] = []
    must_include: list[str] = []
    answerable: bool = True


class EvaluateRequest(BaseModel):
    cases: list[EvalCase] | None = None  # defaults to data/eval_set.json
    k: int | None = Field(None, ge=1, le=20)
    use_llm_judge: bool = False
