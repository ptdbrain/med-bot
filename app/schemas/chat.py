from __future__ import annotations

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1)
    rag_mode: str = "naive"
    top_k: int = Field(default=5, ge=1, le=20)


class Source(BaseModel):
    chunk_id: str
    title: str
    source_path: str
    source_type: str
    score: float
    page_number: int | None = None
    section_title: str | None = None
    # Added for the evidence view: open the cited document (GET /documents/{doc_id}/raw) at its printed page label.
    doc_id: str | None = None
    page_label: str | None = None
    # Citation number in the answer ([n]), the revision cited, and the text actually given to the model.
    source_id: int | None = None
    revision_id: str | None = None
    quote: str | None = None


class ChatResponse(BaseModel):
    answer: str
    sources: list[Source] = Field(default_factory=list)
    retrieved_chunks: list[dict] = Field(default_factory=list)
    mode_used: str = "naive"
    safety_warning: str | None = None
    context: dict | None = None
    # Answer gate result: {status: valid|repaired|failed, errors, attempts, trace_id}.
    validation: dict | None = None
    # Stage timings, model calls, tokens and estimated cost; never the question or the answer text.
    trace: dict | None = None
