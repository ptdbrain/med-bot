from __future__ import annotations

from pydantic import BaseModel, Field


class RetrievedChunk(BaseModel):
    chunk_id: str
    text: str
    score: float
    metadata: dict
    signals: dict[str, float] = Field(default_factory=dict)
    # Why this chunk is (not) accepted as evidence: {accepted, reasons, scores}.
    relevance: dict | None = None


class RetrievalResponse(BaseModel):
    query: str
    mode: str = "naive"
    results: list[RetrievedChunk] = Field(default_factory=list)
    # Dense/sparse query forms, language, entities and per-branch candidate counts (diagnostics, not scores).
    query_info: dict | None = None
    # Policy (thresholds, calibration_status) and candidates rejected by the relevance gate.
    relevance: dict | None = None
