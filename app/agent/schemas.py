"""Typed, bounded contracts for the read-only study agent."""

from __future__ import annotations

import time
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

ToolName = Literal["retrieve", "search_documents", "compare_sources", "summarize_evidence"]
AnswerStyle = Literal["definition", "comparison", "study_guide", "source_review"]


EXACT_SPAN_METHOD = "source-id-and-exact-span; not semantic entailment"


def verification_method(verifier: str | None) -> str:
    """How this run's claims were checked, in words that do not promise more than the check gives."""
    if verifier in {None, "extractive"}:
        return EXACT_SPAN_METHOD
    return f"source-id-and-claim-support by {verifier}; an automated judgement, not a medical review"


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class LearningPreferences(StrictModel):
    preferred_style: Literal["definition", "study_guide", "source_review"] = "definition"
    language: Literal["vi"] = "vi"


class AgentRequest(StrictModel):
    question: str = Field(min_length=1, max_length=20000)
    session_id: str | None = Field(default=None, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    max_steps: int = Field(default=4, ge=1, le=8, strict=True)
    max_tool_calls: int = Field(default=8, ge=1, le=16, strict=True)
    max_context_tokens: int = Field(default=6000, ge=500, le=16000, strict=True)
    # A local model needs tens of seconds per answer on CPU (draft, one verdict per claim, at most one repair).
    max_duration_seconds: float = Field(default=120.0, ge=0.1, le=120.0)
    require_confirmation_for_external_sources: bool = True
    preferences: LearningPreferences | None = None
    remember_preferences: bool = False
    idempotency_key: str | None = Field(default=None, max_length=128, pattern=r"^[A-Za-z0-9_.:-]+$")

    @field_validator("question")
    @classmethod
    def nonblank_question(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question must not be blank")
        return value.strip()

    @model_validator(mode="after")
    def preferences_require_session(self):
        if self.remember_preferences and (not self.session_id or self.preferences is None):
            raise ValueError("remember_preferences requires session_id and explicit preferences")
        return self


class PlanStep(StrictModel):
    id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    tool: ToolName
    arguments: dict[str, Any] = Field(default_factory=dict)
    purpose: str = Field(min_length=1, max_length=1000)
    depends_on: list[str] = Field(default_factory=list, max_length=8)


class AgentPlan(StrictModel):
    goal: str = Field(min_length=1, max_length=20000)
    steps: list[PlanStep] = Field(min_length=1, max_length=8)
    answer_style: AnswerStyle


class EvidenceMetadata(StrictModel):
    doc_id: str = ""
    title: str = ""
    source_path: str = ""
    source_type: str = ""
    page_number: int | None = None
    section_title: str | None = None


class EvidenceSource(StrictModel):
    chunk_id: str = Field(min_length=1, max_length=160, pattern=r"^[A-Za-z0-9_.:-]+$")
    text: str = Field(min_length=1, max_length=12000)
    score: float = 0.0
    metadata: EvidenceMetadata = Field(default_factory=EvidenceMetadata)
    truncated: bool = False

    def to_search_result(self):
        from app.schemas.document import Chunk, ChunkMetadata, SearchResult

        metadata = ChunkMetadata(**self.metadata.model_dump(), created_at="", hash=self.chunk_id)
        return SearchResult(Chunk(self.chunk_id, self.text, metadata), self.score)


class ToolResult(StrictModel):
    step_id: str
    tool_name: ToolName | None = None
    ok: bool
    observation: dict[str, Any] = Field(default_factory=dict)
    source_ids: list[str] = Field(default_factory=list, max_length=32)
    error_code: str | None = None
    duration_ms: int = 0


class AgentTrace(StrictModel):
    trace_id: str = Field(default_factory=lambda: uuid4().hex)
    session_id: str | None = None
    status: Literal[
        "planned", "running", "interrupted", "awaiting_confirmation", "completed", "blocked", "failed", "cancelled"
    ] = "planned"
    plan: AgentPlan | None = None
    tool_results: list[ToolResult] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    budget: dict[str, int] = Field(default_factory=dict)
    errors: list[str] = Field(default_factory=list)
    version: int = 0
    completed_step_ids: list[str] = Field(default_factory=list)
    current_step_id: str | None = None
    created_at: float = Field(default_factory=time.time)
    updated_at: float = Field(default_factory=time.time)
    expires_at: float | None = None
    learning_preferences: dict[str, str] = Field(default_factory=dict)
    step_count: int = 0
    tool_call_count: int = 0

    @classmethod
    def new(cls, *, session_id=None, plan=None, budget=None):
        return cls(session_id=session_id, plan=plan, budget=budget or {}, status="running")

    def fail(self, code: str, *, blocked: bool = False) -> None:
        self.status = "blocked" if blocked else "failed"
        self.errors.append(code)

    def complete(self) -> None:
        self.status = "completed"


class AgentSource(StrictModel):
    chunk_id: str
    title: str
    source_path: str
    source_type: str
    score: float
    page_number: int | None = None
    section_title: str | None = None


class PendingAction(StrictModel):
    action_id: str
    kind: Literal["ingest_url"] = "ingest_url"
    url: str
    reason: str
    scope: str
    plan_hash: str
    expires_at: float
    confirmation_token: str
    enabled: bool


class SourceProposalRequest(StrictModel):
    url: str = Field(min_length=1, max_length=2048)
    request: AgentRequest


class ConfirmationRequest(StrictModel):
    token: str = Field(min_length=1, max_length=4096)
    plan_hash: str = Field(min_length=64, max_length=64, pattern=r"^[a-f0-9]+$")
    approve: bool


class AgentRunResponse(StrictModel):
    answer: str
    trace: AgentTrace
    sources: list[AgentSource] = Field(default_factory=list)
    safety_warning: str | None = None
    pending_action: PendingAction | None = None
    verification_method: str = EXACT_SPAN_METHOD
