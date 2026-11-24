"""Strict tool inputs and immutable snapshots passed to server-owned tools."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import Field, ValidationError, field_validator

from app.agent.schemas import EvidenceSource, StrictModel, ToolResult


class RetrieveArgs(StrictModel):
    query: str = Field(min_length=1, max_length=4000)
    mode: Literal["naive", "hybrid", "rerank", "parent_child", "multi_query", "corrective"] = "hybrid"
    top_k: int = Field(default=5, ge=1, le=8, strict=True)

    @field_validator("query")
    @classmethod
    def nonblank(cls, value):
        if not value.strip():
            raise ValueError("query is blank")
        return value.strip()


class SearchDocumentsArgs(StrictModel):
    query: str = Field(default="", max_length=4000)
    doc_ids: list[str] = Field(default_factory=list, max_length=20)


class CompareArgs(StrictModel):
    question: str = Field(default="", max_length=20000)
    source_ids: list[str] = Field(default_factory=list, max_length=16)


class SummarizeArgs(StrictModel):
    question: str = Field(default="Summarize the selected evidence", max_length=20000)
    evidence_ids: list[str] = Field(default_factory=list, max_length=16)
    max_tokens: int = Field(default=1024, ge=1, le=4096, strict=True)


INPUT_MODELS = {
    "retrieve": RetrieveArgs,
    "search_documents": SearchDocumentsArgs,
    "compare_sources": CompareArgs,
    "summarize_evidence": SummarizeArgs,
}


def _never() -> bool:
    return False


@dataclass(frozen=True)
class ToolContext:
    step_id: str
    max_result_chars: int = 16000
    evidence: dict[str, EvidenceSource] = field(default_factory=dict)
    # True once the caller gave up (time limit or cancellation): make no further provider call.
    is_abandoned: Callable[[], bool] = _never


class AgentTool(ABC):
    name: str
    side_effect: bool = False
    timeout_seconds: float = 10.0
    max_result_chars: int = 16000

    @abstractmethod
    def run(self, arguments: dict[str, Any], context: ToolContext) -> ToolResult: ...

    def invoke(self, step_id: str, arguments: dict[str, Any], evidence=None, is_abandoned=None) -> ToolResult:
        try:
            args = INPUT_MODELS[self.name].model_validate(arguments).model_dump()
            context = ToolContext(step_id, self.max_result_chars, evidence or {}, is_abandoned or _never)
            return self.run(args, context)
        except (ValidationError, ValueError, KeyError, TypeError):
            return ToolResult(step_id=step_id, tool_name=self.name, ok=False, error_code="invalid_tool_arguments")
