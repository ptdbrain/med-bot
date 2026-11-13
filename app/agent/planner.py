"""Small deterministic plans; no model-generated commands are executed."""

from __future__ import annotations

import re
from typing import Protocol

from app.agent.schemas import AgentPlan, PlanStep
from app.retrieval.vector_store import normalize_text


class Planner(Protocol):
    def plan(self, question: str) -> AgentPlan: ...


def comparison_queries(question: str) -> list[str]:
    text = re.sub(r"^(?:hãy\s+|hay\s+)?(?:so sánh|so sanh|compare)\s+", "", question, flags=re.IGNORECASE)
    text = re.sub(r"\s+(?:từ nhiều nguồn|tu nhieu nguon|from multiple sources)[.!?]*$", "", text, flags=re.IGNORECASE)
    parts = re.split(r"\s+(?:và|va|với|voi|and|versus|vs\.?)\s+", text, maxsplit=1, flags=re.IGNORECASE)
    return (
        [part.strip(" ?.!,") for part in parts]
        if len(parts) == 2 and all(part.strip() for part in parts)
        else [question, question]
    )


class AgentPlanner:
    def plan(self, question: str) -> AgentPlan:
        normalized = normalize_text(question)
        if any(term in normalized for term in ("so sanh", "nhieu nguon", "tong hop", "compare")):
            left, right = comparison_queries(question)
            return AgentPlan(
                goal=question,
                answer_style="comparison",
                steps=[
                    PlanStep(
                        id="retrieve-a",
                        tool="retrieve",
                        arguments={"query": left, "mode": "hybrid"},
                        purpose="Tìm bằng chứng cho vế thứ nhất",
                    ),
                    PlanStep(
                        id="retrieve-b",
                        tool="retrieve",
                        arguments={"query": right, "mode": "hybrid"},
                        purpose="Tìm bằng chứng cho vế thứ hai",
                    ),
                    PlanStep(
                        id="compare",
                        tool="compare_sources",
                        arguments={"question": question},
                        purpose="Đối chiếu đoạn trích từ các nguồn",
                        depends_on=["retrieve-a", "retrieve-b"],
                    ),
                    PlanStep(
                        id="answer",
                        tool="summarize_evidence",
                        arguments={"question": question},
                        purpose="Tổng hợp có dẫn nguồn",
                        depends_on=["compare"],
                    ),
                ],
            )
        style = (
            "study_guide" if any(term in normalized for term in ("on tap", "study guide", "de cuong")) else "definition"
        )
        steps = []
        if any(term in normalized for term in ("liet ke tai lieu", "review sources", "kiem tra nguon")):
            style = "source_review"
            steps.append(
                PlanStep(id="documents", tool="search_documents", arguments={}, purpose="Xem thư viện học liệu")
            )
        steps.extend(
            [
                PlanStep(
                    id="retrieve",
                    tool="retrieve",
                    arguments={"query": question, "mode": "hybrid"},
                    purpose="Tìm ngữ cảnh liên quan",
                ),
                PlanStep(
                    id="answer",
                    tool="summarize_evidence",
                    arguments={"question": question},
                    purpose="Trả lời từ bằng chứng",
                    depends_on=["retrieve"],
                ),
            ]
        )
        return AgentPlan(goal=question, steps=steps, answer_style=style)


class StructuredPlanProvider(Protocol):
    def generate_plan(self, question: str, schema: dict) -> str: ...


class StructuredPlanner:
    """Validate provider JSON against exactly the same read-only plan policy."""

    def __init__(self, provider: StructuredPlanProvider):
        self.provider = provider

    def plan(self, question: str) -> AgentPlan:
        from app.agent.policy import validate_plan

        body = self.provider.generate_plan(question, AgentPlan.model_json_schema())
        if not isinstance(body, str) or len(body) > 64000:
            raise ValueError("invalid structured planner response")
        return validate_plan(AgentPlan.model_validate_json(body))
