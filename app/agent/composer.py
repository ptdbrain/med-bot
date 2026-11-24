from __future__ import annotations

from app.agent.verifier import CitedClaim, verify_answer, verify_claims
from app.llm.mock_llm import INSUFFICIENT_CONTEXT_MESSAGE
from app.safety.medical_guardrails import MedicalGuardrails

HEADINGS = ("1. Câu trả lời ngắn gọn", "2. Giải thích chi tiết", "3. Nguồn đã dùng", "4. Cảnh báo y tế")


class AnswerComposer:
    def __init__(self, guardrails=None):
        self.guardrails = guardrails or MedicalGuardrails()

    def compose(
        self, question: str, claims, trace, *, short_answer="", answer_style="definition", required_headings=None
    ) -> str:
        safety = self.guardrails.check(question)
        if not safety.allowed:
            return safety.message or self.guardrails.with_disclaimer(INSUFFICIENT_CONTEXT_MESSAGE)
        claims = list(claims)
        if not verify_claims(claims, trace).valid:
            return self.guardrails.with_disclaimer(INSUFFICIENT_CONTEXT_MESSAGE)
        labels = {
            "definition": "Tóm tắt",
            "comparison": "So sánh nguồn",
            "study_guide": "Tóm tắt ôn tập",
            "source_review": "Tổng hợp từ tài liệu",
        }
        body = "\n".join(f"- {claim.text} " + " ".join(f"[{key}]" for key in claim.source_ids) for claim in claims)
        ids = list(dict.fromkeys(key for claim in claims for key in claim.source_ids))
        short = short_answer or "các đoạn trích liên quan trong tài liệu."
        answer = (
            f"{HEADINGS[0]}\n{labels.get(answer_style, 'Tóm tắt')}: {short}\n\n"
            f"{HEADINGS[1]}\n{body}\n\n{HEADINGS[2]}\n" + " ".join(f"[{key}]" for key in ids) + f"\n\n{HEADINGS[3]}"
        )
        answer = self.guardrails.with_disclaimer(answer)
        if not verify_answer(answer, claims, trace, required_headings=required_headings or HEADINGS).valid:
            return self.guardrails.with_disclaimer(INSUFFICIENT_CONTEXT_MESSAGE)
        return answer


def compose_answer(question: str, claims: list[CitedClaim], trace, **kwargs):
    return AnswerComposer().compose(question, claims, trace, **kwargs)
