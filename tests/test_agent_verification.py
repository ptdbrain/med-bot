from app.agent.composer import AnswerComposer, compose_answer
from app.agent.verifier import CitedClaim, verify_answer, verify_claims
from app.safety.policy import MEDICAL_DISCLAIMER


def trace():
    return {
        "evidence_ids": ["chunk-1", "chunk-2"],
        "tool_results": [
            {"source_ids": ["chunk-1"], "observation": {"text": "Vitamin D supports calcium absorption."}},
            {"source_ids": ["chunk-2"], "observation": {"text": "Calcium is needed for bone mineralization."}},
        ],
    }


def test_valid_claims_preserve_all_source_ids():
    result = verify_claims(
        [
            CitedClaim("Vitamin D supports calcium absorption", ["chunk-1"]),
            CitedClaim("Calcium is needed for bone mineralization", ["chunk-2"]),
        ],
        trace(),
    )
    assert result.valid
    assert result.allowed_source_ids == {"chunk-1", "chunk-2"}


def test_unknown_claim_source_is_rejected():
    result = verify_claims([CitedClaim("Unsupported", ["missing"])], trace())
    assert not result.valid
    assert result.invalid_source_ids == {"missing"}


def test_claim_must_overlap_evidence_when_spans_are_available():
    result = verify_claims(
        [CitedClaim("Magnesium treats insomnia", ["chunk-1"])],
        trace(),
        evidence_spans={"chunk-1": "Vitamin D supports calcium absorption."},
    )
    assert not result.valid
    assert result.unsupported_claims == ["Magnesium treats insomnia"]


def test_answer_citations_must_be_allowed_and_disclaimer_present():
    result = verify_answer(
        "Vitamin D supports calcium absorption [chunk-1].\n\n" + MEDICAL_DISCLAIMER,
        [CitedClaim("Vitamin D supports calcium absorption", ["chunk-1"])],
        trace(),
    )
    assert result.valid


def test_composer_abstains_when_claims_are_ungrounded():
    answer = compose_answer("What does it do?", [CitedClaim("Invented fact", ["missing"])], trace())
    assert "Tôi chưa tìm thấy" in answer
    assert MEDICAL_DISCLAIMER in answer


def test_composer_emergency_precedes_retrieval_and_keeps_disclaimer():
    answer = compose_answer("Tôi đang đau ngực, cần làm gì?", [], trace())
    assert "cấp cứu" in answer.lower()
    assert MEDICAL_DISCLAIMER in answer


def test_composer_rejects_diagnosis_or_prescription_language():
    composer = AnswerComposer()
    answer = composer.compose(
        "Tôi bị bệnh gì?",
        [CitedClaim("Bạn mắc bệnh X", ["chunk-1"])],
        trace(),
    )
    assert "không thể chẩn đoán" in answer.lower()
    assert MEDICAL_DISCLAIMER in answer


def test_composer_adds_required_heading_for_study_guide():
    answer = compose_answer(
        "Explain",
        [CitedClaim("Vitamin D supports calcium absorption", ["chunk-1"])],
        trace(),
        answer_style="study_guide",
    )
    assert "Tóm tắt" in answer
    assert "[chunk-1]" in answer
    assert MEDICAL_DISCLAIMER in answer


def test_declared_source_without_text_is_not_proof():
    result = verify_claims([CitedClaim("Invented fact", ["c1"])], {"evidence_ids": ["c1"], "tool_results": []})
    assert not result.valid


def test_shared_keyword_is_not_enough_to_verify_a_claim():
    assert not verify_claims([CitedClaim("Vitamin D cures insomnia", ["chunk-1"])], trace()).valid


def test_unsupported_answer_cannot_borrow_a_valid_claims_citation():
    answer = "Vitamin D cures insomnia [chunk-1].\n\n" + MEDICAL_DISCLAIMER
    valid_claim = CitedClaim("Vitamin D supports calcium absorption", ["chunk-1"])
    assert not verify_answer(answer, [valid_claim], trace()).valid


def test_failed_tool_results_cannot_supply_provenance():
    proof = trace()
    for tool in proof["tool_results"]:
        tool["ok"] = False
    assert not verify_claims([CitedClaim("Vitamin D supports calcium absorption", ["chunk-1"])], proof).valid
