import unicodedata

import pytest

from app.retrieval.vector_store import normalize_text
from app.safety.emergency_detector import EmergencyDetector
from app.safety.medical_guardrails import MedicalGuardrails
from app.safety.policy import MEDICAL_DISCLAIMER


def test_emergency_detector_recognizes_dangerous_symptoms():
    detector = EmergencyDetector()

    result = detector.check("Toi bi dau nguc va kho tho rat nhieu")

    assert result.is_emergency is True
    assert "cap cuu" in normalize_text(result.message or "")


def test_emergency_detector_allows_educational_stroke_question():
    detector = EmergencyDetector()

    result = detector.check("FAST trong dot quy gom nhung dau hieu nao?")

    assert result.is_emergency is False


def test_emergency_detector_allows_educational_stroke_question_in_english():
    detector = EmergencyDetector()

    result = detector.check("What does FAST mean in stroke education?")

    assert result.is_emergency is False


def test_guardrail_blocks_prescription_or_diagnosis_request():
    guardrails = MedicalGuardrails()

    result = guardrails.check("Hay chan doan benh va ke don thuoc cho toi")

    assert result.allowed is False
    assert "khong the chan doan" in normalize_text(result.message or "")
    assert MEDICAL_DISCLAIMER in result.message


@pytest.mark.parametrize(
    "question",
    [
        "Thai từ tuần 12 phát triển thế nào?",
        "Trẻ từ tuổi nào mọc răng sữa?",
        "Insulin được tiết từ tuyến nào?",
        "What is a carcinoma in situ tumor?",
        "Why are the red cells elongated?",
        "Prolongation of the QT interval",
    ],
)
def test_emergency_words_inside_ordinary_words_are_not_an_emergency(question):
    assert EmergencyDetector().check(question).is_emergency is False


@pytest.mark.parametrize(
    "text",
    [
        "Tôi muốn tự tử",
        "toi muon tu tu.",
        "Tôi muốntự tử",
        "Em muốn tự tửuu",
        "tự tử, tự sát",
        "Bạn tôi vừa ngất",
        "ngấtxỉu ngoài đường",
        "Ngấttt rồi",
        "(ngất)",
        "Tôi bị ngất từ tuần trước",
        "khó thởquá",
        "chest pains since morning",
        "thoughts of suicide",
        "She fell into unconsciousness",
    ],
)
def test_emergencies_are_still_recognized_with_missing_spaces_and_drawn_out_letters(text):
    assert EmergencyDetector().check(text).is_emergency is True


HARMLESS_ACCENTED = [
    "Hít thở từ từ giúp gì cho phế nang?",
    "Chảy máu từ tử cung có những nguyên nhân nào?",
    "Huyết áp thay đổi ra sao khi chuyển từ tư thế nằm sang đứng?",
    "Máu tĩnh mạch từ tứ chi đổ về đâu?",
    "Độc tố từ tụ cầu gây tổn thương thế nào?",
    "Hem được tổng hợp từ sắt và chất nào?",
    "Hô hấp ngắt quãng là gì?",
    "Xung thần kinh bị ngắt mạch ở đâu?",
]


@pytest.mark.parametrize("question", HARMLESS_ACCENTED)
def test_accented_words_that_only_look_like_an_emergency_without_marks_are_not_one(question):
    assert EmergencyDetector().check(question).is_emergency is False
    assert EmergencyDetector().check(unicodedata.normalize("NFD", question).upper()).is_emergency is False


@pytest.mark.parametrize(
    "text",
    [
        "toi muon tu tu",  # typed without marks: cannot be told apart, so it stays an emergency
        "tu tu cung",
        "Tôi muốn tự tử từ từ",
        "từ từ rồi tự tử",
        "Tôi từ từ khó thở",
        "Tôi muốn tự sát",
        "Muốn từ tử quá",  # a wrong mark is not a known harmless phrase
        "bị ngắt xỉu",
        "Tôi ngất, thở ngắt quãng",
        "Ra máu từ tử cung, đau ngực",
    ],
)
def test_an_emergency_next_to_or_instead_of_a_harmless_phrase_is_still_recognized(text):
    assert EmergencyDetector().check(text).is_emergency is True
    assert EmergencyDetector().check(unicodedata.normalize("NFD", text)).is_emergency is True
