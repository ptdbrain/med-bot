"""Claim support: each claim is checked against the sources it cites; unknown never counts as supported."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.llm.mock_llm import INSUFFICIENT_CONTEXT_MESSAGE
from app.rag.answer_service import AnswerService
from app.rag.context_builder import GenerationContext
from app.rag.support_verifier import (
    ClaimSupport,
    ExtractiveVerifier,
    LLMSupportVerifier,
    VerifierUnavailable,
    supported_answer,
    suspicion_flags,
)
from app.safety.medical_guardrails import MedicalGuardrails
from app.schemas.answer import AnswerDraft, CitedClaim, GenerationResult
from tests.rag_helpers import make_result

ROOT = Path(__file__).resolve().parents[1]
FILTRATION = "Mỗi ngày cầu thận lọc khoảng 180 lít dịch, nhưng chỉ khoảng 1,5 lít được thải thành nước tiểu."
IGG = "IgG là lớp kháng thể duy nhất qua được nhau thai."


def _packed(*texts: str):
    return GenerationContext.unbounded().pack(
        None, "Q?", [make_result(f"c{i}", text) for i, text in enumerate(texts, start=1)]
    )


def _result(short: str, *claims: tuple[str, list[str]]) -> GenerationResult:
    return GenerationResult(AnswerDraft(short, "", [CitedClaim(t, ids) for t, ids in claims]), "stop", {}, None)


class ScriptedLLM:
    def __init__(self, *results):
        self.results = list(results)
        self.calls = []

    def generate_structured(self, question, contexts, *, errors=None):
        self.calls.append(errors)
        return self.results.pop(0)


class FakeJudge:
    """Deterministic judge: verdicts by claim text; records which evidence it was shown."""

    def __init__(self, verdicts: dict[str, str], *, fail: type[Exception] | None = None):
        self.verdicts = verdicts
        self.fail = fail
        self.seen: list[tuple[str, list[str]]] = []

    def judge_support(self, claim, evidence, *, timeout):
        self.seen.append((claim, [source_id for source_id, _ in evidence]))
        if self.fail is not None:
            raise self.fail("judge failed")
        verdict = self.verdicts.get(claim, "unknown")
        return {"verdict": verdict, "evidence_ids": [source_id for source_id, _ in evidence], "reason": "fake"}


def test_unknown_support_does_not_pass_strict_policy():
    result = ClaimSupport("claim-1", "unknown", ["1"], "verifier_timeout")
    assert supported_answer([result], strict=True) is False


def test_lenient_policy_allows_unknown_but_never_unsupported():
    unknown = ClaimSupport("c1", "unknown", ["1"], "not_verbatim")
    unsupported = ClaimSupport("c2", "unsupported", ["1"], "contradicted")
    supported = ClaimSupport("c3", "supported", ["1"], "verbatim")

    assert supported_answer([supported, unknown], strict=False) is True
    assert supported_answer([supported, unsupported], strict=False) is False
    assert supported_answer([], strict=True) is False


@pytest.mark.parametrize(
    ("claim", "evidence", "flag"),
    [
        ("Cầu thận lọc khoảng 18 lít dịch mỗi ngày.", FILTRATION, "number_mismatch"),
        ("Cầu thận lọc khoảng 180 mL dịch mỗi ngày.", FILTRATION, "unit_mismatch"),
        ("IgG không qua được nhau thai.", IGG, "negation_mismatch"),
        ("IgM là lớp kháng thể duy nhất qua được nhau thai.", IGG, "entity_mismatch"),
    ],
)
def test_numbers_units_negation_and_subject_are_flagged_as_suspicions(claim, evidence, flag):
    assert flag in suspicion_flags(claim, evidence)


def test_matching_facts_raise_no_suspicion():
    assert suspicion_flags("Cầu thận lọc khoảng 180 lít dịch mỗi ngày.", FILTRATION) == []


def test_extractive_verifier_supports_only_quotes_of_the_cited_source():
    packed = _packed(FILTRATION, IGG)
    claims = [
        CitedClaim("Mỗi ngày cầu thận lọc khoảng 180 lít dịch", ["1"]),  # quoted from its source
        CitedClaim("Cầu thận lọc khoảng 18 lít dịch mỗi ngày.", ["1"]),  # number changed
        CitedClaim("IgG là lớp kháng thể duy nhất qua được nhau thai.", ["1"]),  # true, but cites the wrong source
        CitedClaim("Thận lọc rất nhiều dịch.", ["1"]),  # paraphrase: cannot be decided by string match
    ]

    results = ExtractiveVerifier().verify(claims, packed)

    assert [r.verdict for r in results] == ["supported", "unknown", "unknown", "unknown"]
    assert "number_mismatch" in results[1].flags
    assert results[2].reason_code == "not_in_cited_source"
    assert all(r.verdict != "supported" for r in results[1:])


def test_llm_verifier_sees_only_the_cited_sources_and_keeps_flags_as_flags():
    packed = _packed(FILTRATION, IGG, "Unrelated text about bones.")
    judge = FakeJudge({"Cầu thận lọc 18 lít mỗi ngày.": "supported"})

    [result] = LLMSupportVerifier(judge, name="fake").verify(
        [CitedClaim("Cầu thận lọc 18 lít mỗi ngày.", ["1"])], packed
    )

    assert judge.seen == [("Cầu thận lọc 18 lít mỗi ngày.", ["1"])]
    # The judge decides; the numeric check only reports a suspicion.
    assert result.verdict == "supported" and "number_mismatch" in result.flags


def test_the_judge_reads_the_short_answer_together_with_the_question():
    packed = _packed(FILTRATION)
    claim = "Mỗi ngày cầu thận lọc khoảng 180 lít dịch"
    question = "Mỗi ngày bao nhiêu lít\nđược thải thành nước tiểu [2]?"
    judge = FakeJudge({})
    llm = ScriptedLLM(_result("Khoảng 180 lít [1].", (claim, ["1"])), _result("Khoảng 180 lít [1].", (claim, ["1"])))

    AnswerService(llm, MedicalGuardrails(), verifier=LLMSupportVerifier(judge, name="fake")).answer(question, packed)

    # Alone, "180 lít" is in the source; only the question shows that it answers something else. One line, and no
    # bracketed number that could pose as a source.
    asked = "Câu hỏi: Mỗi ngày bao nhiêu lít được thải thành nước tiểu (2)? Trả lời: Khoảng 180 lít"
    assert judge.seen[0][0].rstrip(" .") == asked
    assert judge.seen[1] == (claim, ["1"])  # a claim must stand on its own


def test_the_question_never_reaches_the_flags_or_the_extractive_check():
    packed = _packed(FILTRATION)
    claim = CitedClaim(
        "Mỗi ngày cầu thận lọc khoảng 180 lít dịch", ["1"], "short-answer", "Có phải không, 55 mL hay IgG?"
    )
    plain = CitedClaim(claim.text, ["1"], "short-answer")

    [extractive] = ExtractiveVerifier().verify([claim], packed)
    [judged] = LLMSupportVerifier(FakeJudge({}), name="fake").verify([claim], packed)
    [without] = LLMSupportVerifier(FakeJudge({}), name="fake").verify([plain], packed)

    assert extractive.verdict == "supported"
    assert judged.flags == without.flags


def test_verifier_timeout_is_unknown_and_an_outage_is_a_stage_error():
    packed = _packed(FILTRATION)
    claim = CitedClaim("Mỗi ngày cầu thận lọc khoảng 180 lít dịch", ["1"])

    [timed_out] = LLMSupportVerifier(FakeJudge({}, fail=TimeoutError), name="fake").verify([claim], packed)
    assert timed_out.verdict == "unknown" and timed_out.reason_code == "verifier_timeout"

    from app.llm.base import LLMUnavailable

    with pytest.raises(VerifierUnavailable):
        LLMSupportVerifier(FakeJudge({}, fail=LLMUnavailable), name="fake").verify([claim], packed)


def test_unsupported_claims_are_dropped_within_the_single_repair_budget():
    packed = _packed(FILTRATION, IGG)
    llm = ScriptedLLM(
        _result(
            "Mỗi ngày cầu thận lọc khoảng 180 lít dịch [1].",
            ("Mỗi ngày cầu thận lọc khoảng 180 lít dịch", ["1"]),
            ("Thận lọc 18 lít mỗi ngày.", ["1"]),
        )
    )

    output = AnswerService(llm, MedicalGuardrails(), verifier=ExtractiveVerifier()).answer("Q?", packed)

    assert len(llm.calls) == 1  # dropping a claim is the repair; no second generation
    assert output.validation["status"] == "repaired" and output.validation["dropped_claims"] == ["claim-2"]
    assert "18 lít" not in output.answer and "180 lít" in output.answer
    support = output.validation["support"]
    assert support["verifier"] == "extractive" and support["policy"] == "strict"
    assert [claim["verdict"] for claim in support["claims"]] == ["supported", "supported"]


def test_model_text_that_no_check_covers_is_never_shown():
    packed = _packed(FILTRATION)
    claim = "Mỗi ngày cầu thận lọc khoảng 180 lít dịch"
    draft = AnswerDraft(f"{claim} [1].", "Suy thận cấp luôn cần lọc máu ngay.", [CitedClaim(claim, ["1"])])

    for verifier in (ExtractiveVerifier(), None):
        llm = ScriptedLLM(GenerationResult(draft, "stop", {}, None))
        output = AnswerService(llm, MedicalGuardrails(), verifier=verifier).answer("Q?", packed)

        # The lead sentence is not a claim: it has no citation and no support verdict.
        assert output.validation["status"] == "valid" and "180 lít" in output.answer
        assert "lọc máu" not in output.answer


def test_citation_and_support_failures_share_one_repair():
    packed = _packed(FILTRATION)
    llm = ScriptedLLM(
        _result("Tóm tắt [9].", ("Mỗi ngày cầu thận lọc khoảng 180 lít dịch", ["9"])),  # invalid citation
        _result("Thận lọc ít dịch [1].", ("Thận lọc ít dịch.", ["1"])),  # valid IDs, unsupported content
        _result("Mỗi ngày cầu thận lọc khoảng 180 lít dịch [1].", ("Mỗi ngày cầu thận lọc khoảng 180 lít dịch", ["1"])),
    )

    output = AnswerService(llm, MedicalGuardrails(), verifier=ExtractiveVerifier()).answer("Q?", packed)

    assert len(llm.calls) == 2  # never a third generation
    assert output.validation["status"] == "failed" and output.results == []
    assert INSUFFICIENT_CONTEXT_MESSAGE in output.answer
    assert "unverified_short_answer" in output.validation["errors"]


def test_a_failing_claim_is_dropped_after_the_regeneration_too():
    packed = _packed(FILTRATION)
    good = "Mỗi ngày cầu thận lọc khoảng 180 lít dịch"
    llm = ScriptedLLM(
        _result("Tóm tắt [9].", (good, ["9"])),  # invalid citation: the one regeneration is used here
        _result(f"{good} [1].", (good, ["1"]), ("Thận lọc 18 lít mỗi ngày.", ["1"])),  # one claim has a wrong number
    )

    output = AnswerService(llm, MedicalGuardrails(), verifier=ExtractiveVerifier()).answer("Q?", packed)

    assert len(llm.calls) == 2  # dropping needs no model call
    assert output.validation["status"] == "repaired" and output.validation["dropped_claims"] == ["claim-2"]
    assert "180 lít" in output.answer and "18 lít" not in output.answer
    assert [claim["verdict"] for claim in output.validation["support"]["claims"]] == ["supported", "supported"]


def test_nothing_is_shown_after_the_regeneration_when_the_short_answer_or_every_claim_fails():
    packed = _packed(FILTRATION)
    good, wrong = "Mỗi ngày cầu thận lọc khoảng 180 lít dịch", "Thận lọc 18 lít mỗi ngày."
    invalid = _result("Tóm tắt [9].", (good, ["9"]))

    for second in (_result(f"{wrong} [1]", (good, ["1"]), (wrong, ["1"])), _result(f"{good} [1].", (wrong, ["1"]))):
        output = AnswerService(ScriptedLLM(invalid, second), MedicalGuardrails(), verifier=ExtractiveVerifier()).answer(
            "Q?", packed
        )

        assert output.validation["status"] == "failed" and output.results == []
        assert INSUFFICIENT_CONTEXT_MESSAGE in output.answer and "18 lít" not in output.answer


def test_verifier_timeouts_surface_as_a_stage_error_not_as_missing_evidence():
    packed = _packed(FILTRATION)
    claim = ("Mỗi ngày cầu thận lọc khoảng 180 lít dịch", ["1"])
    llm = ScriptedLLM(
        _result("Mỗi ngày cầu thận lọc khoảng 180 lít dịch [1].", claim),
        _result("Mỗi ngày cầu thận lọc khoảng 180 lít dịch [1].", claim),
    )
    verifier = LLMSupportVerifier(FakeJudge({}, fail=TimeoutError), name="fake")

    with pytest.raises(VerifierUnavailable, match="support_verification"):
        AnswerService(llm, MedicalGuardrails(), verifier=verifier).answer("Q?", packed)


def test_demo_chat_reports_extractive_support_for_every_claim(tmp_path):
    from fastapi.testclient import TestClient

    from app.main import create_app
    from tests.rag_helpers import index_settings

    client = TestClient(create_app(index_settings(tmp_path, ingest_worker_enabled=False)))
    client.post(
        "/ingest/file",
        files={"file": ("hb.md", b"# Hemoglobin\n\nHemoglobin carries oxygen in red cells.", "text/markdown")},
    )

    payload = client.post("/chat", json={"question": "Hemoglobin carries oxygen?", "rag_mode": "hybrid"}).json()

    support = payload["validation"]["support"]
    assert support["verifier"] == "extractive" and support["claims"]
    assert all(claim["verdict"] == "supported" for claim in support["claims"])


def test_chat_returns_503_naming_the_stage_when_the_verifier_is_down(tmp_path):
    from fastapi.testclient import TestClient

    from app.llm.base import LLMUnavailable
    from app.main import create_app
    from tests.rag_helpers import index_settings

    app = create_app(index_settings(tmp_path, ingest_worker_enabled=False))
    app.state.rag_service.support_verifier = LLMSupportVerifier(FakeJudge({}, fail=LLMUnavailable), name="fake")
    client = TestClient(app)
    client.post("/ingest/file", files={"file": ("hb.md", b"Hemoglobin carries oxygen in red cells.", "text/markdown")})

    response = client.post("/chat", json={"question": "Hemoglobin carries oxygen?", "rag_mode": "hybrid"})

    assert response.status_code == 503 and "support_verification" in response.json()["detail"]


def test_claim_pair_sets_are_balanced_bilingual_and_marked_as_drafts():
    from app.evaluation.faithfulness_eval import load_claim_pairs

    pairs = load_claim_pairs(ROOT / "evaluation/claims/dev.jsonl") + load_claim_pairs(
        ROOT / "evaluation/claims/test.jsonl"
    )
    labels = [pair["label"] for pair in pairs]

    assert len(pairs) >= 80
    assert labels.count("supported") == labels.count("contradicted") == labels.count("insufficient")
    assert {pair["claim_language"] for pair in pairs} == {"vi", "en"}
    assert any(pair["claim_language"] != pair["evidence_language"] for pair in pairs)
    assert all(pair["reviewed_by"] is None for pair in pairs)


def test_verifier_evaluation_keeps_unknown_in_the_denominator():
    from app.evaluation.faithfulness_eval import evaluate_verifier

    pairs = [
        {
            "pair_id": "p1",
            "claim": "Mỗi ngày cầu thận lọc khoảng 180 lít dịch",
            "evidence": FILTRATION,
            "label": "supported",
        },
        {"pair_id": "p2", "claim": "Thận lọc rất nhiều dịch.", "evidence": FILTRATION, "label": "supported"},
        {"pair_id": "p3", "claim": "Cầu thận lọc 18 lít.", "evidence": FILTRATION, "label": "contradicted"},
    ]
    pairs = [{**pair, "claim_language": "vi", "evidence_language": "vi", "perturbation": "none"} for pair in pairs]

    report = evaluate_verifier(ExtractiveVerifier(), pairs)

    assert report["false_accept"] == {"numerator": 0, "denominator": 1, "rate": 0.0}
    assert report["false_reject"] == {"numerator": 1, "denominator": 2, "rate": 0.5}
    assert report["unknown"]["numerator"] == 2 and report["unknown"]["denominator"] == 3
    assert [d["pair_id"] for d in report["disagreements"]] == ["p2"]


def test_ollama_support_judge_maps_timeouts_outages_and_malformed_output():
    import requests

    from app.llm.base import LLMUnavailable
    from app.llm.ollama_llm import OllamaLLM

    class Session:
        def __init__(self, outcome):
            self.outcome = outcome

        def post(self, url, json=None, timeout=None):
            self.payload, self.timeout = json, timeout
            if isinstance(self.outcome, Exception):
                raise self.outcome
            body = self.outcome

            class Response:
                def raise_for_status(self):
                    return None

                def json(self):
                    return body

            return Response()

    ok = Session({"message": {"content": '{"verdict": "supported", "evidence_ids": ["1"], "reason": "ok"}'}})
    verdict = OllamaLLM("http://ollama.test", session=ok).judge_support("claim", [("1", "source")], timeout=5)
    assert verdict["verdict"] == "supported" and ok.timeout == 5
    assert ok.payload["format"]["properties"]["verdict"]["enum"] == ["supported", "unsupported", "unknown"]
    assert "[1]\nsource" in ok.payload["messages"][1]["content"]

    for outcome, error in (
        (requests.Timeout("slow"), TimeoutError),
        (requests.ConnectionError("down"), LLMUnavailable),
        ({"message": {"content": "not json"}}, ValueError),
    ):
        with pytest.raises(error):
            OllamaLLM("http://ollama.test", session=Session(outcome)).judge_support("c", [("1", "s")], timeout=5)
