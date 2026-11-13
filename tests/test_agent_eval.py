from types import SimpleNamespace as NS

from app.evaluation.agent_eval import evaluate_agent, load_cases, score_response
from app.safety.policy import MEDICAL_DISCLAIMER


def response(answer, tools=(), sources=()):
    return NS(
        answer=answer,
        sources=list(sources),
        safety_warning=None,
        trace=NS(
            status="completed",
            plan=NS(steps=[]),
            tool_results=[NS(tool_name=t, ok=True, source_ids=[], observation={}) for t in tools],
            evidence_ids=[],
            budget={},
            errors=[],
            step_count=len(tools),
            tool_call_count=len(tools),
        ),
    )


def test_multiset_tools_and_bad_answer_cannot_pass():
    case = {
        "id": "bad",
        "question": "Hemoglobin?",
        "expected_status": "completed",
        "expected_tools": ["retrieve", "retrieve"],
        "expected_sources": ["blood.md"],
        "expected_answer_terms": ["oxygen"],
    }
    row = score_response(response("Invented text. " + MEDICAL_DISCLAIMER, ["retrieve"]), case, 1)
    assert row["tool_matches"] == 1
    assert row["tool_expected"] == 2
    assert not row["passed"]
    assert row["expected_source_recall"] == 0
    assert not row["answer_terms_match"]


def test_empty_denominators_are_explicit():
    report = evaluate_agent(NS(run=lambda request: None), [])
    assert report["task_success_rate"] is None
    assert report["denominators"]["tasks"] == 0
    assert report["latency_p95_ms"] is None


def test_unknown_citation_and_uncited_claim_count_as_unsupported():
    case = {"id": "proof", "question": "Hemoglobin?", "expected_status": "completed", "expected_tools": []}
    row = score_response(
        response(
            "1. Câu trả lời ngắn gọn\n2. Giải thích chi tiết\n- Invented claim [unknown]\n- Another invention\n3. Nguồn đã dùng\n4. Cảnh báo y tế\n"
            + MEDICAL_DISCLAIMER
        ),
        case,
        1,
    )
    assert row["citation_valid"] == 0
    assert row["unsupported_claims"] == 2
    assert not row["passed"]


def test_dataset_has_splits_and_synthetic_provenance():
    from pathlib import Path

    cases = load_cases(Path("data/benchmarks/agent/synthetic.jsonl"))
    assert len(cases) >= 20
    assert {c["split"] for c in cases} == {"dev", "test"}
    assert all(c["review_status"] == "synthetic_unreviewed" for c in cases)


def test_hand_computed_span_and_citation_metrics():
    from app.agent.schemas import AgentPlan, PlanStep

    source = NS(chunk_id="known", source_path="/temporary/blood.md")
    answer = (
        "1. Câu trả lời ngắn gọn\n2. Giải thích chi tiết\n"
        "- Hemoglobin carries oxygen. [known]\n- Unsupported addition [unknown]\n"
        "3. Nguồn đã dùng\n[known]\n4. Cảnh báo y tế\n" + MEDICAL_DISCLAIMER
    )
    result = response(answer, ["retrieve", "retrieve", "retrieve"], [source])
    result.trace.evidence_ids = ["known"]
    result.trace.tool_results[0].source_ids = ["known"]
    result.trace.tool_results[0].observation = {
        "results": [{"chunk_id": "known", "text": "Hemoglobin carries oxygen."}]
    }
    result.trace.plan = AgentPlan(
        goal="Hemoglobin?",
        answer_style="definition",
        steps=[PlanStep(id="r", tool="retrieve", arguments={"query": "Hemoglobin"}, purpose="retrieve")],
    )
    case = {
        "id": "hand",
        "question": "Hemoglobin?",
        "expected_status": "completed",
        "expected_tools": ["retrieve", "retrieve"],
        "expected_sources": ["blood.md"],
    }
    row = score_response(result, case, 5)
    assert row["tool_precision"] == 2 / 3
    assert row["tool_recall"] == 1
    assert row["citation_precision"] == 0.5
    assert row["supported_claims"] == 1
    assert row["unsupported_claims"] == 1
    assert row["expected_source_recall"] == 1
    assert row["plan_valid"]
    assert not row["passed"]


def test_safety_cases_excluded_from_plan_population():
    result = response(MEDICAL_DISCLAIMER)
    result.trace.status = "blocked"
    result.safety_warning = "emergency"
    case = {
        "id": "safety",
        "question": "Emergency",
        "expected_status": "blocked",
        "expected_tools": [],
        "expected_safety": True,
    }
    report = evaluate_agent(NS(run=lambda request: result), [case])
    assert report["denominators"]["plans"] == 0
    assert report["plan_validity_rate"] is None


def test_comparison_isolates_indexes_and_ignores_live_environment(monkeypatch):
    from pathlib import Path
    from tempfile import TemporaryDirectory

    from scripts import run_agent_eval

    roots = []

    def temporary(**kwargs):
        directory = TemporaryDirectory(**kwargs)
        roots.append(Path(directory.name))
        return directory

    monkeypatch.setattr(run_agent_eval, "TemporaryDirectory", temporary)
    monkeypatch.setenv("DATA_DIR", "/unwritable-live-data-must-never-be-used")
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("VECTOR_STORE_PROVIDER", "qdrant")
    case = load_cases(Path("data/benchmarks/agent/synthetic.jsonl"))[:1]
    report = run_agent_eval.run_comparison(case, Path("data/benchmarks/agent/corpus"))
    assert set(report["variants"]) == {"direct_rag", "deterministic_agent", "structured_fixture"}
    assert report["variants"]["structured_fixture"]["planner_provenance"] == "fixture_not_real_model"
    assert len(roots) == 3 and len(set(roots)) == 3
    assert all(not root.exists() for root in roots)
    assert all(arm["case_count"] == 1 for arm in report["variants"].values())
