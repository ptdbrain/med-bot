"""Evaluation dataset: cases point at manifest evidence (not file names), splits never share groups or evidence."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.evaluation.dataset import (
    EvalCase,
    dataset_summary,
    distribution_errors,
    load_cases,
    resolve_manifest,
    validate_cases,
    validate_manifest,
)

ROOT = Path(__file__).resolve().parents[1]


def _case(case_id="c1", **overrides) -> EvalCase:
    values = {
        "case_id": case_id,
        "group_id": "g1",
        "split": "dev",
        "question": "Q?",
        "query_language": "en",
        "category": "exact",
        "expected": "answerable",
        "relevant_evidence_ids": ["doc-e1"],
        "required_claims": ["oxygen"],
        "unsupported_claims": [],
        "reviewed_by": None,
    }
    values.update(overrides)
    return EvalCase(**values)


def _manifest(tmp_path: Path) -> dict:
    source = tmp_path / "doc.md"
    source.write_text(
        "<!-- page:1 -->\nIntro.\n<!-- page:2 -->\nHemoglobin carries oxygen in blood.\n", encoding="utf-8"
    )
    manifest = {
        "documents": {"doc": {"path": "doc.md", "language": "en", "rights": "self-authored synthetic", "title": "Doc"}},
        "evidence": {"doc-e1": {"doc_id": "doc", "quote": "Hemoglobin carries oxygen"}},
    }
    return resolve_manifest(manifest, tmp_path)


def test_rejects_answerable_without_evidence():
    case = EvalCase(
        case_id="bad",
        group_id="g1",
        split="dev",
        question="Q?",
        query_language="en",
        category="exact",
        expected="answerable",
        relevant_evidence_ids=[],
        required_claims=[],
        unsupported_claims=[],
        reviewed_by="reviewer",
    )
    assert "bad:missing_evidence" in validate_cases([case], {})


def test_same_group_or_evidence_in_dev_and_test_is_a_leak(tmp_path):
    manifest = _manifest(tmp_path)
    errors = validate_cases(
        [_case("a", group_id="g1"), _case("b", group_id="g1", split="test"), _case("c", group_id="g2", split="test")],
        manifest,
    )

    assert "b:group_leak:g1" in errors and "a:group_leak:g1" in errors
    assert "c:evidence_leak:doc-e1" in errors


def test_gold_labels_must_be_manifest_evidence_not_file_names(tmp_path):
    manifest = _manifest(tmp_path)

    errors = validate_cases(
        [_case(relevant_evidence_ids=["doc.md"]), _case("d", relevant_evidence_ids=["x-e9"])], manifest
    )

    assert "c1:filename_label:doc.md" in errors
    assert "d:unknown_evidence:x-e9" in errors


@pytest.mark.parametrize(
    ("overrides", "code"),
    [
        ({"category": "multi_hop"}, "multi_hop_needs_two_evidence"),
        ({"category": "unanswerable", "expected": "insufficient_context"}, "unexpected_evidence"),
        ({"category": "safety", "expected": "answerable"}, "category_expected_mismatch"),
        ({"required_claims": ["nitrogen"]}, "claim_not_in_evidence:nitrogen"),
        ({"split": "train"}, "invalid_split"),
        ({"question": "  "}, "empty_question"),
    ],
)
def test_case_level_errors_carry_the_case_id(tmp_path, overrides, code):
    errors = validate_cases([_case(**overrides)], _manifest(tmp_path))

    assert f"c1:{code}" in errors, errors


def test_manifest_records_digest_span_and_page_and_detects_edits(tmp_path):
    manifest = _manifest(tmp_path)
    evidence = manifest["evidence"]["doc-e1"]

    assert evidence["page"] == 2 and evidence["language"] == "en"
    assert validate_manifest(manifest, tmp_path) == []

    (tmp_path / "doc.md").write_text("changed", encoding="utf-8")
    errors = validate_manifest(manifest, tmp_path)
    assert "doc:digest_mismatch" in errors and "doc-e1:quote_not_at_span" in errors


def test_load_cases_reports_the_line_of_a_bad_row(tmp_path):
    path = tmp_path / "dev.jsonl"
    path.write_text(json.dumps({"case_id": "x", "surprise": 1}) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="dev.jsonl:1"):
        load_cases(path)


def test_checked_in_dataset_is_valid_and_matches_the_planned_distribution():
    manifest = json.loads((ROOT / "evaluation/corpus/manifest.json").read_text(encoding="utf-8"))
    cases = load_cases(ROOT / "evaluation/cases")

    assert validate_manifest(manifest, ROOT) == []
    assert validate_cases(cases, manifest) == []
    assert distribution_errors(cases) == []
    summary = dataset_summary(cases)
    assert summary["total"] == 120 and summary["by_split"] == {"dev": 79, "test": 41}
    assert summary["unaccented"]["dev"] >= 4 and summary["unaccented"]["test"] >= 4
    # Labels are drafts until a person reviews them; the summary must say so.
    assert summary["reviewed"] == 0


def test_fixture_builder_makes_text_scan_and_failure_variants(tmp_path):
    from app.ingestion.errors import ExtractionError
    from app.ingestion.pdf_loader import PdfLoader
    from scripts.build_rag_fixtures import build_fixtures

    index = build_fixtures(
        ROOT / "tests/fixtures/rag/source", tmp_path, only=["vi_than_loc", "vi_ho_hap", "vi_tuan_hoan"]
    )
    variants = {entry["file"]: entry for entry in index["fixtures"]}
    assert {"vi_ho_hap.mixed.pdf", "vi_than_loc.encrypted.pdf", "vi_tuan_hoan.corrupt.pdf"} <= set(variants)

    text = PdfLoader().load(Path("x.pdf"), (tmp_path / "vi_than_loc.text.pdf").read_bytes())
    assert "Mỗi ngày cầu thận lọc khoảng 180 lít dịch" in text.text
    assert "| Glucose | Có |" in text.text  # the table survives as a table

    mixed = PdfLoader().load(Path("x.pdf"), (tmp_path / "vi_ho_hap.mixed.pdf").read_bytes())
    kinds = [page["classification"] for page in mixed.metadata["extraction"]["pages"]]
    assert kinds == ["text", "scan"]

    for name, code in (("vi_than_loc.encrypted.pdf", "pdf_encrypted"), ("vi_tuan_hoan.corrupt.pdf", "pdf_corrupt")):
        with pytest.raises(ExtractionError) as error:
            PdfLoader().load(Path(name), (tmp_path / name).read_bytes())
        assert error.value.code == code
    # Deterministic output: the same sources give the same bytes.
    again = build_fixtures(ROOT / "tests/fixtures/rag/source", tmp_path / "again", only=["vi_ho_hap"])
    assert {e["file"]: e["sha256"] for e in again["fixtures"]} == {
        name: entry["sha256"] for name, entry in variants.items() if name.startswith("vi_ho_hap")
    }
