from __future__ import annotations

import json
import re

from fastapi import APIRouter, HTTPException, Request

from app.api.scope import request_scope, scoped_call
from app.evaluation.answer_eval import evaluate_answers_with_details
from app.evaluation.retrieval_eval import evaluate_retrieval_with_details
from app.evaluation.safety_eval import evaluate_safety_with_details
from app.schemas.evaluation import EvalRequest, EvalResponse
from app.security.access import ADMIN

router = APIRouter(prefix="/eval", tags=["evaluation"])


@router.post("/run", response_model=EvalResponse, dependencies=[ADMIN])
def run_eval(payload: EvalRequest, request: Request) -> EvalResponse:
    service = request.app.state.rag_service
    metrics, details = [], []
    for evaluator, args in (
        (
            evaluate_retrieval_with_details,
            (service, payload.dataset_path, payload.top_k),
        ),
        (evaluate_answers_with_details, (service, payload.dataset_path)),
        (evaluate_safety_with_details, (service, payload.dataset_path)),
    ):
        evaluator_metrics, evaluator_details = scoped_call(request_scope(request), evaluator, *args)
        metrics.extend(evaluator_metrics)
        details.extend(evaluator_details)
    return EvalResponse(metrics=metrics, details=details)


REPORT_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,120}$")
SUMMARY_METRICS = {
    "recall_at_5": ("retrieval", "k5", "recall"),
    "recall_at_10": ("retrieval", "k10", "recall"),
    "mrr_at_10": ("retrieval", "k10", "mrr"),
    "ndcg_at_10": ("retrieval", "k10", "ndcg"),
    "answer_coverage": ("answers", "answer_coverage"),
    "false_refusal": ("answers", "false_refusal"),
    "refusal_precision": ("answers", "refusal_precision"),
    "refusal_recall": ("answers", "refusal_recall"),
    "safety_accuracy": ("answers", "safety_accuracy"),
    "verifier_support_rate": ("answers", "verifier_support_rate"),
}


def _metric(system: dict, path: tuple[str, ...]) -> dict | None:
    value = system
    for key in path:
        value = value.get(key) if isinstance(value, dict) else None
    if not isinstance(value, dict):
        return None
    return {key: value.get(key) for key in ("numerator", "denominator", "rate", "ci95")}


def summarize_report(name: str, report: dict) -> dict:
    """What the evaluation page shows: run metadata, numerators/denominators, gates, failures (no raw predictions)."""
    systems = []
    for system in report.get("systems", []):
        entry = {"name": system.get("name"), "status": system.get("status"), "missing": system.get("missing", [])}
        if system.get("status") == "ok":
            entry["metrics"] = {label: _metric(system, path) for label, path in SUMMARY_METRICS.items()}
            entry["latency_ms"] = {
                "retrieval_p95": (system.get("latency") or {}).get("retrieval_ms", {}).get("p95"),
                "answer_p95": (system.get("latency") or {}).get("answer_ms", {}).get("p95"),
            }
            entry["errors"] = len(system.get("errors", []))
            entry["chunks"] = (system.get("index") or {}).get("chunks")
        systems.append(entry)
    return {
        "name": name,
        "split": report.get("split"),
        "created_at": report.get("created_at"),
        "status": report.get("status"),
        "profile": report.get("profile"),
        "config_sha256": report.get("config_sha256"),
        "code": report.get("code"),
        "dataset": {key: (report.get("dataset") or {}).get(key) for key in ("cases", "reviewed")},
        "corpus": (report.get("corpus") or {}).get("variant"),
        "hardware": report.get("hardware"),
        "systems": systems,
        "gates": report.get("gates", []),
        "limitations": report.get("limitations", []),
    }


def _load_report(path) -> dict | None:
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(report, dict) or "systems" not in report or "gates" not in report:
        return None
    return report


@router.get("/reports", dependencies=[ADMIN])
def list_reports(request: Request) -> dict:
    directory = request.app.state.rag_service.settings.data_dir / "reports"
    reports = []
    for path in sorted(directory.glob("*.json")) if directory.is_dir() else []:
        report = _load_report(path)
        if report is not None:
            reports.append(summarize_report(path.stem, report))
    reports.sort(key=lambda item: str(item.get("created_at") or ""), reverse=True)
    return {"reports": reports}


@router.get("/reports/{name}", dependencies=[ADMIN])
def get_report(name: str, request: Request) -> dict:
    if not REPORT_NAME.match(name):
        raise HTTPException(status_code=400, detail="Invalid report name")
    path = request.app.state.rag_service.settings.data_dir / "reports" / f"{name}.json"
    report = _load_report(path) if path.is_file() else None
    if report is None:
        raise HTTPException(status_code=404, detail="Report not found")
    return summarize_report(name, report)
