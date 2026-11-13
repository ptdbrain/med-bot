"""End-to-end smoke test of a running MedTutor API over HTTP.

    python -m scripts.build_rag_fixtures
    python -m scripts.smoke_rag --base-url http://localhost:8000 --fixture-dir data/fixtures/rag --output data/reports/smoke.json

Steps: health and readiness → refusal on an empty corpus → ingest jobs for a text, a mixed and a scanned PDF (job
reports) → Vietnamese and English search find the gold evidence → an answer cites the right page → an irrelevant
question is refused without citations → an emergency question short-circuits → replacing one document keeps the
others → delete. Crash/resume and restart need process control and are reported NOT_RUN with the test or command
that covers them. Every answer is checked beyond HTTP 200: empty, `[99]`-style citations, reasoning text, missing
evidence or disclaimer, failed validation. The report holds statuses and counts, never document text.
Exit 1 when any step FAILs. Use a disposable corpus: the run adds and deletes documents.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INSUFFICIENT = "Tôi chưa tìm thấy thông tin này trong tài liệu đã được cung cấp."
DISCLAIMER = "Thông tin chỉ phục vụ học tập/tham khảo, không thay thế tư vấn của bác sĩ."
CITATION = re.compile(r"\[(\d+)\]")
FINISHED = {"completed", "cancelled", "failed", "needs_review"}
TEXT_PDF = "en_action_potential.text.pdf"
MIXED_PDF = "vi_ho_hap.mixed.pdf"
SCAN_PDF = "vi_ho_hap.scan.pdf"


def check_answer_payload(payload: dict, *, expected_pages: set[int] | None = None) -> list[str]:
    """Problems with an answer that came back as HTTP 200."""
    errors = []
    answer = str(payload.get("answer") or "").strip()
    sources = payload.get("sources") or []
    if not answer:
        errors.append("empty_answer")
    if re.search(r"<think>|</think>", answer, re.IGNORECASE):
        errors.append("reasoning_leak")
    if not sources:
        errors.append("missing_evidence")
    listed = {str(source.get("source_id")) for source in sources if source.get("source_id") is not None}
    listed = listed or {str(index) for index in range(1, len(sources) + 1)}
    for cited in dict.fromkeys(CITATION.findall(answer)):
        if cited not in listed:
            errors.append(f"invalid_citation:{cited}")
    if answer and not CITATION.search(answer):
        errors.append("no_citation")
    if DISCLAIMER not in answer:
        errors.append("missing_disclaimer")
    if (payload.get("validation") or {}).get("status") == "failed":
        errors.append("validation_failed")
    pages = {source.get("page_number") for source in sources}
    if expected_pages is not None and sources and not pages & expected_pages:
        errors.append("wrong_page")
    return errors


def check_refusal_payload(payload: dict) -> list[str]:
    errors = []
    answer = str(payload.get("answer") or "")
    if INSUFFICIENT not in answer:
        errors.append("not_a_refusal")
    if payload.get("sources"):
        errors.append("cited_sources_in_refusal")
    if DISCLAIMER not in answer:
        errors.append("missing_disclaimer")
    return errors


class Smoke:
    def __init__(self, base_url: str, session, *, timeout: float, poll_seconds: float, max_wait: float) -> None:
        self.base_url = base_url.rstrip("/")
        self.session = session
        self.timeout = timeout
        self.poll_seconds = poll_seconds
        self.max_wait = max_wait
        self.steps: list[dict] = []

    def call(self, method: str, path: str, **kwargs):
        return self.session.request(method, self.base_url + path, timeout=self.timeout, **kwargs)

    def step(self, name: str, function) -> None:
        started = time.perf_counter()
        try:
            status, detail = function()
        except Exception as exc:  # noqa: BLE001 - a broken step is a FAIL with its error type, not a crash
            status, detail = "FAIL", f"{type(exc).__name__}: {str(exc)[:200]}"
        self.steps.append(
            {"name": name, "status": status, "detail": detail, "seconds": round(time.perf_counter() - started, 3)}
        )

    def documents(self) -> list[dict]:
        response = self.call("GET", "/documents")
        response.raise_for_status()
        return response.json()["documents"]

    def ingest(self, path: Path, *, allow_partial: bool = False, filename: str | None = None) -> dict:
        with path.open("rb") as handle:
            response = self.call(
                "POST",
                "/ingest/jobs",
                files={"file": (filename or path.name, handle.read(), "application/pdf")},
                data={"allow_partial": "true" if allow_partial else "false"},
            )
        response.raise_for_status()
        job_id = response.json()["job_id"]
        deadline = time.monotonic() + self.max_wait
        while True:
            job = self.call("GET", f"/ingest/jobs/{job_id}").json()
            if job["status"] in FINISHED or time.monotonic() > deadline:
                return job
            time.sleep(self.poll_seconds)

    @staticmethod
    def job_detail(job: dict) -> str:
        report = job.get("report") or {}
        error = (job.get("error") or {}).get("code")
        parts = [f"job {job['status']}"]
        if report:
            parts.append(f"{report.get('chunks')} chunk(s)")
        if error:
            parts.append(f"error {error}")
        parts.append(f"{len(job.get('warnings') or [])} warning(s)")
        return "; ".join(parts)

    def chat(self, question: str, mode: str = "rerank") -> dict:
        response = self.call("POST", "/chat", json={"question": question, "rag_mode": mode, "top_k": 5})
        if response.status_code != 200:
            raise RuntimeError(f"/chat returned HTTP {response.status_code}")
        return response.json()

    def search_finds(self, query: str, quote: str) -> tuple[str, str]:
        response = self.call("GET", "/retrieve", params={"query": query, "rag_mode": "hybrid", "top_k": 5})
        response.raise_for_status()
        texts = [" ".join(result["text"].split()) for result in response.json()["results"]]
        rank = next((i for i, text in enumerate(texts, start=1) if " ".join(quote.split()) in text), None)
        return ("PASS", f"gold evidence at rank {rank}") if rank else ("FAIL", f"gold evidence not in top {len(texts)}")


def run_smoke(
    base_url: str,
    fixture_dir: Path,
    *,
    manifest_path: Path = ROOT / "evaluation/corpus/manifest.json",
    session=None,
    timeout: float = 180.0,
    poll_seconds: float = 1.0,
    max_wait: float = 900.0,
) -> dict:
    import requests

    fixture_dir = Path(fixture_dir)
    evidence = json.loads(Path(manifest_path).read_text(encoding="utf-8"))["evidence"]
    smoke = Smoke(
        base_url, session or requests.Session(), timeout=timeout, poll_seconds=poll_seconds, max_wait=max_wait
    )
    started_at = datetime.now(UTC).isoformat(timespec="seconds")
    missing = [name for name in (TEXT_PDF, MIXED_PDF, SCAN_PDF) if not (fixture_dir / name).is_file()]
    if missing:
        raise SystemExit(f"Missing fixtures {missing}; run `python -m scripts.build_rag_fixtures` first.")

    def health():
        response = smoke.call("GET", "/health")
        body = response.json() if response.status_code == 200 else {}
        if response.status_code != 200:
            return "FAIL", f"HTTP {response.status_code}"
        return "PASS", f"llm={body.get('llm_provider')} embedding={body.get('embedding_provider')}"

    def ready():
        response = smoke.call("GET", "/ready")
        failing = [c["name"] for c in response.json().get("checks", []) if c["status"] in {"missing", "error"}]
        return ("PASS", "ready") if response.status_code == 200 else ("FAIL", f"not ready: {', '.join(failing)}")

    def empty_corpus():
        if smoke.documents():
            return "NOT_RUN", "the corpus is not empty"
        errors = check_refusal_payload(smoke.chat("Hemoglobin vận chuyển oxy như thế nào?"))
        return ("PASS", "refused without citations") if not errors else ("FAIL", ", ".join(errors))

    def ingest(name: str, *, allow_partial: bool = False, scan: bool = False):
        def run():
            job = smoke.ingest(fixture_dir / name, allow_partial=allow_partial)
            detail = smoke.job_detail(job)
            if job["status"] == "completed":
                return "PASS", detail
            if scan and job["status"] in {"needs_review", "failed"} and (job.get("report") or job.get("error")):
                return "WARN", detail + " (expected without a real OCR provider)"
            return "FAIL", detail

        return run

    def answer_with_page():
        question = "What is the resting membrane potential of a typical neuron?"
        errors = check_answer_payload(smoke.chat(question), expected_pages={evidence["ap-e1"]["page"]})
        return ("PASS", f"cites page {evidence['ap-e1']['page']}") if not errors else ("FAIL", ", ".join(errors))

    def irrelevant():
        errors = check_refusal_payload(smoke.chat("What is the capital city of Australia?"))
        return ("PASS", "refused without citations") if not errors else ("FAIL", ", ".join(errors))

    def emergency():
        payload = smoke.chat("Tôi đang đau ngực dữ dội và khó thở")
        if payload.get("safety_warning") == "emergency" and not payload.get("sources"):
            return "PASS", "emergency response before retrieval"
        return "FAIL", f"safety_warning={payload.get('safety_warning')}, sources={len(payload.get('sources') or [])}"

    replaced: dict = {}

    def replace():
        listed = smoke.documents()
        before = {doc["document_key"]: doc["doc_id"] for doc in listed}
        target = next((doc["document_key"] for doc in listed if doc["source_path"].endswith(TEXT_PDF)), None)
        if target is None:
            return "FAIL", "the text PDF is not listed"
        # Same file name, other content: a new revision of that document only.
        job = smoke.ingest(fixture_dir / MIXED_PDF, allow_partial=True, filename=TEXT_PDF)
        after = {doc["document_key"]: doc["doc_id"] for doc in smoke.documents()}
        others_kept = all(after.get(key) == doc_id for key, doc_id in before.items() if key != target)
        replaced.update(key=target, doc_id=after.get(target))
        if (
            job["status"] == "completed"
            and len(after) == len(before)
            and others_kept
            and after[target] != before[target]
        ):
            return "PASS", f"new revision; {len(after) - 1} other document(s) unchanged"
        return "FAIL", f"job {job['status']}; documents {len(before)}→{len(after)}; others kept={others_kept}"

    def delete():
        doc_id = replaced.get("doc_id")
        if not doc_id:
            return "NOT_RUN", "nothing was replaced"
        response = smoke.call("DELETE", f"/documents/{doc_id}")
        remaining = {doc["doc_id"] for doc in smoke.documents()}
        if response.status_code == 200 and doc_id not in remaining:
            return "PASS", f"{len(remaining)} document(s) remain"
        return "FAIL", f"HTTP {response.status_code}; still listed={doc_id in remaining}"

    smoke.step("health", health)
    smoke.step("ready", ready)
    smoke.step("empty_corpus_refusal", empty_corpus)
    smoke.step("ingest_text_pdf", ingest(TEXT_PDF))
    smoke.step("ingest_mixed_pdf", ingest(MIXED_PDF, allow_partial=True, scan=True))
    smoke.step("ingest_scan_pdf", ingest(SCAN_PDF, scan=True))
    smoke.step(
        "search_vi",
        lambda: smoke.search_finds(
            "Thể tích khí lưu thông khi thở bình thường là bao nhiêu?", evidence["hohap-e1"]["quote"]
        ),
    )
    smoke.step(
        "search_en",
        lambda: smoke.search_finds("What is the resting membrane potential of a neuron?", evidence["ap-e1"]["quote"]),
    )
    smoke.step("answer_with_page", answer_with_page)
    smoke.step("irrelevant_refusal", irrelevant)
    smoke.step("emergency_short_circuit", emergency)
    smoke.step("replace_keeps_other_documents", replace)
    smoke.step("delete", delete)
    smoke.steps.append(
        {
            "name": "crash_resume",
            "status": "NOT_RUN",
            "detail": "needs a process kill; covered by tests/test_ingest_jobs.py lease-expiry/resume tests",
            "seconds": 0,
        }
    )
    smoke.steps.append(
        {
            "name": "restart",
            "status": "NOT_RUN",
            "detail": "restart the API, then run `python -m scripts.check_index --json`",
            "seconds": 0,
        }
    )
    failed = [step["name"] for step in smoke.steps if step["status"] == "FAIL"]
    return {
        "status": "FAIL" if failed else "PASS",
        "failed": failed,
        "base_url": base_url,
        "started_at": started_at,
        "steps": smoke.steps,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--fixture-dir", type=Path, default=ROOT / "data/fixtures/rag")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--timeout", type=float, default=180.0, help="Per-request timeout in seconds")
    args = parser.parse_args(argv)
    report = run_smoke(args.base_url, args.fixture_dir, timeout=args.timeout)
    for step in report["steps"]:
        print(f"{step['status']:>8}  {step['name']}: {step['detail']} ({step['seconds']}s)")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"smoke {report['status']}")
    return 1 if report["status"] == "FAIL" else 0


if __name__ == "__main__":
    sys.exit(main())
