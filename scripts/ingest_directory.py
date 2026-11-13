"""Queue every eligible file of a folder as an ingest job.

    python -m scripts.ingest_directory FOLDER [--recursive] [--dry-run] [--allow-partial] [--wait | --process] [--json]

Eligible: a supported extension, content matching it (magic bytes), within MAX_UPLOAD_BYTES, and not unchanged
(same bytes and index settings as the document's active revision). Jobs are processed by the API's worker; use
`--wait` to follow them, or `--process` to run a worker in this process when no API worker is running (the index
must have one writer process).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import sys
import time
from contextlib import closing
from pathlib import Path

from app.config import Settings, get_settings
from app.ingestion.pipeline import create_chunker
from app.ingestion.uploads import SIGNATURE_BYTES, kind_for_extension, raw_path, signature_matches
from app.jobs.ingest_jobs import FINISHED, IngestJobStore, enqueue_upload
from app.retrieval.index_manifest import index_fingerprint


def _active_revisions(settings: Settings) -> dict[Path, tuple[str | None, str | None]]:
    """Resolved raw path -> (raw sha256, index fingerprint) of active revisions; read-only."""
    path = settings.metadata_db_path
    if not path.exists():
        return {}
    with closing(sqlite3.connect(f"file:{path.resolve().as_posix()}?mode=ro", uri=True)) as connection:
        tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master")}
        if "active_documents" not in tables:
            return {}
        rows = connection.execute("""
            SELECT r.source_path, r.metadata_json, r.index_fingerprint
            FROM active_documents a JOIN revisions r ON r.revision_id = a.revision_id
            """).fetchall()
    active = {}
    for source_path, metadata_json, fingerprint in rows:
        candidate = Path(source_path)
        resolved = (candidate if candidate.is_absolute() else Path.cwd() / candidate).resolve()
        active[resolved] = (json.loads(metadata_json).get("raw_sha256"), fingerprint)
    return active


def plan_directory(folder: Path, settings: Settings, *, recursive: bool = False) -> dict:
    files = sorted(
        (path for path in (folder.rglob("*") if recursive else folder.iterdir()) if path.is_file()),
        key=lambda path: path.relative_to(folder).as_posix(),
    )
    active = _active_revisions(settings)
    fingerprint = index_fingerprint(create_chunker(settings), settings) if active else None
    eligible, skipped, names = [], [], set()
    for path in files:
        relative = path.relative_to(folder).as_posix()
        item = {"name": path.name, "path": relative, "size": path.stat().st_size}
        extension = path.suffix.lower()
        kind = kind_for_extension(extension)
        if kind is None:
            reason = "unsupported_type"
        elif item["size"] > settings.max_upload_bytes:
            reason = "too_large"
        elif item["size"] == 0:
            reason = "empty"
        else:
            with path.open("rb") as stream:
                head = stream.read(SIGNATURE_BYTES)
            if not signature_matches(extension, head):
                reason = "signature_mismatch"
            elif (kind, path.name) in names:
                reason = "duplicate_name"  # both would become the same document (data/raw/<name>)
            else:
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                current = active.get(raw_path(settings.data_dir, kind, path.name).resolve())
                reason = "unchanged" if current == (digest, fingerprint) else None
                item.update(kind=kind, sha256=digest)
        names.add((kind, path.name))
        if reason is None:
            eligible.append(item)
        else:
            skipped.append({**item, "reason": reason})
    return {"folder": str(folder), "eligible": eligible, "skipped": skipped}


def _store(settings: Settings) -> IngestJobStore:
    return IngestJobStore(settings.data_dir / "indexes" / "ingest_jobs.db")


def enqueue_directory(
    folder: Path, settings: Settings, *, recursive: bool = False, allow_partial: bool = False
) -> dict:
    plan = plan_directory(folder, settings, recursive=recursive)
    store = _store(settings)
    jobs = []
    for item in plan["eligible"]:
        with (folder / item["path"]).open("rb") as stream:
            job = enqueue_upload(
                store,
                jobs_dir=settings.data_dir / "jobs",
                max_bytes=settings.max_upload_bytes,
                kind=item["kind"],
                filename=item["name"],
                stream=stream,
                allow_partial=allow_partial,
            )
        jobs.append({"job_id": job["job_id"], "filename": job["filename"], "status": job["status"]})
    return {**plan, "jobs": jobs}


def _follow(store: IngestJobStore, report: dict, timeout: float) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        jobs = [store.get(job["job_id"]) for job in report["jobs"]]
        if all(job["status"] in FINISHED for job in jobs):
            break
        time.sleep(1)
    for entry in report["jobs"]:
        job = store.get(entry["job_id"])
        entry.update(status=job["status"], doc_id=job["doc_id"], error=job["error"], warnings=job["warnings"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="List eligible and skipped files; queue nothing")
    parser.add_argument("--allow-partial", action="store_true", help="Publish documents with failed pages")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--wait", action="store_true", help="Follow the jobs until the API worker finishes them")
    mode.add_argument("--process", action="store_true", help="Run a worker here (only when no API worker runs)")
    parser.add_argument("--timeout", type=float, default=3600)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    settings = get_settings()
    if not args.folder.is_dir():
        print(f"error: {args.folder} is not a folder", file=sys.stderr)
        return 1

    store = _store(settings)
    if args.process and store.live_workers():
        print("error: an ingest worker is running (the API); use --wait instead of --process", file=sys.stderr)
        return 1
    if args.dry_run:
        report = plan_directory(args.folder, settings, recursive=args.recursive)
    else:
        report = enqueue_directory(args.folder, settings, recursive=args.recursive, allow_partial=args.allow_partial)
        if args.process:
            from app.jobs.ingest_jobs import IngestWorker
            from app.rag.service import RAGService

            worker = IngestWorker(RAGService(settings), store, jobs_dir=settings.data_dir / "jobs")
            while worker.run_once():
                pass
            _follow(store, report, 0)
        elif args.wait:
            if not store.live_workers():
                print("warning: no ingest worker is running; start the API or use --process", file=sys.stderr)
            _follow(store, report, args.timeout)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(
            f"eligible {len(report['eligible'])}, skipped {len(report['skipped'])}, queued {len(report.get('jobs', []))}"
        )
        for item in report["skipped"]:
            print(f"  skipped {item['path']}: {item['reason']}")
        for job in report.get("jobs", []):
            print(f"  {job['filename']}: {job['status']}")
    failed = [job for job in report.get("jobs", []) if job["status"] in {"failed", "needs_review"}]
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
