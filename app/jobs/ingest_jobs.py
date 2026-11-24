"""Durable ingest jobs: a SQLite queue with leases, one worker thread, stage progress and partial-extraction review.

A job goes `queued → extracting → chunking → embedding → publishing → completed`; `needs_review`, `failed` and
`cancelled` end a run. The worker holds a lease on the job and renews it while working; when a process dies, the
lease expires and the next worker takes the job over from the start (OCR results are cached, the index
publication is idempotent). The index has one writer process, so the worker is a thread of the API process.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import sqlite3
import threading
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import IO, Any, Self

import requests

from app.ingestion.errors import ExtractionError, OCRUnavailableError
from app.ingestion.partial import assess_partial
from app.ingestion.uploads import SIGNATURE_BYTES, check_signature, upload_extension
from app.retrieval.metadata_store import PublishConflict
from app.retrieval.publication import IngestCancelled, PublishHooks
from app.utils.file_utils import ensure_directory

__all__ = [
    "IngestJobStore",
    "IngestWorker",
    "UploadTooLarge",
    "assess_partial",
    "classify_error",
    "enqueue_upload",
    "require_transition",
]

logger = logging.getLogger(__name__)

JOB_STATES = (
    "queued",
    "extracting",
    "chunking",
    "embedding",
    "publishing",
    "completed",
    "needs_review",
    "failed",
    "cancelled",
)
RUNNING = frozenset({"extracting", "chunking", "embedding", "publishing"})
FINISHED = frozenset({"completed", "cancelled", "failed", "needs_review"})
_TRANSITIONS: dict[str, set[str]] = {
    "queued": {"extracting", "cancelled", "failed"},
    "extracting": {"chunking", "needs_review", "failed", "cancelled"},
    "chunking": {"embedding", "failed", "cancelled"},
    "embedding": {"publishing", "failed", "cancelled"},
    "publishing": {"completed", "failed"},
    "needs_review": {"queued", "cancelled"},
    "failed": {"queued", "cancelled"},
    "completed": set(),
    "cancelled": set(),
}


def require_transition(current: str, new: str, *, recovery: bool = False) -> None:
    """Allowed moves; `recovery` lets a job whose worker died go back to `queued`."""
    if recovery and current in RUNNING and new == "queued":
        return
    if new not in _TRANSITIONS.get(current, set()):
        raise ValueError(f"Job cannot move from '{current}' to '{new}'.")


class UploadTooLarge(ValueError):
    pass


def classify_error(exc: BaseException, stage: str) -> dict:
    """A safe, structured error: no document text, and whether retrying may help."""
    provider = getattr(exc, "provider", None)
    if isinstance(exc, ExtractionError):
        code, retryable = exc.code, False
    elif isinstance(exc, PublishConflict):
        code, retryable = "publish_conflict", True
    elif isinstance(exc, (TimeoutError, requests.Timeout)):
        code, retryable = "provider_timeout", True
    elif isinstance(exc, (ConnectionError, requests.ConnectionError)):
        code, retryable = "provider_unavailable", True
    elif isinstance(exc, OCRUnavailableError):
        code, retryable = "ocr_unavailable", False
    elif isinstance(exc, ValueError):
        code, retryable = "invalid_input", False
    elif isinstance(exc, RuntimeError):
        code, retryable = "processing_failed", True
    else:
        code, retryable = "internal_error", True
    return {"code": code, "stage": stage, "message": str(exc)[:500], "retryable": retryable, "provider": provider}


def _iso(value: float | None) -> str | None:
    return datetime.fromtimestamp(value, UTC).isoformat() if value is not None else None


class IngestJobStore:
    _COLUMNS = (
        "job_id, kind, filename, payload_path, sha256, size, status, allow_partial, attempts, cancel_requested, "
        "progress_json, warnings_json, error_json, report_json, doc_id, idempotency_key, lease_owner, "
        "lease_expires, created_at, updated_at, finished_at, groups_json"
    )

    def __init__(self, db_path: Path, *, clock=time.time) -> None:
        self.db_path = db_path
        self.clock = clock
        ensure_directory(db_path.parent)
        with self._transaction() as connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS ingest_jobs (
                    job_id TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    payload_path TEXT NOT NULL,
                    sha256 TEXT NOT NULL,
                    size INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    allow_partial INTEGER NOT NULL DEFAULT 0,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    cancel_requested INTEGER NOT NULL DEFAULT 0,
                    progress_json TEXT NOT NULL DEFAULT '{}',
                    warnings_json TEXT NOT NULL DEFAULT '[]',
                    error_json TEXT,
                    report_json TEXT,
                    doc_id TEXT,
                    idempotency_key TEXT UNIQUE,
                    lease_owner TEXT,
                    lease_expires REAL,
                    lease_seconds REAL NOT NULL DEFAULT 120,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    finished_at REAL
                )
                """)
            connection.execute("CREATE INDEX IF NOT EXISTS ingest_jobs_by_status ON ingest_jobs(status, created_at)")
            columns = {row[1] for row in connection.execute("PRAGMA table_info(ingest_jobs)")}
            if "groups_json" not in columns:  # added with document groups; older queues get the column in place
                connection.execute("ALTER TABLE ingest_jobs ADD COLUMN groups_json TEXT")
            connection.execute(
                "CREATE TABLE IF NOT EXISTS ingest_workers (worker_id TEXT PRIMARY KEY, pid INTEGER, heartbeat_at REAL)"
            )

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.db_path, timeout=30, isolation_level=None)
        try:
            connection.execute("BEGIN IMMEDIATE")
            try:
                yield connection
            except BaseException:
                connection.execute("ROLLBACK")
                raise
            connection.execute("COMMIT")
        finally:
            connection.close()

    def _row(self, connection: sqlite3.Connection, job_id: str) -> dict | None:
        row = connection.execute(f"SELECT {self._COLUMNS} FROM ingest_jobs WHERE job_id = ?", (job_id,)).fetchone()
        return self._job(row) if row else None

    @classmethod
    def _job(cls, row: tuple) -> dict:
        keys = [key.strip() for key in cls._COLUMNS.split(",")]
        raw = dict(zip(keys, row, strict=True))
        return {
            "job_id": raw["job_id"],
            "kind": raw["kind"],
            "filename": raw["filename"],
            "payload_path": raw["payload_path"],
            "sha256": raw["sha256"],
            "size": raw["size"],
            "status": raw["status"],
            "allow_partial": bool(raw["allow_partial"]),
            "attempts": raw["attempts"],
            "cancel_requested": bool(raw["cancel_requested"]),
            "progress": json.loads(raw["progress_json"]),
            "warnings": json.loads(raw["warnings_json"]),
            "error": json.loads(raw["error_json"]) if raw["error_json"] else None,
            "report": json.loads(raw["report_json"]) if raw["report_json"] else None,
            "doc_id": raw["doc_id"],
            "lease_owner": raw["lease_owner"],
            "lease_expires": raw["lease_expires"],
            "created_at": _iso(raw["created_at"]),
            "updated_at": _iso(raw["updated_at"]),
            "finished_at": _iso(raw["finished_at"]),
            "groups": json.loads(raw["groups_json"]) if raw["groups_json"] else [],
        }

    @staticmethod
    def public(job: dict) -> dict:
        """What the API returns: no server paths or lease internals."""
        hidden = {"payload_path", "lease_owner", "lease_expires", "sha256"}
        return {key: value for key, value in job.items() if key not in hidden}

    # --- creation and lookup -----------------------------------------------------------------------------------

    def create(
        self,
        *,
        kind: str,
        filename: str,
        payload_path: str,
        sha256: str,
        size: int,
        allow_partial: bool = False,
        idempotency_key: str | None = None,
        job_id: str | None = None,
        groups: list[str] | None = None,
    ) -> dict:
        job_id = job_id or uuid.uuid4().hex
        now = self.clock()
        groups_json = json.dumps(groups) if groups else None
        with self._transaction() as connection:
            connection.execute(
                """
                INSERT INTO ingest_jobs(job_id, kind, filename, payload_path, sha256, size, status, allow_partial,
                    idempotency_key, created_at, updated_at, groups_json)
                VALUES (?, ?, ?, ?, ?, ?, 'queued', ?, ?, ?, ?, ?)
                """,
                (
                    job_id,
                    kind,
                    filename,
                    payload_path,
                    sha256,
                    size,
                    int(allow_partial),
                    idempotency_key,
                    now,
                    now,
                    groups_json,
                ),
            )
            return self._row(connection, job_id)

    def get(self, job_id: str) -> dict | None:
        with self._transaction() as connection:
            return self._row(connection, job_id)

    def find_by_key(self, idempotency_key: str) -> dict | None:
        with self._transaction() as connection:
            row = connection.execute(
                f"SELECT {self._COLUMNS} FROM ingest_jobs WHERE idempotency_key = ?", (idempotency_key,)
            ).fetchone()
        return self._job(row) if row else None

    def list(self, limit: int = 20) -> list[dict]:
        with self._transaction() as connection:
            rows = connection.execute(
                f"SELECT {self._COLUMNS} FROM ingest_jobs ORDER BY created_at DESC, rowid DESC LIMIT ?", (limit,)
            ).fetchall()
        return [self._job(row) for row in rows]

    def counts_by_state(self) -> dict[str, int]:
        """Jobs per state (every state is present, so a gauge drops to 0 instead of disappearing)."""
        with self._transaction() as connection:
            rows = connection.execute("SELECT status, COUNT(*) FROM ingest_jobs GROUP BY status").fetchall()
        counts = dict.fromkeys(JOB_STATES, 0)
        counts.update({status: count for status, count in rows})
        return counts

    # --- worker side ------------------------------------------------------------------------------------------

    def claim(self, worker_id: str, lease_seconds: float) -> dict | None:
        """Take the oldest queued job, or a running job whose worker stopped renewing its lease."""
        now = self.clock()
        with self._transaction() as connection:
            row = connection.execute(
                "SELECT job_id, status FROM ingest_jobs WHERE status = 'queued' ORDER BY created_at, rowid LIMIT 1"
            ).fetchone()
            if row is None:
                placeholders = ",".join("?" * len(RUNNING))
                row = connection.execute(
                    f"""
                    SELECT job_id, status FROM ingest_jobs
                    WHERE status IN ({placeholders}) AND (lease_expires IS NULL OR lease_expires < ?)
                    ORDER BY created_at, rowid LIMIT 1
                    """,
                    (*sorted(RUNNING), now),
                ).fetchone()
            if row is None:
                return None
            job_id, status = row
            warnings = []
            if status != "queued":
                require_transition(status, "queued", recovery=True)
                warnings = [
                    {
                        "code": "worker_restarted",
                        "pages": [],
                        "message": "Lần xử lý trước bị dừng giữa chừng; job được chạy lại từ đầu.",
                    }
                ]
            connection.execute(
                """
                UPDATE ingest_jobs SET status = 'queued', lease_owner = ?, lease_expires = ?, lease_seconds = ?,
                    attempts = attempts + 1, updated_at = ?, warnings_json = ?
                WHERE job_id = ?
                """,
                (worker_id, now + lease_seconds, lease_seconds, now, json.dumps(warnings, ensure_ascii=False), job_id),
            )
            return self._row(connection, job_id)

    def _owned(self, connection: sqlite3.Connection, job_id: str, worker_id: str | None) -> dict:
        job = self._row(connection, job_id)
        if job is None:
            raise ValueError(f"Unknown ingest job {job_id}.")
        if worker_id is not None and job["lease_owner"] != worker_id:
            raise ValueError(f"The lease of job {job_id} is held by another worker.")
        return job

    def transition(self, job_id: str, status: str, *, worker_id: str | None = None, **fields: Any) -> dict:
        now = self.clock()
        with self._transaction() as connection:
            job = self._owned(connection, job_id, worker_id)
            require_transition(job["status"], status)
            lease_seconds = connection.execute(
                "SELECT lease_seconds FROM ingest_jobs WHERE job_id = ?", (job_id,)
            ).fetchone()[0]
            updates: dict[str, Any] = {"status": status, "updated_at": now, "lease_expires": now + lease_seconds}
            for name in ("progress", "warnings", "error", "report"):
                if name in fields:
                    value = fields[name]
                    updates[f"{name}_json"] = None if value is None else json.dumps(value, ensure_ascii=False)
            if "doc_id" in fields:
                updates["doc_id"] = fields["doc_id"]
            if status in FINISHED:
                updates.update(finished_at=now, lease_owner=None, lease_expires=None)
            assignments = ", ".join(f"{column} = ?" for column in updates)
            connection.execute(f"UPDATE ingest_jobs SET {assignments} WHERE job_id = ?", (*updates.values(), job_id))
            return self._row(connection, job_id)

    def progress(self, job_id: str, worker_id: str, **counts: int) -> None:
        """Merge progress counts and renew the lease."""
        now = self.clock()
        with self._transaction() as connection:
            job = self._owned(connection, job_id, worker_id)
            merged = {**job["progress"], **counts}
            connection.execute(
                "UPDATE ingest_jobs SET progress_json = ?, updated_at = ?, lease_expires = ? + lease_seconds "
                "WHERE job_id = ?",
                (json.dumps(merged), now, now, job_id),
            )

    def renew(self, job_id: str, worker_id: str) -> bool:
        now = self.clock()
        with self._transaction() as connection:
            cursor = connection.execute(
                "UPDATE ingest_jobs SET lease_expires = ? + lease_seconds WHERE job_id = ? AND lease_owner = ?",
                (now, job_id, worker_id),
            )
            return cursor.rowcount == 1

    def cancel_requested(self, job_id: str) -> bool:
        job = self.get(job_id)
        return bool(job and job["cancel_requested"])

    # --- user actions ---------------------------------------------------------------------------------------

    def request_cancel(self, job_id: str) -> dict:
        """Queued or stopped jobs end at once; running jobs stop at their next checkpoint."""
        now = self.clock()
        with self._transaction() as connection:
            job = self._owned(connection, job_id, None)
            if job["status"] in {"queued", "failed", "needs_review"}:
                connection.execute(
                    "UPDATE ingest_jobs SET status = 'cancelled', cancel_requested = 1, finished_at = ?, "
                    "updated_at = ?, lease_owner = NULL, lease_expires = NULL WHERE job_id = ?",
                    (now, now, job_id),
                )
            elif job["status"] in {"extracting", "chunking", "embedding"}:
                connection.execute(
                    "UPDATE ingest_jobs SET cancel_requested = 1, updated_at = ? WHERE job_id = ?", (now, job_id)
                )
            else:
                raise ValueError(f"Job {job_id} is {job['status']} and can no longer be cancelled.")
            return self._row(connection, job_id)

    def retry(self, job_id: str, allow_partial: bool | None = None) -> dict:
        now = self.clock()
        with self._transaction() as connection:
            job = self._owned(connection, job_id, None)
            require_transition(job["status"], "queued")
            connection.execute(
                """
                UPDATE ingest_jobs SET status = 'queued', error_json = NULL, cancel_requested = 0, finished_at = NULL,
                    lease_owner = NULL, lease_expires = NULL, updated_at = ?, allow_partial = ?
                WHERE job_id = ?
                """,
                (now, int(job["allow_partial"] if allow_partial is None else allow_partial), job_id),
            )
            return self._row(connection, job_id)

    # --- worker heartbeats --------------------------------------------------------------------------------------

    def heartbeat_worker(self, worker_id: str) -> None:
        with self._transaction() as connection:
            connection.execute(
                "INSERT OR REPLACE INTO ingest_workers(worker_id, pid, heartbeat_at) VALUES (?, ?, ?)",
                (worker_id, os.getpid(), self.clock()),
            )

    def remove_worker(self, worker_id: str) -> None:
        with self._transaction() as connection:
            connection.execute("DELETE FROM ingest_workers WHERE worker_id = ?", (worker_id,))

    def live_workers(self, max_age: float = 30.0) -> list[dict]:
        with self._transaction() as connection:
            rows = connection.execute(
                "SELECT worker_id, pid, heartbeat_at FROM ingest_workers WHERE heartbeat_at >= ?",
                (self.clock() - max_age,),
            ).fetchall()
        return [{"worker_id": row[0], "pid": row[1], "heartbeat_at": _iso(row[2])} for row in rows]


def enqueue_upload(
    store: IngestJobStore,
    *,
    jobs_dir: Path,
    max_bytes: int,
    kind: str,
    filename: str,
    stream: IO[bytes],
    allow_partial: bool = False,
    idempotency_key: str | None = None,
    groups: list[str] | None = None,
) -> dict:
    """Validate type and magic bytes, stage the upload with a size limit, then queue the job."""
    name = Path(filename or "").name
    extension = upload_extension(kind, name)
    job_id = uuid.uuid4().hex
    directory = ensure_directory(jobs_dir / job_id)
    target = directory / name
    digest = hashlib.sha256()
    size = 0
    try:
        head = stream.read(SIGNATURE_BYTES)
        check_signature(extension, head)
        with target.open("wb") as staged:
            chunk = head
            while chunk:
                size += len(chunk)
                if size > max_bytes:
                    raise UploadTooLarge(f"Tệp vượt quá giới hạn {max_bytes // (1024 * 1024) or max_bytes} MB.")
                digest.update(chunk)
                staged.write(chunk)
                chunk = stream.read(1024 * 1024)
        if size == 0:
            raise ValueError("Tệp rỗng.")
        try:
            return store.create(
                kind=kind,
                filename=name,
                payload_path=str(target.resolve()),
                sha256=digest.hexdigest(),
                size=size,
                allow_partial=allow_partial,
                groups=groups,
                idempotency_key=idempotency_key,
                job_id=job_id,
            )
        except sqlite3.IntegrityError:
            # Another request with the same key won the race between its lookup and this insert.
            existing = store.find_by_key(idempotency_key) if idempotency_key else None
            if existing is None:
                raise
            shutil.rmtree(directory, ignore_errors=True)
            return existing
    except BaseException:
        shutil.rmtree(directory, ignore_errors=True)
        raise


def remove_payload(jobs_dir: Path, job_id: str) -> None:
    root = jobs_dir.resolve()
    directory = (jobs_dir / job_id).resolve()
    if directory.parent == root:
        shutil.rmtree(directory, ignore_errors=True)


class _LeaseRenewer:
    """Renews a job's lease in the background while a long step (one OCR page, one embedding batch) runs."""

    def __init__(self, store: IngestJobStore, job_id: str, worker_id: str, interval: float) -> None:
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, args=(store, job_id, worker_id, interval), daemon=True)

    def _run(self, store: IngestJobStore, job_id: str, worker_id: str, interval: float) -> None:
        while not self._stop.wait(interval):
            try:
                if not store.renew(job_id, worker_id):
                    return
            except sqlite3.Error:
                logger.warning("Lease renewal of job %s failed", job_id, exc_info=True)

    def __enter__(self) -> Self:
        self._thread.start()
        return self

    def __exit__(self, *exc_info) -> None:
        self._stop.set()
        self._thread.join(timeout=5)


class IngestWorker:
    def __init__(
        self,
        service,
        store: IngestJobStore,
        *,
        jobs_dir: Path,
        worker_id: str | None = None,
        lease_seconds: float = 120,
        poll_seconds: float = 0.5,
    ) -> None:
        self.service = service
        self.store = store
        self.jobs_dir = jobs_dir
        self.worker_id = worker_id or f"worker-{os.getpid()}-{uuid.uuid4().hex[:8]}"
        self.lease_seconds = lease_seconds
        self.poll_seconds = poll_seconds
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # --- thread ---------------------------------------------------------------------------------------------

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="ingest-worker", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 30.0) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
        try:
            self.store.remove_worker(self.worker_id)
        except sqlite3.Error:
            logger.warning("Could not remove worker heartbeat %s", self.worker_id, exc_info=True)

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.store.heartbeat_worker(self.worker_id)
                if self.run_once():
                    continue
            except Exception:  # the worker must survive one bad iteration; the job records the error
                logger.exception("Ingest worker iteration failed")
            self._stop.wait(self.poll_seconds)

    # --- one job ----------------------------------------------------------------------------------------------

    def run_once(self) -> str | None:
        job = self.store.claim(self.worker_id, self.lease_seconds)
        if job is None:
            return None
        with _LeaseRenewer(self.store, job["job_id"], self.worker_id, max(1.0, self.lease_seconds / 3)):
            self._process(job)
        return job["job_id"]

    def _checkpoint(self, job_id: str) -> None:
        if self.store.cancel_requested(job_id):
            raise IngestCancelled(f"Job {job_id} was cancelled.")

    def _process(self, job: dict) -> None:
        job_id, worker = job["job_id"], self.worker_id
        stage = "extracting"
        try:
            self._checkpoint(job_id)
            content = Path(job["payload_path"]).read_bytes()
            self.store.transition(job_id, "extracting", worker_id=worker, progress={}, error=None)

            def pages(done: int, total: int) -> None:
                self.store.progress(job_id, worker, pages_done=done, pages_total=total)

            document, transcription = self.service.load_upload(job["kind"], job["filename"], content, pages)
            summary = (document.metadata.get("extraction") or {}).get("summary")
            issues = self.service.pipeline.partial_issues(document)
            base_report = {"extraction": summary, "transcription": transcription}
            if issues and not job["allow_partial"]:
                self.store.transition(
                    job_id, "needs_review", worker_id=worker, warnings=job["warnings"] + issues, report=base_report
                )
                return
            if issues:
                document.metadata["partial_publication"] = {
                    "pages": sorted({page for issue in issues for page in issue.get("pages", [])}),
                    "reasons": [issue["code"] for issue in issues],
                    "accepted_at": datetime.now(UTC).isoformat(),
                    "job_id": job_id,
                }
            self._checkpoint(job_id)

            stage = "chunking"
            self.store.transition(job_id, "chunking", worker_id=worker, warnings=job["warnings"] + issues)
            prepared = self.service.pipeline.prepare_document(document, content)
            if job.get("groups"):  # restricted before it is published, so it is never public, even briefly
                self.service.metadata_store.set_document_groups(prepared.document.metadata["source_key"], job["groups"])
            self.store.progress(job_id, worker, chunks=len(prepared.chunks))
            self._checkpoint(job_id)

            stage = "embedding"
            self.store.transition(job_id, "embedding", worker_id=worker)

            def vectors(done: int, total: int) -> None:
                self.store.progress(job_id, worker, vectors_done=done, vectors_total=total)

            def publishing() -> None:
                self.store.transition(job_id, "publishing", worker_id=worker)

            hooks = PublishHooks(
                progress=vectors, checkpoint=lambda: self._checkpoint(job_id), before_publish=publishing
            )
            result = self.service.pipeline.publish(prepared, hooks=hooks)
            stage = "publishing"
            if self.store.get(job_id)["status"] == "embedding":  # unchanged revision: nothing was published
                self.store.progress(job_id, worker, vectors_done=result.chunks_added, vectors_total=result.chunks_added)
                publishing()
            report = {**result.report(), "issues": issues, "transcription": transcription}
            self.store.transition(job_id, "completed", worker_id=worker, report=report, doc_id=result.doc_id)
            remove_payload(self.jobs_dir, job_id)
        except IngestCancelled:
            self.store.transition(job_id, "cancelled", worker_id=worker)
            remove_payload(self.jobs_dir, job_id)
        except Exception as exc:  # noqa: BLE001 - any failure is recorded on the job, not raised into the worker loop
            logger.warning("Ingest job %s failed at %s (%s)", job_id, stage, type(exc).__name__)
            self.store.transition(job_id, "failed", worker_id=worker, error=classify_error(exc, stage))
