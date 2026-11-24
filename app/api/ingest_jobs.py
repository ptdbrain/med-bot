"""Asynchronous ingest jobs: upload returns 202 at once; the worker thread does the work."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel
from starlette.datastructures import UploadFile

from app.ingestion.uploads import kind_for_extension
from app.jobs.ingest_jobs import IngestJobStore, UploadTooLarge, enqueue_upload, remove_payload
from app.retrieval.access_scope import normalize_groups
from app.security.access import ADMIN, ADMIN_INGEST

router = APIRouter(prefix="/ingest/jobs", tags=["ingest-jobs"])

# Room for multipart boundaries and form fields on top of the file itself.
MULTIPART_ALLOWANCE = 64 * 1024
TRUE_VALUES = {"1", "true", "yes", "on"}


class RetryRequest(BaseModel):
    allow_partial: bool | None = None


def _store(request: Request) -> IngestJobStore:
    return request.app.state.ingest_jobs


def _jobs_dir(request: Request) -> Path:
    return request.app.state.rag_service.settings.data_dir / "jobs"


def _job_or_404(request: Request, job_id: str) -> dict:
    job = _store(request).get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Không tìm thấy job ingest.")
    return job


@router.post("", status_code=202, dependencies=[ADMIN_INGEST])
async def create_job(request: Request) -> dict:
    settings = request.app.state.rag_service.settings
    length = request.headers.get("content-length", "")
    if length.isdigit() and int(length) > settings.max_upload_bytes + MULTIPART_ALLOWANCE:
        # Refused before the multipart body is read or spooled.
        raise HTTPException(status_code=413, detail="Tệp vượt quá giới hạn tải lên.")
    store = _store(request)
    key = request.headers.get("idempotency-key") or None
    if key and (existing := store.find_by_key(key)) is not None:
        return {"job_id": existing["job_id"], "status": existing["status"]}

    form = await request.form()
    upload = form.get("file")
    if not isinstance(upload, UploadFile):
        raise HTTPException(status_code=400, detail="Thiếu tệp tải lên (trường `file`).")
    kind = str(form.get("kind") or "document")
    allow_partial = str(form.get("allow_partial") or "false").strip().lower() in TRUE_VALUES
    try:
        groups = normalize_groups(str(form.get("groups") or "").split(","))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    try:
        job = await run_in_threadpool(
            enqueue_upload,
            store,
            jobs_dir=_jobs_dir(request),
            max_bytes=settings.max_upload_bytes,
            kind=kind,
            filename=upload.filename or "",
            stream=upload.file,
            allow_partial=allow_partial,
            idempotency_key=key,
            groups=groups or None,
        )
    except UploadTooLarge as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        await upload.close()
    return {"job_id": job["job_id"], "status": job["status"]}


@router.get("", dependencies=[ADMIN])
def list_jobs(request: Request, limit: int = 20) -> dict:
    return {"jobs": [IngestJobStore.public(job) for job in _store(request).list(min(max(limit, 1), 100))]}


@router.post("/sample", status_code=202, dependencies=[ADMIN_INGEST])
def ingest_sample_corpus(request: Request) -> dict:
    """Queue the bundled (fake, educational) sample corpus, e.g. from the empty document library."""
    settings = request.app.state.rag_service.settings
    folder = settings.sample_data_dir
    if not folder.is_dir():
        raise HTTPException(status_code=404, detail="Không tìm thấy thư mục tài liệu mẫu.")
    jobs = []
    for path in sorted(folder.iterdir()):
        if not path.is_file() or kind_for_extension(path.suffix.lower()) != "document":
            continue
        with path.open("rb") as stream:
            try:
                job = enqueue_upload(
                    _store(request),
                    jobs_dir=_jobs_dir(request),
                    max_bytes=settings.max_upload_bytes,
                    kind="document",
                    filename=path.name,
                    stream=stream,
                )
            except ValueError:
                continue  # wrong signature or too large: not part of the usable sample
        jobs.append({"job_id": job["job_id"], "status": job["status"], "filename": job["filename"]})
    return {"jobs": jobs}


@router.get("/{job_id}", dependencies=[ADMIN])
def get_job(job_id: str, request: Request) -> dict:
    return IngestJobStore.public(_job_or_404(request, job_id))


@router.post("/{job_id}/cancel", status_code=202, dependencies=[ADMIN])
def cancel_job(job_id: str, request: Request) -> dict:
    _job_or_404(request, job_id)
    try:
        job = _store(request).request_cancel(job_id)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if job["status"] == "cancelled":
        remove_payload(_jobs_dir(request), job_id)
    return IngestJobStore.public(job)


@router.post("/{job_id}/retry", status_code=202, dependencies=[ADMIN])
def retry_job(job_id: str, request: Request, payload: RetryRequest | None = None) -> dict:
    _job_or_404(request, job_id)
    try:
        job = _store(request).retry(job_id, allow_partial=payload.allow_partial if payload else None)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=f"Job không thể chạy lại: {exc}") from exc
    return IngestJobStore.public(job)
