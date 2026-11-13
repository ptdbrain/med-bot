# Ingest jobs with progress, partial-extraction review and UI status (Task 8) — design

Date: 2026-11-12. Scope: Task 8 of `docs/superpowers/plans/2026-09-22-rag-quality-completion.md`, on top of the
versioned publication of Task 7. The user asked to continue the plan directly; there was no separate spec review.

## Goals

- A large upload returns at once with a job ID; the user sees each stage, page/chunk/vector counts, warnings and
  the final report, and can cancel or retry. A job is never `completed` before its revision is published.
- A process that dies mid-job does not lose the job: another worker takes it over when the lease expires; OCR
  results already computed are reused.
- Partial extractions are never hidden behind a plain success: failed pages, or fewer usable pages than the
  revision being replaced, stop at `needs_review` until the user publishes anyway (`allow_partial`).

## Decisions

1. **Queue** (`app/jobs/ingest_jobs.py`): SQLite `data/indexes/ingest_jobs.db`, separate from the index metadata.
   States `queued → extracting → chunking → embedding → publishing → completed`, plus `needs_review`, `failed`,
   `cancelled`. `require_transition` rejects anything else; `completed` and `cancelled` are terminal; `failed` and
   `needs_review` may go back to `queued` (retry); a running state goes back to `queued` only when its lease expired
   (recovery). Uploads are staged in `data/jobs/<job_id>/` and removed when the job completes or is cancelled.
2. **Worker**: one thread in the API process (started by the app lifespan, `INGEST_WORKER_ENABLED`), because the
   index supports one writer process. It claims the oldest job with a lease (`INGEST_JOB_LEASE_SECONDS`), renews
   it on every progress update, and records a heartbeat row. There is no separate worker process: a second process
   would run its own garbage collection over revisions the first one is still staging.
3. **Stages and checkpoints**: extracting (PDF page progress), chunking, embedding (vector batches), publishing.
   Cancel is honoured between stages and between vector batches; once `publishing` starts it completes. A cancel
   or failure before publishing abandons the staged revision (Task 7 cleanup).
4. **Partial policy** (`assess_partial`): failed pages, or fewer usable pages than the active revision of the same
   source, give `needs_review` with page numbers; nothing is published. Retry with `allow_partial=true` publishes and
   stores `partial_publication` (pages, reasons, time) in the document metadata. A document without any usable text
   always fails. The legacy synchronous `/ingest/file` keeps publishing partial PDFs but returns a `report` with the
   same issues.
5. **Errors**: `{code, stage, message, retryable, provider}` without document text; timeouts and connection errors
   are retryable, invalid input is not.
6. **Upload checks** for jobs and the directory CLI: `Content-Length` above `MAX_UPLOAD_BYTES` → 413 before the form
   is parsed, a streamed size limit while staging, the extension list, and a magic-byte check per type. The legacy
   endpoints keep their current checks.
7. **OCR cache** (`app/ingestion/ocr/cache.py`): results keyed by the rendered page bytes and the OCR fingerprint
   (`data/indexes/ocr_cache/`), so a retried or resumed job does not repeat OCR.
8. **API**: `POST /ingest/jobs` (multipart `file`, `kind`, `allow_partial`; `Idempotency-Key` header) → 202
   `{job_id, status}`; `GET /ingest/jobs`, `GET /ingest/jobs/{id}`, `POST /ingest/jobs/{id}/cancel|retry`,
   `POST /ingest/jobs/sample` (sample corpus for the empty state); `GET /documents/{doc_id}/raw` serves the active
   revision's raw file only when it lies under `data/raw`. Chat sources add `doc_id` and `page_label`.
9. **UI**: the ingest page submits file uploads as jobs, polls the job, and shows file name, stage, counts,
   warnings, the extraction and chunk reports, and cancel / retry / publish-anyway; recent jobs stay listed after a
   reload. URLs stay synchronous. The document library offers the sample corpus when empty and a raw-file link;
   the evidence panel links to the cited PDF page.
10. **CLI** `scripts/ingest_directory.py`: lists eligible files, `--dry-run`, skips files whose bytes and index
    settings match the active revision, enqueues jobs for the API worker (`--wait` to follow them) or processes
    them in-process with `--process` when no worker is alive; JSON report.

## Not in scope

A separate worker process or broker, URL ingestion as a job, bounding boxes in the citation view (chunks carry
text offsets, not boxes), job history retention policies.

## Results (2026-11-12, Fedora 45, Python 3.15, Node 22)

- Backend: 24 job tests (state machine, leases and takeover after a simulated crash, stage order with completion
  only after publishing, idempotency key, failed and lost pages at review, publish-anyway provenance, all-empty
  failure, cancel queued and mid-embedding, provider timeout with retry, two jobs for one document, oversize before
  the form is read, magic bytes, legacy report, raw endpoint path check, sample corpus, directory CLI, OCR cache);
  full suite 487 passed, 3 skipped. Web: 39 Vitest tests (14 new: 5 for the job client, 9 for the status panel), ESLint clean, `next build` succeeds.
- HTTP smoke (uvicorn, real Tesseract 5.5.4 with vie/eng data from Fedora RPMs unpacked in a scratch folder, not
  installed): a 2-page text PDF, a scanned Vietnamese PDF and a page mixing native text with a scanned image were
  queued in under 10 ms each and completed in 1.2 s together; each was retrievable at once with its page number,
  the scan's raw file downloaded by document ID, and chat sources carried `doc_id`.
- Browser check (system Chrome through Playwright, `next dev`): upload → completed with the extraction and chunk
  report; a PDF with an unreadable page → "Cần xem lại" listing page 2 → "Vẫn xuất bản" → completed; the library
  shows "Xuất bản dù thiếu trang 2"; no horizontal overflow at 390 px. Found and fixed: the extraction step was not
  marked done on a review stop.
- Found and fixed while running the suite: the agent's PII redaction rewrote hash IDs containing a 12-digit
  segment (about 0.7% of chunk IDs), making those chunks fail evidence validation.
- Not measured: very large uploads over a slow network, a worker killed during real OCR of a long scan (covered by
  the simulated crash test only), multiple API processes (not supported).
