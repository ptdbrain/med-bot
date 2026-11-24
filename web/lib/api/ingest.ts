import { apiRequest } from "@/lib/api/client";

/** Per-document extraction summary returned for PDFs and images (absent for other sources). */
export interface ExtractionSummary {
  pages: number;
  text_pages: number;
  scan_pages: number;
  mixed_pages: number;
  blank_pages: number;
  ocr_pages: number;
  review_pages: number;
  failed_pages: number[];
  warnings: number;
  ocr_provider: string | null;
  // Added with layout recovery; older backends omit them.
  suppressed_lines?: number;
  tables?: number;
  headings?: number;
}

/** Per-document chunk report (token chunker); field names follow the backend. */
export interface ChunkingReport {
  chunks: number;
  token_counter: string;
  token_p50: number;
  token_p95: number;
  token_max: number;
  below_min_tokens: number;
  over_max_tokens: number;
  duplicates_merged: number;
  empty_dropped: number;
  table_header_repeats: number;
  token_splits: number;
  ocr_chunks: number;
  low_confidence_ocr_chunks: number;
}

export interface IngestResult {
  doc_id: string;
  title: string;
  chunks_added: number;
  source_path: string;
  source_type: string;
  extraction?: ExtractionSummary | null;
  chunking?: ChunkingReport | null;
  status?: string;
  transcription?: {
    text: string;
    provider: string;
    language: string | null;
    duration_seconds: number | null;
  };
}

export type MediaKind = "image" | "audio" | "video";

function upload(path: string, file: File) {
  const body = new FormData();
  body.append("file", file);
  return apiRequest<IngestResult>(path, {
    method: "POST",
    body,
  });
}

export function uploadDocument(file: File) {
  return upload("/ingest/file", file);
}

export function uploadMedia(file: File, kind: MediaKind) {
  const paths: Record<MediaKind, string> = {
    image: "/image/ingest",
    audio: "/voice/ingest",
    video: "/video/ingest",
  };
  return upload(paths[kind], file);
}

export function ingestUrl(url: string) {
  return apiRequest<IngestResult>("/ingest/url", {
    method: "POST",
    body: JSON.stringify({ url }),
  });
}

// --- Ingest jobs (asynchronous uploads with progress) -------------------------------------------------

export type UploadKind = "document" | MediaKind;

export type JobStatus =
  | "queued"
  | "extracting"
  | "chunking"
  | "embedding"
  | "publishing"
  | "completed"
  | "needs_review"
  | "failed"
  | "cancelled";

export interface JobProgress {
  pages_done?: number;
  pages_total?: number;
  chunks?: number;
  vectors_done?: number;
  vectors_total?: number;
}

/** Why a job stopped for review (failed pages, fewer usable pages) or a note about the run. */
export interface JobIssue {
  code: string;
  message: string;
  pages?: number[];
}

export interface JobError {
  code: string;
  stage: string;
  message: string;
  retryable: boolean;
  provider: string | null;
}

export interface JobReport {
  status?: string;
  revision_id?: string | null;
  previous_revision_id?: string | null;
  chunks?: number;
  extraction?: ExtractionSummary | null;
  chunking?: ChunkingReport | null;
  issues?: JobIssue[];
}

export interface IngestJob {
  job_id: string;
  kind: UploadKind;
  filename: string;
  size: number;
  status: JobStatus;
  allow_partial: boolean;
  attempts: number;
  cancel_requested: boolean;
  progress: JobProgress;
  warnings: JobIssue[];
  error: JobError | null;
  report: JobReport | null;
  doc_id: string | null;
  created_at: string | null;
  updated_at: string | null;
  finished_at: string | null;
}

export const FINISHED_JOB_STATUSES: ReadonlySet<JobStatus> = new Set([
  "completed",
  "needs_review",
  "failed",
  "cancelled",
]);

export function isJobFinished(job: Pick<IngestJob, "status">) {
  return FINISHED_JOB_STATUSES.has(job.status);
}

function newIdempotencyKey() {
  return typeof crypto !== "undefined" && "randomUUID" in crypto
    ? crypto.randomUUID()
    : `${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

/** Queue an upload; the same `idempotencyKey` never creates a second job (safe to resend). */
export function submitIngestJob(
  file: File,
  kind: UploadKind,
  options: {
    allowPartial?: boolean;
    idempotencyKey?: string;
    groups?: string;
  } = {},
) {
  const body = new FormData();
  body.append("file", file);
  body.append("kind", kind);
  body.append("allow_partial", options.allowPartial ? "true" : "false");
  // Comma-separated document groups; empty = every key may read the document.
  if (options.groups?.trim()) body.append("groups", options.groups.trim());
  return apiRequest<{ job_id: string; status: JobStatus }>("/ingest/jobs", {
    method: "POST",
    body,
    headers: {
      "Idempotency-Key": options.idempotencyKey ?? newIdempotencyKey(),
    },
  });
}

export function getIngestJob(jobId: string) {
  return apiRequest<IngestJob>(`/ingest/jobs/${encodeURIComponent(jobId)}`);
}

export function listIngestJobs(limit = 10) {
  return apiRequest<{ jobs: IngestJob[] }>(`/ingest/jobs?limit=${limit}`);
}

export function cancelIngestJob(jobId: string) {
  return apiRequest<IngestJob>(
    `/ingest/jobs/${encodeURIComponent(jobId)}/cancel`,
    {
      method: "POST",
    },
  );
}

/** Run a failed or reviewed job again; `allowPartial` publishes despite missing pages. */
export function retryIngestJob(
  jobId: string,
  options: { allowPartial?: boolean } = {},
) {
  return apiRequest<IngestJob>(
    `/ingest/jobs/${encodeURIComponent(jobId)}/retry`,
    {
      method: "POST",
      body: JSON.stringify(
        options.allowPartial === undefined
          ? {}
          : { allow_partial: options.allowPartial },
      ),
    },
  );
}

export function ingestSampleCorpus() {
  return apiRequest<{
    jobs: Array<{ job_id: string; status: JobStatus; filename: string }>;
  }>("/ingest/jobs/sample", { method: "POST" });
}
