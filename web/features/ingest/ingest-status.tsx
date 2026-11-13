"use client";

import {
  AlertTriangle,
  CheckCircle2,
  CircleDashed,
  FileText,
  LoaderCircle,
  RotateCcw,
  Upload,
  XCircle,
} from "lucide-react";

import {
  ExtractionSummary,
  type SummaryRow,
} from "@/features/ingest/extraction-summary";
import {
  type ChunkingReport,
  type IngestJob,
  type JobStatus,
  isJobFinished,
} from "@/lib/api/ingest";

/** The stages a job passes through, in order; `completed` is reached only after publishing. */
export const JOB_STAGES: Array<{ status: JobStatus; label: string }> = [
  { status: "queued", label: "Chờ xử lý" },
  { status: "extracting", label: "Trích xuất" },
  { status: "chunking", label: "Chia đoạn" },
  { status: "embedding", label: "Lập chỉ mục" },
  { status: "publishing", label: "Xuất bản" },
];

const STAGE_NAMES: Record<string, string> = {
  queued: "chờ xử lý",
  extracting: "trích xuất",
  chunking: "chia đoạn",
  embedding: "lập chỉ mục",
  publishing: "xuất bản",
};

export const STATUS_LABELS: Record<JobStatus, string> = {
  queued: "Đang chờ",
  extracting: "Đang trích xuất",
  chunking: "Đang chia đoạn",
  embedding: "Đang lập chỉ mục",
  publishing: "Đang xuất bản",
  completed: "Hoàn tất",
  needs_review: "Cần xem lại",
  failed: "Thất bại",
  cancelled: "Đã hủy",
};

export type JobTone = "progress" | "success" | "warning" | "danger" | "muted";

export function jobTone(status: JobStatus): JobTone {
  if (status === "completed") return "success";
  if (status === "needs_review") return "warning";
  if (status === "failed") return "danger";
  if (status === "cancelled") return "muted";
  return "progress";
}

function count(done: number | undefined, total: number | undefined, unit: string) {
  return total ? `${done ?? 0}/${total} ${unit}` : null;
}

/** One plain-language line about where the job is; announced to screen readers. */
export function describeProgress(job: IngestJob): string {
  const { progress, status } = job;
  switch (status) {
    case "queued":
      return job.attempts > 1 ? "Đang chờ chạy lại." : "Đang chờ worker xử lý.";
    case "extracting":
      return count(progress.pages_done, progress.pages_total, "trang") ?? "Đang đọc tệp.";
    case "chunking":
      return progress.chunks ? `${progress.chunks} đoạn` : "Đang chia đoạn theo cấu trúc.";
    case "embedding":
      return count(progress.vectors_done, progress.vectors_total, "vector") ?? "Đang tạo vector.";
    case "publishing":
      return "Đang chuyển sang phiên bản mới.";
    case "completed": {
      const chunks = job.report?.chunks ?? progress.chunks ?? 0;
      return job.report?.status === "unchanged"
        ? `Nội dung không đổi so với bản đang dùng (${chunks} đoạn).`
        : `Đã lập chỉ mục ${chunks} đoạn.`;
    }
    case "needs_review":
      return "Chưa xuất bản: trích xuất chưa đầy đủ, cần bạn xác nhận.";
    case "failed":
      return job.error
        ? `Lỗi ở bước ${STAGE_NAMES[job.error.stage] ?? job.error.stage}: ${job.error.message}`
        : "Job thất bại.";
    case "cancelled":
      return "Đã hủy; không có gì được xuất bản.";
  }
}

/** Rows for the chunk report; rows with nothing to say are omitted. */
export function describeChunking(report: ChunkingReport): SummaryRow[] {
  const rows: SummaryRow[] = [
    {
      label: "Đoạn",
      value: `${report.chunks} đoạn · trung vị ${report.token_p50} token, lớn nhất ${report.token_max}`,
    },
  ];
  if (report.below_min_tokens > 0) {
    rows.push({ label: "Đoạn ngắn", value: `${report.below_min_tokens} đoạn dưới mức tối thiểu` });
  }
  if (report.duplicates_merged > 0) {
    rows.push({ label: "Trùng lặp", value: `${report.duplicates_merged} đoạn giống hệt được gộp` });
  }
  if (report.ocr_chunks > 0) {
    const low = report.low_confidence_ocr_chunks;
    rows.push({
      label: "Từ OCR",
      value: `${report.ocr_chunks} đoạn${low ? `, ${low} đoạn độ tin cậy thấp` : ""}`,
      alert: low > 0,
    });
  }
  if (report.over_max_tokens > 0) {
    rows.push({ label: "Vượt giới hạn", value: `${report.over_max_tokens} đoạn`, alert: true });
  }
  return rows;
}

function stageState(job: IngestJob, index: number): "done" | "current" | "pending" {
  if (job.status === "completed") return "done";
  const position = JOB_STAGES.findIndex((stage) => stage.status === job.status);
  if (position === -1) {
    // Stopped (review, failed, cancelled): stages before the stopping point count as done.
    // A review stop happens after extraction finished, before chunking.
    const stopped = job.error?.stage ?? (job.status === "needs_review" ? "chunking" : "queued");
    const at = JOB_STAGES.findIndex((stage) => stage.status === stopped);
    return index < at ? "done" : "pending";
  }
  if (index < position) return "done";
  return index === position ? "current" : "pending";
}

function StatusIcon({ status }: { status: JobStatus }) {
  const tone = jobTone(status);
  if (tone === "success") return <CheckCircle2 size={18} aria-hidden="true" />;
  if (tone === "warning") return <AlertTriangle size={18} aria-hidden="true" />;
  if (tone === "danger") return <XCircle size={18} aria-hidden="true" />;
  if (tone === "muted") return <CircleDashed size={18} aria-hidden="true" />;
  return <LoaderCircle className="spin" size={18} aria-hidden="true" />;
}

export function IngestJobPanel({
  job,
  busy = false,
  onCancel,
  onRetry,
  onPublishAnyway,
}: {
  job: IngestJob;
  busy?: boolean;
  onCancel: () => void;
  onRetry: () => void;
  onPublishAnyway: () => void;
}) {
  const tone = jobTone(job.status);
  const finished = isJobFinished(job);
  const cancellable = !finished && job.status !== "publishing" && !job.cancel_requested;
  const issues = job.warnings.filter((issue) => issue.code !== "worker_restarted");
  const restarted = job.warnings.some((issue) => issue.code === "worker_restarted");
  const extraction = job.report?.extraction;
  const chunking = job.report?.chunking;

  return (
    <section className={`job-panel job-panel--${tone}`} aria-label={`Job ingest ${job.filename}`}>
      <header className="job-panel__header">
        <FileText size={18} aria-hidden="true" />
        <div>
          <strong>{job.filename}</strong>
          <small>
            {(job.size / 1024).toFixed(1)} KB
            {job.attempts > 1 ? ` · lần chạy ${job.attempts}` : ""}
          </small>
        </div>
        <span className={`status-badge status-badge--${tone}`}>
          <StatusIcon status={job.status} />
          {STATUS_LABELS[job.status]}
        </span>
      </header>

      <ol className="job-stages" aria-label="Các bước xử lý">
        {JOB_STAGES.map((stage, index) => {
          const state = stageState(job, index);
          return (
            <li
              key={stage.status}
              className={`job-stage job-stage--${state}`}
              aria-current={state === "current" ? "step" : undefined}
            >
              <span aria-hidden="true">{index + 1}</span>
              {stage.label}
              <span className="sr-only">
                {state === "done" ? " (xong)" : state === "current" ? " (đang chạy)" : ""}
              </span>
            </li>
          );
        })}
      </ol>

      <p className="job-progress" role="status" aria-live="polite">
        {describeProgress(job)}
        {job.cancel_requested && !finished ? " Đã yêu cầu hủy; job dừng ở điểm kiểm tra kế tiếp." : ""}
      </p>

      {restarted && (
        <p className="job-note">Lần xử lý trước bị dừng giữa chừng; job đã được chạy lại từ đầu.</p>
      )}

      {issues.length > 0 && (
        <ul className="job-issues" aria-label="Vấn đề cần xem lại">
          {issues.map((issue) => (
            <li key={`${issue.code}-${issue.message}`}>
              <AlertTriangle size={15} aria-hidden="true" />
              <span>{issue.message}</span>
            </li>
          ))}
        </ul>
      )}

      {job.status === "failed" && job.error && (
        <div className="inline-error" role="alert">
          {job.error.retryable
            ? "Lỗi tạm thời từ dịch vụ xử lý; có thể chạy lại."
            : "Tệp không xử lý được với cấu hình hiện tại; chạy lại sẽ cho kết quả tương tự."}
        </div>
      )}

      {(extraction || chunking) && (
        <div className="job-report">
          {extraction && <ExtractionSummary summary={extraction} />}
          {chunking && (
            <dl className="extraction-summary" aria-label="Kết quả chia đoạn">
              {describeChunking(chunking).map((row) => (
                <div key={row.label} className={row.alert ? "extraction-summary__alert" : undefined}>
                  <dt>{row.label}</dt>
                  <dd>{row.value}</dd>
                </div>
              ))}
            </dl>
          )}
        </div>
      )}

      {job.status === "completed" && job.doc_id && (
        <p className="job-note">
          Mã phiên bản <code>{job.doc_id}</code> · <a href="/documents">Xem trong kho tài liệu</a>
        </p>
      )}

      <div className="job-actions">
        {job.status === "needs_review" && (
          <button className="button button--primary" type="button" onClick={onPublishAnyway} disabled={busy}>
            <Upload size={16} aria-hidden="true" />
            Vẫn xuất bản
          </button>
        )}
        {job.status === "failed" && (
          <button className="button button--primary" type="button" onClick={onRetry} disabled={busy}>
            <RotateCcw size={16} aria-hidden="true" />
            Chạy lại
          </button>
        )}
        {(cancellable || job.status === "needs_review") && (
          <button className="button" type="button" onClick={onCancel} disabled={busy}>
            {job.status === "needs_review" ? "Bỏ qua" : "Hủy"}
          </button>
        )}
      </div>
    </section>
  );
}

export function RecentJobs({
  jobs,
  activeId,
  onSelect,
}: {
  jobs: IngestJob[];
  activeId: string | null;
  onSelect: (jobId: string) => void;
}) {
  if (jobs.length === 0) return null;
  return (
    <section className="recent-jobs" aria-labelledby="recent-jobs-heading">
      <h2 id="recent-jobs-heading">Job gần đây</h2>
      <ul>
        {jobs.map((job) => (
          <li key={job.job_id}>
            <button
              type="button"
              className={job.job_id === activeId ? "recent-job recent-job--active" : "recent-job"}
              onClick={() => onSelect(job.job_id)}
              aria-pressed={job.job_id === activeId}
            >
              <span className="recent-job__name">{job.filename}</span>
              <span className={`status-badge status-badge--${jobTone(job.status)}`}>
                {STATUS_LABELS[job.status]}
              </span>
            </button>
          </li>
        ))}
      </ul>
    </section>
  );
}
