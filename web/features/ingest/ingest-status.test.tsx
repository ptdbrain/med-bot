import "@testing-library/jest-dom/vitest";
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import {
  describeChunking,
  describeProgress,
  IngestJobPanel,
  RecentJobs,
} from "@/features/ingest/ingest-status";
import type { IngestJob } from "@/lib/api/ingest";

afterEach(cleanup);

function job(overrides: Partial<IngestJob> = {}): IngestJob {
  return {
    job_id: "job-1",
    kind: "document",
    filename: "insulin.pdf",
    size: 20480,
    status: "queued",
    allow_partial: false,
    attempts: 1,
    cancel_requested: false,
    progress: {},
    warnings: [],
    error: null,
    report: null,
    doc_id: null,
    created_at: "2026-11-12T10:00:00+00:00",
    updated_at: null,
    finished_at: null,
    ...overrides,
  };
}

function renderPanel(value: IngestJob) {
  const handlers = { onCancel: vi.fn(), onRetry: vi.fn(), onPublishAnyway: vi.fn() };
  render(<IngestJobPanel job={value} {...handlers} />);
  return handlers;
}

describe("ingest job status", () => {
  it("shows a queued job with its name and a cancel action", () => {
    const handlers = renderPanel(job());

    expect(screen.getByText("insulin.pdf")).toBeInTheDocument();
    expect(screen.getByRole("status")).toHaveTextContent("Đang chờ worker xử lý.");
    fireEvent.click(screen.getByRole("button", { name: "Hủy" }));
    expect(handlers.onCancel).toHaveBeenCalledOnce();
  });

  it("shows the current stage and vector progress while embedding", () => {
    renderPanel(
      job({ status: "embedding", progress: { pages_done: 2, pages_total: 2, chunks: 12, vectors_done: 4, vectors_total: 12 } }),
    );

    expect(screen.getByRole("status")).toHaveTextContent("4/12 vector");
    const current = screen.getByText("Lập chỉ mục").closest("li");
    expect(current).toHaveAttribute("aria-current", "step");
    expect(screen.getByText("Trích xuất").closest("li")).toHaveClass("job-stage--done");
    expect(screen.queryByRole("button", { name: "Chạy lại" })).not.toBeInTheDocument();
  });

  it("does not offer cancel once publishing has started", () => {
    renderPanel(job({ status: "publishing" }));

    expect(screen.queryByRole("button", { name: "Hủy" })).not.toBeInTheDocument();
  });

  it("lists failed pages for review and offers publish anyway", () => {
    const handlers = renderPanel(
      job({
        status: "needs_review",
        warnings: [{ code: "pages_failed", message: "Không đọc được 1 trang (trang 2).", pages: [2] }],
        report: {
          extraction: {
            pages: 2,
            text_pages: 1,
            scan_pages: 1,
            mixed_pages: 0,
            blank_pages: 0,
            ocr_pages: 0,
            review_pages: 0,
            failed_pages: [2],
            warnings: 1,
            ocr_provider: "tesseract",
          },
        },
      }),
    );

    expect(screen.getByRole("list", { name: "Vấn đề cần xem lại" })).toHaveTextContent("trang 2");
    expect(screen.getByText("Trích xuất").closest("li")).toHaveClass("job-stage--done");
    expect(screen.getByText("Chia đoạn").closest("li")).toHaveClass("job-stage--pending");
    expect(screen.getByText("Không đọc được")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Vẫn xuất bản" }));
    expect(handlers.onPublishAnyway).toHaveBeenCalledOnce();
    expect(screen.getByRole("button", { name: "Bỏ qua" })).toBeInTheDocument();
  });

  it("explains a failure with its stage and offers retry", () => {
    const handlers = renderPanel(
      job({
        status: "failed",
        attempts: 2,
        error: {
          code: "provider_timeout",
          stage: "embedding",
          message: "embedding service timed out",
          retryable: true,
          provider: null,
        },
      }),
    );

    expect(screen.getByRole("status")).toHaveTextContent("Lỗi ở bước lập chỉ mục: embedding service timed out");
    expect(screen.getByRole("alert")).toHaveTextContent("có thể chạy lại");
    expect(screen.getByText(/lần chạy 2/)).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Chạy lại" }));
    expect(handlers.onRetry).toHaveBeenCalledOnce();
  });

  it("summarizes a completed job with its chunk report and revision", () => {
    renderPanel(
      job({
        status: "completed",
        doc_id: "pdf-abc123",
        report: {
          status: "published",
          chunks: 12,
          chunking: {
            chunks: 12,
            token_counter: "lexical",
            token_p50: 410,
            token_p95: 520,
            token_max: 601,
            below_min_tokens: 1,
            over_max_tokens: 0,
            duplicates_merged: 2,
            empty_dropped: 0,
            table_header_repeats: 0,
            token_splits: 0,
            ocr_chunks: 0,
            low_confidence_ocr_chunks: 0,
          },
        },
      }),
    );

    expect(screen.getByRole("status")).toHaveTextContent("Đã lập chỉ mục 12 đoạn.");
    expect(screen.getByLabelText("Kết quả chia đoạn")).toHaveTextContent("trung vị 410 token");
    expect(screen.getByText("pdf-abc123")).toBeInTheDocument();
    expect(screen.queryByRole("button")).not.toBeInTheDocument();
  });

  it("describes unchanged uploads and restarted workers in plain language", () => {
    expect(describeProgress(job({ status: "completed", report: { status: "unchanged", chunks: 3 } }))).toBe(
      "Nội dung không đổi so với bản đang dùng (3 đoạn).",
    );
    renderPanel(
      job({ status: "extracting", warnings: [{ code: "worker_restarted", message: "x" }], attempts: 2 }),
    );
    expect(screen.getByText(/chạy lại từ đầu/)).toBeInTheDocument();
    expect(screen.queryByRole("list", { name: "Vấn đề cần xem lại" })).not.toBeInTheDocument();
  });

  it("omits empty chunk report rows", () => {
    const rows = describeChunking({
      chunks: 2,
      token_counter: "lexical",
      token_p50: 50,
      token_p95: 60,
      token_max: 60,
      below_min_tokens: 0,
      over_max_tokens: 0,
      duplicates_merged: 0,
      empty_dropped: 0,
      table_header_repeats: 0,
      token_splits: 0,
      ocr_chunks: 1,
      low_confidence_ocr_chunks: 1,
    });

    expect(rows.map((row) => row.label)).toEqual(["Đoạn", "Từ OCR"]);
    expect(rows[1].alert).toBe(true);
  });

  it("lists recent jobs and selects one", () => {
    const onSelect = vi.fn();
    render(
      <RecentJobs
        jobs={[job(), job({ job_id: "job-2", filename: "scan.pdf", status: "failed" })]}
        activeId="job-1"
        onSelect={onSelect}
      />,
    );

    fireEvent.click(screen.getByRole("button", { name: /scan\.pdf/ }));
    expect(onSelect).toHaveBeenCalledWith("job-2");
    expect(screen.getByRole("button", { name: /insulin\.pdf/ })).toHaveAttribute("aria-pressed", "true");
  });
});
