import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { BenchmarkReportView } from "@/features/evaluation/benchmark-report";
import type { BenchmarkReport } from "@/lib/api/evaluation";

const report: BenchmarkReport = {
  name: "rag-test",
  split: "test",
  created_at: "2026-11-13T12:00:00+00:00",
  status: "DRAFT labels",
  profile: "demo",
  config_sha256: "abc",
  code: { commit: "f861188d77", dirty: true },
  dataset: { cases: 41, reviewed: 0 },
  corpus: "text_pdf",
  systems: [
    {
      name: "hybrid_lexical_rerank",
      status: "ok",
      missing: [],
      metrics: {
        recall_at_10: { numerator: 27, denominator: 31, rate: 27 / 31 },
        mrr_at_10: { numerator: 24.6, denominator: 31, rate: 24.6 / 31 },
        answer_coverage: { numerator: 25, denominator: 31, rate: 25 / 31 },
        refusal_precision: { numerator: 1, denominator: 7, rate: 1 / 7 },
      },
      latency_ms: { retrieval_p95: 30.3, answer_p95: 12 },
      errors: 0,
    },
    { name: "hybrid_cross_encoder", status: "not_run", missing: ["package:sentence_transformers"] },
  ],
  gates: [
    { name: "answer_coverage", target: 0.85, value: 25 / 31, numerator: 25, denominator: 31, status: "FAIL", note: "" },
    {
      name: "human_faithfulness",
      target: 0.95,
      value: null,
      numerator: null,
      denominator: null,
      status: "NOT_EVALUATED",
      note: "needs human claim labels",
    },
  ],
  limitations: ["Labels are author drafts."],
};

describe("benchmark report", () => {
  it("shows numerators, denominators, missing prerequisites and unevaluated gates", () => {
    render(<BenchmarkReportView report={report} />);

    expect(screen.getByText("0.871 (27/31)")).toBeInTheDocument();
    expect(screen.getByText(/thiếu package:sentence_transformers/)).toBeInTheDocument();
    expect(screen.getByText("Chưa đánh giá")).toBeInTheDocument();
    expect(screen.getByText("Chưa đạt")).toBeInTheDocument();
    expect(screen.getByText(/nhãn nháp 0\/41 đã review/)).toBeInTheDocument();
    expect(screen.getByText(/có thay đổi chưa commit/)).toBeInTheDocument();
  });
});
