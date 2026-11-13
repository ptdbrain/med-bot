import { apiRequest } from "@/lib/api/client";

export interface EvaluationMetric {
  name: string;
  value: number;
}

export interface EvaluationDetail extends Record<string, unknown> {
  category?: string;
  question?: string;
  mode?: string;
  passed?: boolean;
}

export interface EvaluationResponse {
  metrics: EvaluationMetric[];
  details: EvaluationDetail[];
}

export function describeEvaluationDetail(detail: EvaluationDetail) {
  if (detail.category === "safety") {
    return `${String(detail.expected ?? "không xác định")} → ${String(
      detail.actual_warning ?? "không có cảnh báo",
    )}`;
  }
  if (detail.category === "retrieval") {
    const rank = detail.rank ? `hạng ${String(detail.rank)}` : "không tìm thấy";
    return `${String(detail.expected_source ?? "nguồn")}, ${rank}`;
  }
  const sourceCount = Number(detail.source_count ?? 0);
  return `${String(detail.expected ?? "answer")}, ${sourceCount} nguồn`;
}

export function runEvaluation(topK: number) {
  return apiRequest<EvaluationResponse>("/eval/run", {
    method: "POST",
    body: JSON.stringify({
      dataset_path: "app/evaluation/eval_dataset.json",
      top_k: topK,
    }),
  });
}

export interface ReportMetric {
  numerator: number | null;
  denominator: number | null;
  rate: number | null;
  ci95?: [number | null, number | null] | null;
}

export type GateStatus = "PASS" | "FAIL" | "NOT_EVALUATED" | "NOT_RUN";

export interface ReportGate {
  name: string;
  target: number | string;
  value: number | null;
  numerator: number | null;
  denominator: number | null;
  status: GateStatus;
  note: string;
}

export interface ReportSystem {
  name: string;
  status: "ok" | "not_run";
  missing: string[];
  metrics?: Record<string, ReportMetric | null>;
  latency_ms?: { retrieval_p95: number | null; answer_p95: number | null };
  errors?: number;
  chunks?: number;
}

export interface BenchmarkReport {
  name: string;
  split: "dev" | "test";
  created_at: string;
  status: string;
  profile: string;
  config_sha256: string;
  code: { commit: string | null; dirty: boolean } | null;
  dataset: { cases: number; reviewed: number };
  corpus: string;
  systems: ReportSystem[];
  gates: ReportGate[];
  limitations: string[];
}

export function listBenchmarkReports() {
  return apiRequest<{ reports: BenchmarkReport[] }>("/eval/reports");
}

/** "0.806 (25/31)": the rate with its numerator and denominator; "chưa có" when it was not measured. */
export function formatRatio(metric: ReportMetric | null | undefined) {
  if (!metric || metric.rate === null || metric.rate === undefined) {
    return "chưa có";
  }
  const numerator = Number.isInteger(metric.numerator)
    ? String(metric.numerator)
    : Number(metric.numerator).toFixed(1);
  return `${metric.rate.toFixed(3)} (${numerator}/${metric.denominator})`;
}

export const gateStatusLabel: Record<GateStatus, string> = {
  PASS: "Đạt",
  FAIL: "Chưa đạt",
  NOT_EVALUATED: "Chưa đánh giá",
  NOT_RUN: "Chưa chạy",
};
