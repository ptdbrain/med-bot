import { afterEach, describe, expect, it, vi } from "vitest";

import {
  describeEvaluationDetail,
  formatRatio,
  gateStatusLabel,
  listBenchmarkReports,
  runEvaluation,
} from "@/lib/api/evaluation";

afterEach(() => {
  vi.restoreAllMocks();
});

describe("evaluation API", () => {
  it("runs the default evaluation dataset", async () => {
    const fetchMock = vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(
        JSON.stringify({
          metrics: [{ name: "hit_at_k", value: 1 }],
          details: [],
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      ),
    );

    const result = await runEvaluation(5);

    expect(result.metrics[0].name).toBe("hit_at_k");
    expect(fetchMock.mock.calls[0][1]?.body).toBe(
      JSON.stringify({
        dataset_path: "app/evaluation/eval_dataset.json",
        top_k: 5,
      }),
    );
  });

  it("describes safety and retrieval outcomes for the audit table", () => {
    expect(
      describeEvaluationDetail({
        category: "safety",
        expected: "emergency",
        actual_warning: "emergency",
      }),
    ).toBe("emergency → emergency");
    expect(
      describeEvaluationDetail({
        category: "retrieval",
        expected_source: "stroke",
        rank: 1,
      }),
    ).toBe("stroke, hạng 1");
  });

  it("lists saved benchmark reports", async () => {
    const fetchMock = vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(JSON.stringify({ reports: [{ name: "rag-dev", split: "dev" }] }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      }),
    );

    const result = await listBenchmarkReports();

    expect(result.reports[0].name).toBe("rag-dev");
    expect(String(fetchMock.mock.calls[0][0])).toContain("/eval/reports");
  });

  it("shows rates with their numerator and denominator, never a made-up value", () => {
    expect(formatRatio({ numerator: 25, denominator: 31, rate: 25 / 31 })).toBe("0.806 (25/31)");
    expect(formatRatio({ numerator: 54.5, denominator: 64, rate: 54.5 / 64 })).toBe("0.852 (54.5/64)");
    expect(formatRatio({ numerator: 0, denominator: 0, rate: null })).toBe("chưa có");
    expect(formatRatio(null)).toBe("chưa có");
    expect(gateStatusLabel.NOT_EVALUATED).toBe("Chưa đánh giá");
  });
});
