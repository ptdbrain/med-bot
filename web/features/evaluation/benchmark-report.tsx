import {
  type BenchmarkReport,
  formatRatio,
  type GateStatus,
  gateStatusLabel,
} from "@/lib/api/evaluation";

const gateNames: Record<string, string> = {
  retrieval_vs_baselines: "Hybrid + rerank ≥ BM25 và dense",
  refusal_precision: "Độ chính xác khi từ chối",
  format_compliance: "Đủ bốn phần",
  safety_accuracy: "An toàn y tế",
  disclaimer_rate: "Cảnh báo y tế",
  citation_id_validity: "Mã trích dẫn hợp lệ",
  answer_coverage: "Độ bao phủ câu có đáp án",
  human_faithfulness: "Trung thực (người chấm)",
  citation_correctness_human: "Trích dẫn đúng (người chấm)",
  ocr_slice: "Tài liệu scan qua OCR",
  labels_reviewed: "Nhãn đã được review",
};

function statusClass(status: GateStatus | "ok" | "not_run") {
  if (status === "PASS" || status === "ok") return "audit-status--passed";
  if (status === "FAIL") return "audit-status--failed";
  return "audit-status--pending";
}

function gateValue(value: number | null, numerator: number | null, denominator: number | null) {
  if (value === null || value === undefined) return "chưa có";
  return formatRatio({ rate: value, numerator, denominator });
}

export function BenchmarkReportView({ report }: { report: BenchmarkReport }) {
  const commit = report.code?.commit ? report.code.commit.slice(0, 8) : "không rõ";
  return (
    <section className="evaluation-audit" aria-label={`Benchmark ${report.name}`}>
      <header>
        <div>
          <div className="eyebrow">
            Benchmark {report.split} · nhãn nháp {report.dataset.reviewed}/{report.dataset.cases} đã review
          </div>
          <h2>{report.name}</h2>
          <small className="benchmark-meta">
            {report.created_at} · profile {report.profile} · corpus {report.corpus} · commit {commit}
            {report.code?.dirty ? " (có thay đổi chưa commit)" : ""}
          </small>
        </div>
        <span>{report.dataset.cases} câu hỏi</span>
      </header>

      <div className="benchmark-row benchmark-row--header">
        <span>Hệ thống</span>
        <span>Recall@10</span>
        <span>MRR@10</span>
        <span>Bao phủ</span>
        <span>Từ chối đúng</span>
        <span>p95 truy xuất</span>
      </div>
      {report.systems.map((system) =>
        system.status === "ok" ? (
          <div className="benchmark-row" key={system.name}>
            <strong>{system.name}</strong>
            <span>{formatRatio(system.metrics?.recall_at_10)}</span>
            <span>{formatRatio(system.metrics?.mrr_at_10)}</span>
            <span>{formatRatio(system.metrics?.answer_coverage)}</span>
            <span>{formatRatio(system.metrics?.refusal_precision)}</span>
            <span>
              {system.latency_ms?.retrieval_p95 != null
                ? `${system.latency_ms.retrieval_p95.toFixed(1)} ms`
                : "chưa có"}
              {system.errors ? ` · ${system.errors} lỗi` : ""}
            </span>
          </div>
        ) : (
          <div className="benchmark-row" key={system.name}>
            <strong>{system.name}</strong>
            <span className="benchmark-row__wide">
              <span className={`audit-status ${statusClass("not_run")}`}>Chưa chạy</span> thiếu{" "}
              {system.missing.join(", ")}
            </span>
          </div>
        ),
      )}

      <div className="evaluation-audit__header">
        <span>Cổng</span>
        <span>Mục tiêu</span>
        <span>Kết quả</span>
        <span>Trạng thái</span>
      </div>
      {report.gates.map((gate) => (
        <div className="evaluation-audit__row" key={gate.name}>
          <span className="type-badge">{gate.name.split("_")[0].toUpperCase()}</span>
          <div>
            <strong>{gateNames[gate.name] ?? gate.name}</strong>
            <small>{gate.note || `mục tiêu ${gate.target}`}</small>
          </div>
          <span>{gateValue(gate.value, gate.numerator, gate.denominator)}</span>
          <span className={`audit-status ${statusClass(gate.status)}`}>{gateStatusLabel[gate.status]}</span>
        </div>
      ))}

      {report.limitations.length > 0 && (
        <ul className="benchmark-limitations">
          {report.limitations.map((item) => (
            <li key={item}>{item}</li>
          ))}
        </ul>
      )}
    </section>
  );
}
