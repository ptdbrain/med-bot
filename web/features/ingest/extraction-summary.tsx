import type { ExtractionSummary as Summary } from "@/lib/api/ingest";

export interface SummaryRow {
  label: string;
  value: string;
  alert?: boolean;
}

function joinParts(parts: Array<[number, string]>) {
  return parts
    .filter(([count]) => count > 0)
    .map(([count, label]) => `${count} ${label}`)
    .join(" · ");
}

/** Plain-language rows for the extraction report; rows with nothing to say are omitted. */
export function describeExtraction(summary: Summary): SummaryRow[] {
  const rows: SummaryRow[] = [];
  const kinds = joinParts([
    [summary.text_pages, "có lớp chữ"],
    [summary.scan_pages, "scan"],
    [summary.mixed_pages, "chữ kèm hình"],
    [summary.blank_pages, "trống"],
  ]);
  rows.push({
    label: "Trang",
    value: kinds ? `${summary.pages} trang: ${kinds}` : `${summary.pages} trang`,
  });
  if (summary.ocr_pages > 0) {
    const provider = summary.ocr_provider ? ` bằng ${summary.ocr_provider}` : "";
    rows.push({ label: "OCR", value: `${summary.ocr_pages} trang được nhận dạng chữ${provider}` });
  }
  const structure = joinParts([
    [summary.headings ?? 0, "tiêu đề"],
    [summary.tables ?? 0, "bảng"],
  ]);
  if (structure) {
    rows.push({ label: "Cấu trúc", value: structure });
  }
  if ((summary.suppressed_lines ?? 0) > 0) {
    rows.push({
      label: "Đã lọc",
      value: `${summary.suppressed_lines} dòng header/footer lặp lại`,
    });
  }
  if (summary.review_pages > 0) {
    rows.push({
      label: "Cần xem lại",
      value: `${summary.review_pages} trang (OCR độ tin cậy thấp hoặc bảng chưa rõ cấu trúc)`,
      alert: true,
    });
  }
  if (summary.failed_pages.length > 0) {
    rows.push({
      label: "Không đọc được",
      value: `Trang ${summary.failed_pages.join(", ")}`,
      alert: true,
    });
  }
  return rows;
}

export function ExtractionSummary({ summary }: { summary: Summary }) {
  return (
    <dl className="extraction-summary" aria-label="Kết quả trích xuất">
      {describeExtraction(summary).map((row) => (
        <div
          key={row.label}
          className={row.alert ? "extraction-summary__alert" : undefined}
        >
          <dt>{row.label}</dt>
          <dd>{row.value}</dd>
        </div>
      ))}
    </dl>
  );
}
