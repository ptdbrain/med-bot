import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import {
  describeExtraction,
  ExtractionSummary,
} from "@/features/ingest/extraction-summary";
import type { ExtractionSummary as Summary } from "@/lib/api/ingest";

const base: Summary = {
  pages: 4,
  text_pages: 2,
  scan_pages: 1,
  mixed_pages: 0,
  blank_pages: 1,
  ocr_pages: 1,
  review_pages: 0,
  failed_pages: [],
  warnings: 0,
  ocr_provider: "tesseract",
  suppressed_lines: 6,
  tables: 2,
  headings: 3,
};

describe("extraction summary", () => {
  it("describes page kinds, OCR, structure and removed furniture in Vietnamese", () => {
    expect(describeExtraction(base)).toEqual([
      { label: "Trang", value: "4 trang: 2 có lớp chữ · 1 scan · 1 trống" },
      { label: "OCR", value: "1 trang được nhận dạng chữ bằng tesseract" },
      { label: "Cấu trúc", value: "3 tiêu đề · 2 bảng" },
      { label: "Đã lọc", value: "6 dòng header/footer lặp lại" },
    ]);
  });

  it("flags pages needing review and failed pages", () => {
    const rows = describeExtraction({
      ...base,
      review_pages: 2,
      failed_pages: [5, 7],
    });

    expect(rows.filter((row) => row.alert)).toEqual([
      {
        label: "Cần xem lại",
        value: "2 trang (OCR độ tin cậy thấp hoặc bảng chưa rõ cấu trúc)",
        alert: true,
      },
      { label: "Không đọc được", value: "Trang 5, 7", alert: true },
    ]);
  });

  it("tolerates summaries from backends without layout fields", () => {
    const legacy: Summary = {
      ...base,
      suppressed_lines: undefined,
      tables: undefined,
      headings: undefined,
      ocr_pages: 0,
    };

    expect(describeExtraction(legacy).map((row) => row.label)).toEqual(["Trang"]);
  });

  it("renders a labelled description list", () => {
    render(<ExtractionSummary summary={base} />);

    const list = screen.getByLabelText("Kết quả trích xuất");
    expect(list).toHaveTextContent("3 tiêu đề · 2 bảng");
  });
});
