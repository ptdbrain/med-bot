# Normalization and layout recovery (sub-project B) — design

Date: 2026-11-11. Scope: Task 5 of `docs/superpowers/plans/2026-09-22-rag-quality-completion.md`, built on the
blocks from sub-project A (`2026-11-11-ocr-extraction-design.md`), plus showing the extraction summary on the
web Ingest page. The user asked to implement everything directly ("làm toàn bộ"); there was no separate
written-spec review.

## Goals

- PDF pages (native text and OCR) come out in reading order, including two-column pages with a full-width
  title, figure captions or tables between the columns.
- Running headers, footers and page numbers are removed only when they repeat in the page margins of at least
  3 pages and 60% of content pages; every removed line is kept in the extraction report for audit.
- Headings, lists, tables and captions are recovered as Markdown blocks; tables keep row/cell association or
  are flagged `table_structure_uncertain` instead of inventing a grid.
- Normalization never changes numbers, units, decimals, negations, chemical names or identifiers
  (`Na+ 135.5 mmol/L`, `IL-6`, `beta-blocker`, `không`).
- The chunker contract stays: Markdown with `<!-- page:N -->` markers.

## Decisions

1. **Native positioned text from PDFium.** `PdfiumDocument.text_lines(page)` walks PDFium characters
   (unicode, box, font size, weight, generated/hyphen flags) and builds line segments: a new segment starts on a
   new baseline, when the cursor moves left, or after a horizontal gap wider than 1.5 em (so table cells and
   column gutters split). Pages with `/Rotate` ≠ 0, or where PDFium finds no characters, fall back to pypdf text
   without positions. pypdf still validates the file (encryption, corruption, page limit).
2. **`app/ingestion/layout.py` is pure geometry** (no PDFium/OCR imports) over `Line(text, bbox, method,
   confidence, font_size, bold)`:
   - rows by vertical overlap → table regions (≥3 rows, ≥2 aligned columns, and ≥3 columns or short cells or an
     adjacent `Bảng/Table` caption) → reading order (largest vertical gutter with ≥3 lines on each side; lines
     and tables crossing the gutter split the page into bands; recursion depth 2) → blocks.
   - Blocks: heading (font ≥1.25× body size, or a bold standalone short line; OCR uses line height ≥1.6×),
     list (bullet `• - + * ▪ …` or `1.`/`a)` markers with indented continuations), caption
     (`Bảng|Hình|Table|Figure|Biểu đồ|Sơ đồ N`), table, paragraph (split on vertical gap, first-line indent,
     short line ending a sentence, or column change). Native and OCR lines never share a block.
   - Unpositioned lines keep their order; only list lines are grouped.
3. **`app/ingestion/normalizer.py`.** `clean_text` (NFC, ligatures ﬁ/ﬂ…, NBSP/thin spaces → space, soft hyphen
   and zero-width characters removed, control characters dropped, space runs collapsed; no NFKC, so `m²` and
   `µ` stay). `normalize_block(text, kind=…, wrapped=…, vocabulary=…)`: paragraphs/headings/captions join
   wrapped lines only when `wrapped=True` (PDF/OCR); a line-final hyphen is removed only when both halves are
   lowercase letters and the joined word occurs elsewhere in the document while the hyphenated form does not;
   otherwise the hyphen is kept (`IL-6`, `beta-blocker`). Lists keep one item per line with `- ` bullets; tables
   are untouched. `find_repeated_margins(pages)` implements the header/footer rule (top/bottom 12% of the page,
   or first/last two lines without positions; digits are wildcards; lines in a font >1.15× body size are never
   candidates).
4. **Tables.** Markdown table with the first row as header; wrapped cell lines (rows filling only some columns,
   tight spacing) merge into the row above. A cell crossing column anchors marks the table
   `table_structure_uncertain` and the rows are written as `cell | cell` lines without a Markdown grid. A table
   that starts a page and continues a table ending the previous page with the same column count gets that
   header row repeated (metric `table_continued_from_page`).
5. **Schema (additive).** `TextBlock.level` (heading 1–6). `PageExtraction.suppressed` (text + header/footer
   reason) and `page_label` (from the PDF `/PageLabels`, so citations can tell PDF page index from printed
   label). `ExtractionReport.layout`; summary adds `suppressed_lines`, `tables`, `headings`. Chunks get
   `page_label` when present.
6. **Rollback.** `PDF_LAYOUT=blocks` (default) or `legacy`; legacy is sub-project A's output, byte-identical
   to the old loader for text-only PDFs. Existing documents keep their text until re-ingested.
7. **Images** run OCR lines through the same layout + normalization. **DOCX/HTML** keep their structure and
   get `clean_text`; DOCX `Title` becomes a level-1 heading.
8. **UI.** `/ingest/file` and `/image/ingest` already return `extraction` (summary). The Ingest page shows
   it as Vietnamese text (pages by type, OCR pages and provider, pages needing review, failed pages, removed
   header/footer lines, tables), never raw JSON.

## Not in scope

Layout-model or table-model adapters (PP-Structure, table transformers), printed page numbers inferred from
footers, rotated text inside figures, right-to-left scripts, and block-level `source_spans` on chunks (Task 6).

## Verification

Offline: normalizer unit tests (medical tokens, ligatures, hyphen evidence, lists, header/footer rule incl.
repeated mid-page sentences), layout unit tests on synthetic line geometry (two columns with spanning title,
table with wrapped cell, uncertain table, list continuation, multi-line heading, subscript), PDF tests with
hand-built fixtures (two columns, header/footer over 3 pages, legacy mode byte-identical, table continuation),
web Vitest for the summary component. Live: a generated Vietnamese two-column PDF (fpdf2 + Liberation Sans,
scratch only) through `PdfLoader` and the Tesseract path.

## Results (2026-11-11, Fedora 45, Python 3.15, pypdfium2 5.15.2, Tesseract 5.5.4)

- A generated 4-page Vietnamese lecture PDF (fpdf2 + Liberation Sans: two columns, full-width title, bold
  subheading, bullet list, captioned 3-column table, subscript, English line-end hyphen, running header and
  `Trang N` footer) comes out in column order with `#`/`###` headings, a `- ` list, a captioned Markdown table,
  `hypertension` de-hyphenated from document evidence, and 8 header/footer lines removed (audited).
- The same PDF rendered to images and OCR'd with Tesseract: same column order, header/footer removal and a
  correct 3-column table after splitting Tesseract lines at wide word gaps; Tesseract reads `•` as `»`, which
  is now a bullet. OCR character errors (e.g. `Khó` → `Kho`) remain and are not corrected.
- `scripts.run_ocr_eval` through the new path: CER 0.000 (clean/blur/scanned PDF, vi and en), 0.005 rotated.
- Speed on a generated 300-page text PDF: 2.8 s with layout vs 1.8 s legacy (pypdf text is now only read
  when PDFium has no text for a page).
- Not measured: real lecture PDFs, real scans, slides, multi-level or merged-cell tables. The rules are
  heuristic; `PDF_LAYOUT=legacy` is the rollback.
