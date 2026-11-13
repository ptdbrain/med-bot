# OCR extraction foundation (sub-project A) — design

Date: 2026-11-11. Scope agreed in chat: Task 3 (extraction schema) + Task 4 (PDF text/scan/mixed and
image OCR) of `docs/superpowers/plans/2026-09-22-rag-quality-completion.md`. Normalization, header/footer
removal, reading order and table recovery (Task 5) are sub-project B and build on the blocks defined here.
The user asked to implement directly after approving the decomposition and the three technical decisions;
there was no separate written-spec review.

## Goals

- Scanned PDFs and educational images become searchable text with page-level citations (Vietnamese + English).
- Good native-text PDF pages are never OCR'd; blank pages are not OCR'd.
- Every PDF ingest produces a per-page extraction report; a document with no usable page fails instead of
  "succeeding" with zero chunks.
- Default tests stay offline with injected fake OCR; live OCR is opt-in.

## Decisions

1. **Engines.** `OCRProvider` adapters: `mock` (demo profile, images only), `tesseract` (default for the
   `local` profile; system binary + `vie`/`eng` traineddata via `pytesseract`), `paddle` (optional PaddleOCR,
   lazy import; needs a Python version that paddlepaddle publishes wheels for). `none` disables OCR. A
   provider must not silently fall back to an English-only model when Vietnamese was requested.
2. **Rendering.** `pypdfium2` (Apache/BSD wheels for every Python version) becomes a core dependency. It
   renders one page at a time in grayscale and also reports image-object coverage and native text rectangles.
   PNG encoding is done in-house so rendering needs neither Pillow nor numpy; OCR adapters decode with Pillow.
3. **Chunker contract unchanged.** Loaders still emit Markdown with `<!-- page:N -->` markers; text-only PDFs
   produce byte-identical text to the previous loader. Blocks live in memory for sub-project B; the persisted
   `Document.metadata["extraction"]` holds a compact per-page report (no duplicated text).
4. **PaddleOCR in-process** behind the same interface; no separate OCR worker.

## Data model (`app/schemas/extraction.py`)

- `TextBlock(block_id, page_number, kind, text, bbox, method, confidence)`; bbox is normalized
  `(x0, y0, x1, y1)` in `[0, 1]`, origin top-left; text is NFC; `confidence=None` means "not provided" and is
  distinct from `0.0`.
- `OCRResult(blocks, confidence, warnings)`.
- `PageExtraction(page_number, classification, blocks, warnings, metrics, status)` with
  classification `text|scan|mixed|blank` and status `usable|review|failed|blank`.
- `ExtractionReport(pages, ocr_provider, fingerprint)` with `summary()` and compact `to_dict()`.

## Page flow (`PdfLoader`)

1. `pypdf` extracts native text (unchanged behaviour); `pypdfium2` reports image coverage and text rects.
   Encrypted, corrupt or over-limit PDFs raise `ExtractionError` with a code.
2. `classify_page(text, image_coverage, has_visual_content)`:
   no text → `scan` if there is an image, else `blank`; garbled text (low letter ratio / replacement chars) →
   `scan`; usable text with an image covering ≥30% of the page, or very short text plus an image → `mixed`;
   otherwise `text`.
3. `scan`/`mixed` pages are rendered (250 DPI default, downscaled above 25 MP with a `page_downscaled` warning)
   and OCR'd once. For `mixed`, OCR lines mostly covered by native text rectangles are dropped so text is not
   duplicated. Character-weighted OCR confidence below the configured threshold adds `low_ocr_confidence` and
   status `review`.
4. Without a real OCR provider (`none`/`mock`), scan pages get `ocr_unavailable`; OCR exceptions give
   `ocr_failed`. If no page is usable the loader raises `ExtractionError("no_usable_text")` naming the pages.
5. When OCR contributed text, the OCR fingerprint (provider, revision, languages, DPI, pixel cap) is folded into
   `content_revision`, so changing OCR configuration yields a new revision.

Images use the same provider (`page_number=1`). The mock caption is indexed only when
`IMAGE_CAPTION_PROVIDER=mock` (demo profile); the local profile indexes OCR text only.

## Configuration

`OCR_PROVIDER` (demo: `mock`, local: `tesseract`), `OCR_LANGUAGES=vi,en`, `OCR_PDF_DPI=250`,
`OCR_MAX_PAGES=1000`, `OCR_MAX_PIXELS=25000000`, `OCR_MIN_CONFIDENCE=0.6`, `TESSERACT_CMD`,
`IMAGE_CAPTION_PROVIDER` (demo: `mock`, local: `none`). `scripts.doctor` reports OCR readiness.

## Verification

Offline: schema validation, page classification, adapter parsing with fake engines, PDF fixtures built in
tests (text/scan/mixed/blank/encrypted/corrupt), service-level ingest of a scanned PDF with citations.
Live (opt-in): `python -m scripts.run_ocr_eval` renders Vietnamese/English fixtures (clean, blurred, rotated),
reports CER/WER per variant; the ≤5% clean-scan CER target applies to these fixtures only.

## Results (2026-11-11, Fedora 45, Python 3.15, Tesseract 5.5.4 + Fedora `vie`/`eng` langpack 4.1.0)

`python -m scripts.run_ocr_eval --provider tesseract` with LiberationSans: CER 0.000 on clean and blurred
images and on the clean scanned PDF for both languages; rotated (2°) CER 0.005 (vi and en); no lost
numbers/units/negations; mean confidence ≈0.95; ≈0.2 s per image on CPU. An end-to-end `RAGService` run
(text page + scanned page, hybrid chat) cited the OCR'd page 2 correctly but read "đột quỵ" as "đột quy",
so diacritic errors occur even on clean synthetic text. These fixtures are easy (rendered font, white
background); real scans, photos, multi-column pages and tables have not been measured. The PaddleOCR
adapter is covered by fake-engine tests only.
