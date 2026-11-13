# Token chunking, original parents and chunk quality (Task 6) — design

Date: 2026-11-12. Scope: Task 6 of `docs/superpowers/plans/2026-09-22-rag-quality-completion.md`, on top of the
Markdown that sub-projects A/B produce (`<!-- page:N -->` markers, `#` headings, `- ` lists, Markdown tables,
`Bảng N.` captions). The user asked to continue the plan directly; there was no separate written-spec review.

## Goals

- Chunks are sized in tokens of a named tokenizer (with revision), never in characters: target 500, overlap 80,
  advisory minimum 100, hard maximum 640, counted on the text that is actually embedded (document title +
  section title + optional context + body, plus the tokenizer's special tokens).
- Structure-aware splits: blocks are packed whole; an oversized table is split by rows with its caption and header
  row repeated; a list by items; a paragraph by sentences (Vietnamese/English, decimals and abbreviations kept);
  a single sentence longer than the budget by token offsets, always moving forward.
- Parents store the original section text, not a merge of overlapping chunks.
- Every chunk can be traced to its source text; exact duplicates are stored once without losing page citations.
- A per-document quality report (token p50/p95/max, tiny/empty/duplicate counts, OCR provenance).

## Decisions

1. **Token counters** extend `app/ingestion/tokenization.py` (the plan's `tokenizer.py` would duplicate it). Contract:
   `name`, `revision`, `special_tokens`, `count(text)`, `offsets(text) -> [(start, end)]`. `lexical` (regex words and
   punctuation, revision `1`), `tiktoken` (`decode_with_offsets`), `embedding` (Hugging Face fast tokenizer of
   `EMBEDDING_MODEL` with offset mapping; revision = snapshot commit when known; special tokens from the tokenizer).
   `TextChunker` keeps accepting count-only counters.
2. **Sections** are the same as `TextChunker`: a heading or a page marker starts a new section, so each chunk has
   exactly one page. A section is an exact slice of `Document.text` (a heading section starts after the `#` marks).
3. **Blocks and pieces.** Inside a section, blank lines separate blocks; table lines (`|`) and list items group by
   line. Pieces: paragraph → sentences, list → items with continuation lines, table → rows (header row and the
   `---` separator form one header piece), heading → one piece. A caption paragraph directly before a table belongs
   to the table.
4. **Packing.** Blocks are added whole while the chunk stays within the target. A block that does not fit starts a
   new chunk when the current one already has at least the minimum; a block larger than the target is packed piece
   by piece. A chunk below the minimum may grow up to the hard maximum instead of closing. A piece larger than the
   body budget is cut at token offsets (`split_by_tokens`). A section tail below the minimum is merged into the
   previous chunk when the result fits the hard maximum.
5. **Budget.** `body_budget = max - prefix - special_tokens`, `body_target = target - prefix`. The prefix (title and
   section title) may use at most a quarter of the maximum; a longer prefix is cut at token offsets, stored as
   `index_prefix` (used by `chunk_search_text`) and reported (`index_prefix_truncated`); the body is never cut
   silently. The final chunk is recounted exactly; `indexed_token_count` is stored per chunk.
6. **Overlap** is made of whole trailing sentences/list items of the previous chunk in the same section, at most
   `overlap_tokens`, never all of the previous chunk, and never table rows (table continuations repeat the header
   instead). The actual overlap is stored per chunk (`overlap_tokens`).
7. **Provenance.** `source_spans = [{page_number, start, end}]` with `offset_space="document_text"` (offsets into the
   normalized `Document.text`, end exclusive). `char_start/char_end` only when the chunk is one contiguous span. The
   Markdown text carries no extraction block IDs, so spans have none.
8. **Parents.** `TokenChunker.chunk_document` returns chunks, parents (one per section: the original section text
   with its document offsets) and the quality report. The pipeline passes parents to
   `SQLiteMetadataStore.replace_document_chunks(parents=...)`; without them the store still merges chunks (legacy).
9. **Duplicates.** Chunks with the same body text in one revision are stored once; later occurrences are kept in
   `source_occurrences` (page, label, section, parent, spans). Near-duplicates (a different number, unit or `không`)
   are never removed; detecting them is left to retrieval (Task 11). Chunks without any letter or digit are dropped
   and counted.
10. **Quality report** (`app/ingestion/chunk_quality.py`): `assess_chunks(chunks, *, min_tokens, max_tokens)` →
    counts, token p50/p95/max (body and indexed), below-minimum, over-maximum, duplicates merged, empty dropped,
    prefix truncations, table header repeats, token splits, OCR chunks and low-confidence OCR chunks. Stored in
    `Document.metadata["chunking"]` and returned as `IngestResult.chunking`; not copied into chunks.
11. **Config.** `CHUNK_UNIT=tokens` (default) or `chars` (the old `TextChunker`, rollback). Token settings are new
    names (`CHUNK_TOKEN_TARGET/OVERLAP/MIN/MAX`) so `CHUNK_SIZE=900` is never reinterpreted as tokens.
    `CHUNK_TOKENIZER=embedding` uses the embedding model's tokenizer; the `local` profile selects it and the doctor
    checks that `transformers` and the cached tokenizer are present. Changing any of these requires re-ingesting.
12. **Context.** With `CONTEXTUAL_INDEXING=true`, the extractive section lead is trimmed so the indexed text still
    fits the hard maximum.

## Not in scope

Near-duplicate detection, the ingest UI for the chunk report (Task 8), extraction block IDs inside spans, automatic
re-chunking of existing indexes, and tuning target/overlap (Task 15 compares 400/500/600 on the dev split).

## Verification

Offline unit tests with a word counter and the lexical counter (budgets, overlap at sentence boundaries, table rows
never cut with repeated header/caption, long sentence progress, deterministic IDs, parents without overlap
duplication, duplicates with occurrences, near-duplicates kept, short definitions kept and retrievable, prefix
truncation, spans that slice back to the chunk text, legacy `CHUNK_UNIT=chars`). Pipeline/API tests for stored
parents and the report. An opt-in live check of the BGE-M3 tokenizer (offsets and no truncation) when the tokenizer
is cached.

## Results (2026-11-12, Fedora 45, Python 3.15, transformers tokenizer for BAAI/bge-m3)

- Offline: 27 token-chunker tests, 6 report/pipeline/API tests, 3 config/legacy tests, 2 doctor tests; full
  backend suite 405 passed, 2 skipped (one is the opt-in live tokenizer test).
- Live BGE-M3 tokenizer (`MODELS_LIVE=1`, tokenizer files only, no model weights): fast tokenizer with offset
  mapping, 2 special tokens; every chunk's stored `indexed_token_count` equals a recount of `chunk_search_text`
  plus special tokens and is ≤ 640 (model limit 8192, so no truncation at embedding time).
- A generated 300-page Vietnamese Markdown lecture (~1 MB; paragraphs, lists, captioned tables of 3–40 rows):
  lexical 0.2 s, 728 chunks, tokens p50/p95/max 379/490/602; BGE-M3 3.9 s (about 2 s of it loading the
  tokenizer), 832 chunks, p50/p95/max 419/521/620, indexed max 631, 113 table continuations with repeated header,
  0 over the maximum, 0 token splits, every table row intact and every chunk slicing back to the source. The old
  character chunker took 1.9 s and made 1,769 chunks.
- A generated 3-page PDF through `RAGService` (lexical and BGE-M3): page citations kept, table continuation
  chunks start with `Table 1.` and the header row, parents hold the original page text, the one-line definition is
  its own `short_semantic_unit` chunk and is the top hybrid hit for its question.
- Found and fixed while measuring: a sentence ending in a unit (`mmol/L.`) was not treated as a sentence end, so
  whole paragraphs were cut at token offsets; token windows are now equal-sized; the tokenizer fingerprint is
  cached (it was recomputed per chunk: 48 s → 4 s on the 300-page document).
- The draft RAG-foundations dev split gives identical retrieval metrics with `chars` and `tokens`, because its
  documents are small enough to be one chunk either way; it cannot show whether token chunking helps.
- Not measured: real lecture PDFs and scans, retrieval quality on a corpus with long documents, and target sizes
  other than the 500/80/100/640 defaults (Task 15).
