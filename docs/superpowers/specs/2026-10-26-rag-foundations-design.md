# RAG foundations design

The user authorized the five priorities from the preceding audit. Implement them in the existing Python modules, preserving medical safety and all existing modes. Work in the current feature branch to retain the earlier uncommitted fixes; preserve unrelated edits and do not commit or publish.

## Approach

Improve the current deterministic pipeline rather than introducing a new framework. Stable source identity and content revision are separate: keep revision-specific document IDs for compatibility, but replace all active documents sharing a source identity. SQLite is authoritative for active chunks. A vector adapter filters inactive payloads, and a persisted cleanup queue handles stale vectors after successful metadata commits. Failed preparation preserves the old active revision. Raw-file activation is journaled in the chunk transaction: post-commit rename failures retain staged bytes, log deferral and retry at startup/later ingestion. URL raw storage is namespaced separately from uploads; explicit revision IDs cannot replace another source. This is recoverable consistency, not a distributed atomic transaction.

Add structure-aware HTML/DOCX parsing and optional token budgets via a tokenizer interface. Retain character limits and exact offsets. Preserve tables/list structure where possible; do not claim scanned-PDF OCR or full layout understanding. Deduplicate overlap during parent expansion and cap expanded context.

Create a synthetic, explicitly unreviewed retrieval benchmark with Vietnamese/no-accent/abbreviation/paraphrase/multi-source/unanswerable/noisy cases, explicit source relevance grades and supporting evidence. Split dev/test by query ID. Compute document Recall@k, nDCG@k, MRR, chunk evidence precision and latency; persist per-case results. Run identical queries across modes and optional contextual-indexing variants. Do not fabricate human-reviewed labels.

Contextual indexing is an opt-in deterministic section-summary context provider: enrich only indexed search text, keep original citation text unchanged. Measure on/off under isolated indexes; report regressions as well as gains. This is a transparent baseline for contextual retrieval, not full-document LLM-generated context or late chunking. Late chunking requires token-level embedding support and remains outside the no-real-model implementation scope.

## Verification

Regression tests first, then targeted tests, full backend tests, benchmark command, frontend tests/lint/build as needed. Include failure injection, restart behavior, legacy documents, source collisions, Unicode/oversized structural blocks, metric hand calculations and benchmark isolation. All medical answer paths keep the disclaimer and emergency-first behavior.
