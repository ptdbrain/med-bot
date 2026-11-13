# RAG Foundations Implementation Plan

**Goal:** Implement the five authorized RAG quality priorities without loading real models.
**Spec:** docs/superpowers/specs/2026-10-26-rag-foundations-design.md
**Architecture:** Existing adapters and SQLite remain; active revisions filter vector retrieval. Parsing/chunking and evaluation are independent modules with explicit interfaces.
**Tech Stack:** Python, pytest, FastAPI, SQLite, existing Next.js frontend.

## Global constraints
- Preserve AGENTS.md, existing uncommitted fixes and unrelated files; no commits/pushes.
- Preserve every medical disclaimer and emergency-first handling.
- Provider calls remain behind adapters; synthetic labels stay explicitly unreviewed.
- Execute in the existing feature checkout; preserve caller-visible defaults where feasible.

## Review focus
- Failure/restart during vector writes must not serve uncommitted revisions.
- Legacy content-hash IDs and source identity collisions must be handled.
- Unicode, tables/lists and oversized blocks must not break budgets or lose text.
- Benchmark labels must be explicit and metrics independently testable.
- Context enrichment must not contaminate citations or claim measured gains without evidence.

## Task 1: Recoverable source revision replacement
- [x] Add failing tests for changed file replacement, failed writes, legacy records, restart/cleanup and URL compatibility.
- [x] Implement source/revision metadata, transactional source replacement, cleanup queue and active vector adapter.
- [x] Verify document, URL, dense and API tests.

## Task 2: Structure and token budgets
- [x] Add failing parser/chunker tests, then implement HTML/DOCX structure and chunk token counter interface.
- [x] Wire chunk settings, merge overlapping parent text and cap parent contexts.
- [x] Verify offset fidelity, boundaries and fallback compatibility.

## Task 3: Labeled synthetic benchmark and comparisons
- [x] Add hand-calculated metric and benchmark isolation tests.
- [x] Add corpus/cases with dev/test splits and explicit unreviewed provenance.
- [x] Implement metrics, per-case audit and CLI comparisons across modes/indexing variants.

## Task 4: Optional contextual indexing
- [x] Add failing tests showing context helps search without changing citation text.
- [x] Implement deterministic context provider, setting and index enrichment.
- [x] Run on/off comparison and retain honest results.

## Task 5: Integration and review
- [x] Update README, configuration and audit results with reproducible commands and limitations.
- [x] Run whole backend suite, frontend checks and benchmark.
- [x] Request independent code review; fix important findings and record final evidence.

## Progress and decisions
- Authorized scope is the five prior recommendations; no additional approval step.
- Current branch is codex/runtime-smoke with pre-existing user edits; working in place avoids moving or committing those edits.

- Experiment rejected: a stricter lexical-coverage gate improved dev abstention but rejected valid paraphrases. Removed it rather than tuning on test queries; retain benchmark failures and existing relevance behavior.

## Completion evidence
- Ingestion/source identity: RED→GREEN on changed content, partial vector/metadata failures, deferred cleanup/restart, shared-reader refresh, empty revisions, image raw preservation, source-ID collisions and URL/upload namespaces.
- Raw recovery review finding: durable `raw_activations` rows commit with chunks; injected raw rename failure retains staged data and recovers on restart. Post-commit raw failures are logged/deferred, not reported as an index rollback.
- HTML table-cell review finding: separate paragraphs/lists preserve word boundaries (RED→GREEN).
- Full backend: 171 passed, 1 intentionally skipped removed learning MVP module, 4 subtests passed. Upstream TestClient deprecation warning remains.
- Ruff: `ruff check app tests scripts --ignore EXE002` passed (existing executable/shebang warnings excluded).
- Exact tokenizer smoke: cl100k_base, 15 Unicode chunks, maximum 30 tokens under a 32-token limit; no embedding or LLM model loaded.
- Independent review completed; all three important findings fixed with regression tests. No commits or changes to unrelated user files.
- Comparative reports: docs/evaluation/rag-foundations-dev.json and rag-foundations-test.json, 14 configurations per split. Contextual enrichment did not improve this fixture; near-topic abstention failures are retained and disclosed.
