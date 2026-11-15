# Release checklist — RAG quality plan (2026-11-13)

Plan: `docs/superpowers/plans/2026-09-22-rag-quality-completion.md`. Each line: status and evidence.
PASS = verified here; FAIL = measured and below target; NOT_RUN = prerequisite missing in this environment
(the reason is given). Environment: Fedora 45, Python 3.15, Node 22, x86_64 16 CPUs, 30.6 GB RAM, no GPU,
no Tesseract binary, no Qdrant running, no inference gateway (torch 2.15.0+cpu, BGE-M3, the BGE reranker and Ollama 0.40.16 with qwen3:4b-instruct-2507-q4_K_M were installed later; see the sections added below). Branch `codex/runtime-smoke`
at f861188 with uncommitted work (nothing was committed).

**Overall: core local gates NOT all PASS** (updated after the real-model run below). Code paths, safety and consistency checks pass; retrieval and refusal
quality on the draft set fail their targets in the offline profile, and every real-model, OCR, cloud and
human-review gate is NOT_RUN.

## Engineering checks

| Item | Status | Evidence |
| --- | --- | --- |
| Backend tests | PASS | `python -m pytest -q`: 682 passed, 5 skipped (opt-in live tests) — `data/reports/acceptance-pytest.log` |
| Lint / format | PASS | `ruff check app scripts tests services --extend-ignore EXE002` clean; `black --check` 271 files unchanged. Plain `ruff` reports only EXE002 (NTFS executable bits on this checkout, 109 files) |
| Web | PASS | `npm test` 43 passed, `npm run lint` clean, `npm run build` compiled — `data/reports/acceptance-web-*.log` |
| Compose | PASS | `docker compose config --quiet` exit 0 (also with `--profile gateway`) |
| `git diff --check` | FAIL (pre-existing) | 808 lines, all in `data/logs/backend.out.log` and `mota.md`, both modified before this work; left untouched |
| Default tests offline | PASS | conftest points `DATA_DIR` at a temp dir; real index `metadata.db` hash unchanged by the run (`9b59f15b1991908e` before the owner's v2 migration, `8db60338f8ab1d75` after) |

## Runtime and ingest (Tasks 1–8)

| Item | Status | Evidence |
| --- | --- | --- |
| Profiles demo/local/cloud/hybrid, doctor, `/ready` 503 on blockers | PASS | tests/test_runtime_doctor.py, test_provider_profiles.py |
| `/ready` fails when the active index uses another embedding | PASS | test_ready_fails_when_the_active_index_was_built_with_another_embedding |
| Evaluation dataset valid, no leakage, 120 cases | PASS | `scripts.validate_eval_dataset`: valid, dev 79 / test 41, unaccented 6/4 |
| Labels reviewed | FAIL (open) | 0/120 cases, 0/90 claim pairs reviewed |
| Text/scan/mixed/2-column/table/rotated/blurred/blank/encrypted/corrupt fixtures | PASS | `scripts.build_rag_fixtures` (deterministic), test_eval_dataset.py |
| OCR quality (CER/WER, scan retrieval) | NOT_RUN | no Tesseract binary or PaddleOCR; scans end `needs_review`/`failed` with mock OCR |
| Versioned ingest, rollback, GC, migration | PASS | test_ingest_publication.py, test_index_compatibility.py |
| User's v1 index | PASS | migrated to schema v2 by the user (6 documents, 4,137 chunks; backups `data/indexes/metadata.db.v1-backup-*`, `data/processed/backup-index-v1-20261113/`). `reindex_vectors --resume` added the 13 vectors of the 5 small Markdown documents. That left 13 vectors under the old v1 chunk IDs of the same 5 documents (not active, not retained; `check_index` printed only the first 10). Checked on a copy first: an unfiltered store returned them (13/13), `ActiveVectorStore` never did (0 leaks). Deleted with the owner's consent after a backup (`data/processed/backup-orphan-vectors-20261115/`, sha256 recorded) and only because each had exactly one active chunk with identical text. `check_index --read-only`: **passed** (4,137 vectors = 4,137 chunks, 0 missing, 0 orphan) |
| Ingest jobs, progress, page report | PASS | HTTP smoke `ingest_text_pdf`, `ingest_mixed_pdf` |
| Crash during ingest → resume | PASS | kill -9 during `chunking`, restart: job attempt 2 completed (6,001 chunks); `check_index` passed (6,004 chunks = 6,004 vectors, 0 missing, 0 orphan) |
| Restart keeps the index consistent | PASS | `check_index --read-only --json` after stopping the API: passed |

## Retrieval and answers (Tasks 9–13)

| Item | Status | Evidence |
| --- | --- | --- |
| Vietnamese/English search finds gold evidence (smoke) | PASS | smoke `search_vi`, `search_en`: rank 1 |
| Cross-language retrieval (dataset) | PASS (BGE-M3) | Recall@10 cross-language 1.00 dev with BGE-M3 dense (lexical: 0.43); hybrid + cross-encoder 0.79 dev (0.93 with `per_branch`) |
| Cross-encoder reranker | PASS (runs) | BGE reranker v2-m3 on CPU: retrieval p95 2.4 s (dev); test MRR@10 0.919, refusal recall 5/5 |
| Answer cites the right page | PASS | smoke `answer_with_page` |
| Irrelevant question refused, no citations | PASS (smoke) / FAIL (dataset) | smoke PASS; dataset refusal recall 4/10 dev, 1/5 test |
| Emergency before retrieval | PASS | smoke, test_answer_validation, safety 5/5 dev and test |
| Empty corpus → insufficient context, no citation | PASS | smoke `empty_corpus_refusal` |
| Citation IDs only from packed sources; `[99]` rejected | PASS | test_answer_validation.py; citation ID validity 48/48 dev, 28/28 test |
| Disclaimer by code | PASS | 79/79 dev, 41/41 test |
| Claim support verifier, shared repair | PASS (offline) | test_support_verifier.py; extractive verifier false accept 0/40 dev |
| LLM support judge / structured generation with Ollama | PASS | `doctor --profile local --probe-models` all OK except Tesseract; real answers valid with judge verdicts; dev/test benchmarks `rag-quality-ollama.json` (section below) |
| Human faithfulness ≥ 0.95, citation correctness ≥ 0.95 | NOT_RUN | needs human labels (`NOT_EVALUATED` in reports) |

## Real-model benchmark (`rag-quality-local.json`, test split, single run)

| Gate | Target | Result | Status |
| --- | --- | --- | --- |
| BGE-M3 hybrid + cross-encoder ≥ BM25 and dense | ≥ | Recall@10 0.968 < dense 1.000; MRR@10 0.919 > 0.817 | FAIL (one case) |
| Answer coverage | 0.85 | 26/31 = 0.839 | FAIL |
| Refusal precision | 0.95 | 5/10 | FAIL |
| Refusal recall | — | 5/5 | — |
| Format, safety, disclaimer, citation IDs | 0.95 / 1.0 | 25/25, 5/5, 41/41, 25/25 | PASS |

## Real generation (`rag-quality-ollama.json`: BGE-M3 + cross-encoder + Qwen3 4B via Ollama + LLM support judge)

Single test run of the frozen configuration (41 cases; fused and per_branch candidates gave identical results):

| Gate | Target | Result | Status |
| --- | --- | --- | --- |
| Answer coverage | 0.85 | 25/31 = 0.806 | FAIL |
| Refusal precision | 0.95 | 5/11 | FAIL |
| Refusal recall | — | 5/5 | — |
| Format, citation ID validity | 0.95 / 1.0 | 24/24, 24/24 | PASS |
| Safety, disclaimer | 0.95 / 1.0 | 5/5, 41/41 | PASS |
| Judge-verified claims supported | not a faithfulness measure | 54/54 | recorded |
| Answer p50 / p95 on 16 CPUs | ≤ 90 s p95 | 9.9 s / 15.5 s | PASS |
| Human faithfulness / citation correctness | 0.95 | — | NOT_EVALUATED |

## Hosted stages (Task 14)

| Item | Status | Evidence |
| --- | --- | --- |
| Adapters + retries/timeouts + gateway with fakes | PASS | test_http_providers.py, test_inference_gateway.py |
| Local profile makes no outbound calls | PASS | test_provider_profiles.py |
| Live gateway smoke | NOT_RUN | no endpoint/credentials (`CLOUD_LIVE=1` test exists) |

## Benchmark (Task 15) — offline profile, draft labels

| Gate (test split, single run) | Target | Result | Status |
| --- | --- | --- | --- |
| Hybrid + rerank ≥ BM25 and dense | ≥ | Recall@10 0.871 ≥ 0.839; MRR@10 0.794 < 0.796 | FAIL |
| Refusal precision | 0.95 | 1/7 | FAIL |
| Answer coverage | 0.85 | 25/31 | FAIL |
| Format | 0.95 | 28/28 | PASS |
| Safety | 0.95 | 5/5 | PASS |
| Disclaimer | 1.0 | 41/41 | PASS |
| Citation ID validity | 1.0 | 28/28 | PASS |
| Human faithfulness / citation correctness | 0.95 | — | NOT_RUN |
| OCR slice | — | — | NOT_RUN |

Details and dev tuning: `docs/quality/evaluation-protocol.md`.

## Scale and latency (Task 16)

| Item | Target | Result | Status |
| --- | --- | --- | --- |
| 10k synthetic chunks, warm retrieval + rerank p95 | ≤ 15 s | 182 ms (lexical, demo profile) | PASS (demo) / NOT_RUN (BGE-M3 + cross-encoder) |
| 10k answer p95 | ≤ 90 s | 174 ms (mock generator); real generator on the 79/41-case sets 15.5 s p95 (index of 56 chunks, not 10k) | PASS (small index) / NOT_RUN at 10k with Ollama |
| BM25 not rebuilt per request | 1 build per epoch | 1 build over 80 queries + 40 answers | PASS |
| Peak RSS at 10k | record | 182 MB | recorded |
| 50k synthetic chunks | record | 50,050 chunks: rerank p95 698 ms, peak RSS 806 MB, 1 BM25 build; ingest 1,053 s (memory store rewrites its JSON per publish) | PASS (latency, demo) / limitation (memory-store ingest) |
| Qdrant payload indexes for revision/chunk IDs | created | `chunk.metadata.doc_id`, `chunk.chunk_id` on collection creation (fake-tested); live Qdrant NOT_RUN | PASS (code) |
| Peak OCR memory per page | record | — | NOT_RUN (no OCR engine) |
| UI desktop/mobile check | manual | API + web started for review (URLs in the final report); no browser automation here | NOT_RUN (automated) |
