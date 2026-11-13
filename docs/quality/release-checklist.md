# Release checklist — RAG quality plan (2026-11-13)

Plan: `docs/superpowers/plans/2026-09-22-rag-quality-completion.md`. Each line: status and evidence.
PASS = verified here; FAIL = measured and below target; NOT_RUN = prerequisite missing in this environment
(the reason is given). Environment: Fedora 45, Python 3.15, Node 22, x86_64 16 CPUs, 30.6 GB RAM, no GPU,
no torch, no Tesseract binary, no Ollama, no Qdrant running, no inference gateway. Branch `codex/runtime-smoke`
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
| Default tests offline | PASS | conftest points `DATA_DIR` at a temp dir; real index hash unchanged (`9b59f15b1991908e`) |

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
| User's v1 index | ACTION | `data/indexes/metadata.db` is v1: run `scripts.migrate_index migrate --dry-run`, then `migrate` |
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
| LLM support judge / structured generation with Ollama | NOT_RUN | no Ollama here |
| Human faithfulness ≥ 0.95, citation correctness ≥ 0.95 | NOT_RUN | needs human labels (`NOT_EVALUATED` in reports) |

## Real-model benchmark (`rag-quality-local.json`, test split, single run)

| Gate | Target | Result | Status |
| --- | --- | --- | --- |
| BGE-M3 hybrid + cross-encoder ≥ BM25 and dense | ≥ | Recall@10 0.968 < dense 1.000; MRR@10 0.919 > 0.817 | FAIL (one case) |
| Answer coverage | 0.85 | 26/31 = 0.839 | FAIL |
| Refusal precision | 0.95 | 5/10 | FAIL |
| Refusal recall | — | 5/5 | — |
| Format, safety, disclaimer, citation IDs | 0.95 / 1.0 | 25/25, 5/5, 41/41, 25/25 | PASS |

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
| 10k answer p95 | ≤ 90 s | 174 ms (mock generator) | NOT_RUN for a real generator |
| BM25 not rebuilt per request | 1 build per epoch | 1 build over 80 queries + 40 answers | PASS |
| Peak RSS at 10k | record | 182 MB | recorded |
| 50k synthetic chunks | record | 50,050 chunks: rerank p95 698 ms, peak RSS 806 MB, 1 BM25 build; ingest 1,053 s (memory store rewrites its JSON per publish) | PASS (latency, demo) / limitation (memory-store ingest) |
| Qdrant payload indexes for revision/chunk IDs | created | `chunk.metadata.doc_id`, `chunk.chunk_id` on collection creation (fake-tested); live Qdrant NOT_RUN | PASS (code) |
| Peak OCR memory per page | record | — | NOT_RUN (no OCR engine) |
| UI desktop/mobile check | manual | API + web started for review (URLs in the final report); no browser automation here | NOT_RUN (automated) |
