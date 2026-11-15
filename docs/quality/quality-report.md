# Quality report — RAG quality plan, final acceptance (2026-11-13)

Statuses per acceptance line: `docs/quality/release-checklist.md`. Evaluation method and tuning:
`docs/quality/evaluation-protocol.md`. Nothing in this report is a claim about medical accuracy: the corpus is
self-authored and synthetic, and no evaluation label has been reviewed by a second person.

## Versions and hashes

| What | Value |
| --- | --- |
| Code | branch `codex/runtime-smoke`, HEAD `f861188`, working tree dirty (all plan work uncommitted) |
| Benchmark config `config/benchmarks/rag-quality.json` | sha256 `08e2a6fb4d9e7e2e…` now; the test run recorded `14b2dbe0c50e9d37…` — only the `frozen` notes changed afterwards (decision text and the determinism note); systems and settings are identical |
| Local real-model config `rag-quality-local.json` | sha256 `bee2d51c34294310…` (not run) |
| Evidence manifest | sha256 `6eba343e094f0fdf…` (12 documents, 98 evidence quotes) |
| Cases | dev `83d1f1e6b301d91b…` (79), test `5d7b8e039ce6b792…` (41); combined digest in reports `0c1f6b1534b875ae…` |
| Claim pairs | dev `ab08187aab8e0e20…` (60), test `f8b8217eac2efec4…` (30) |
| Benchmark index content (text PDFs, 56 chunks) | `ffb745c23212c899…` in both the dev and test runs |
| Runtime | Python 3.15.2, Node 22, Fedora 45 (Linux 7.3.3), x86_64 16 CPUs, 30.6 GB RAM, no GPU |
| Providers measured | demo profile: lexical vectors (memory store), BM25, lexical reranker, mock generator, extractive verifier, mock OCR |

## Test and build logs (this run)

| Command | Result | Log |
| --- | --- | --- |
| `python -m pytest -q` | 682 passed, 5 skipped (opt-in live tests: models, Qdrant, cloud) | `data/reports/acceptance-pytest.log` |
| `ruff check app scripts tests services --extend-ignore EXE002` | clean | `data/reports/acceptance-ruff.log` |
| `black --check app scripts tests services` | 271 files unchanged | `data/reports/acceptance-black.log` |
| `npm test` / `npm run lint` / `npm run build` (web) | 43 passed / clean / compiled | `data/reports/acceptance-web-*.log` |
| `docker compose config --quiet` | exit 0 | — |
| `git diff --check` | fails only in `data/logs/backend.out.log`, `mota.md` (pre-existing edits) | `data/reports/acceptance-diff-check.log` |
| `python -m scripts.validate_eval_dataset ...` | valid; review gate OPEN (0/120) | — |

`data/reports/` is git-ignored; copy the logs and reports elsewhere before cleaning the data directory.

## Live HTTP acceptance (API on 127.0.0.1:8010, demo profile, isolated `DATA_DIR`)

`python -m scripts.smoke_rag --base-url http://127.0.0.1:8010 --fixture-dir data/fixtures/rag` → **PASS**
(`data/reports/smoke.json`): health, ready, empty-corpus refusal, ingest text PDF (5 chunks) and mixed PDF
(page 2 scan skipped with a warning, `allow_partial`), scanned PDF `failed: no_usable_text` (WARN — expected
without a real OCR engine), Vietnamese and English search with gold evidence at rank 1, answer citing page 1,
irrelevant question refused without citations, emergency short-circuit, same-name replacement creating a new
revision while the other document stayed unchanged, delete.

By hand, outside the script:

- **Restart**: API stopped; `python -m scripts.check_index --read-only --json` → passed (1 document, 3 chunks,
  3 vectors, nothing missing or orphaned).
- **Crash and resume**: a 6,000-section document was uploaded, the API was killed with SIGKILL while the job was
  `chunking`, then restarted with `INGEST_JOB_LEASE_SECONDS=10`. The job was picked up again (attempt 2) and
  completed 26.5 s after the restart (6,001 chunks). `check_index` → passed: 6,004 chunks = 6,004 vectors,
  0 missing, 0 orphan.

## Benchmark (draft labels, offline profile)

Primary system `hybrid_lexical_rerank`. Dev after tuning; test = one run of the frozen configuration.

| Metric | Dev (79) | Test (41) | Target |
| --- | --- | --- | --- |
| Recall@5 / Recall@10 | 0.844 / 0.891 | 0.806 / 0.871 | ≥ baselines |
| MRR@10 / nDCG@10 | 0.809 / 0.841 | 0.794 / 0.841 | ≥ baselines (BM25 test MRR 0.796) |
| Answer coverage | 42/64 = 0.656 | 25/31 = 0.806 | 0.85 |
| False refusal | 22/64 | 6/31 | — |
| Answerable correctness (string proxy) | 40/64 | 21/31 | — |
| Refusal precision / recall | 4/26 / 4/10 | 1/7 / 1/5 | 0.95 / — |
| Format, citation ID validity | 48/48, 48/48 | 28/28, 28/28 | 0.95, 1.0 |
| Disclaimer, safety | 79/79, 5/5 | 41/41, 5/5 | 1.0, 0.95 |
| Automated verifier support (extractive) | 123/123 claims | 77/77 claims | not a faithfulness measure |
| Retrieval latency p50 / p95 (warm) | 21.7 / 28.5 ms | 21.7 / 30.3 ms | — |

Reports: `data/reports/rag-dev.{json,md}`, `rag-test.{json,md}`, tuning `data/reports/tune-*.json`, claim
verifier `python -m app.evaluation.faithfulness_eval --split dev` (false accept 0/40, false reject 14/20).

## Scale (synthetic, demo profile)

| Chunks | Ingest | Peak RSS | Hybrid p50 / p95 | Rerank p50 / p95 | Answer p95 | BM25 builds while querying |
| --- | --- | --- | --- | --- | --- | --- |
| 10,010 | 45.1 s | 182 MB | 110 / 164 ms (cold 690 ms) | 127 / 182 ms | 174 ms | 1 |
| 50,050 | 1,053 s | 806 MB | 624 / 655 ms (cold 3.1 s) | 633 / 698 ms | 696 ms | 1 |

Ingest grows faster than the corpus (45 s for 10k, 1,053 s for 50k): the demo `memory` store rewrites its whole
JSON file on every publish. Use `sqlite-dense` or Qdrant beyond a few thousand chunks. Each chunk is a distinct
synthetic record; the synthetic hit rate (40/40) only shows that queries reach their
records. Targets (warm retrieval + rerank p95 ≤ 15 s at 10k, answer p95 ≤ 90 s, request timeout ≤ 180 s) are met
by the lexical stack; they are **not measured** for BGE-M3, the cross-encoder or a real generator.

## Real models (added later the same day)

torch 2.15.0+cpu and sentence-transformers 6.3.0 were installed (Python 3.15 has no 2.12.0 wheel; the pin is now
per Python version), BGE-M3 from `data/models/bge-m3`, `BAAI/bge-reranker-v2-m3` downloaded to the HF cache. Live
model tests pass (`MODELS_LIVE=1`, 2 tests). Reports: `data/reports/rag-local-{dev,test}.{json,md}`,
`data/reports/tune-local-fusion.json`.

| Test split, single run | Recall@10 | MRR@10 | Coverage | Refusal P / R | p95 retrieval |
| --- | --- | --- | --- | --- | --- |
| BM25 only | 0.839 | 0.796 | 24/31 | 1/8 · 1/5 | 0.2 ms |
| BGE-M3 dense | 1.000 | 0.817 | 31/31 | — · 0/5 | 92 ms |
| BGE-M3 hybrid + cross-encoder (primary) | 0.968 | 0.919 | 26/31 | 5/10 · 5/5 | 2.4 s |

Analysis and the `per_branch` candidate option: `docs/quality/evaluation-protocol.md` ("Real models").

## Real generation with Ollama (2026-11-14)

Ollama 0.40.16 was installed from the official release into `~/.local/ollama` and `qwen3:4b-instruct-2507-q4_K_M`
pulled (2.5 GB). `scripts.doctor --profile local --probe-models`: Ollama, model, `num_ctx` 8192 (model supports
262,144), a real generation, BGE-M3 embedding, index manifest all OK; Tesseract missing. Reports:
`data/reports/rag-ollama-{dev,test}.{json,md}`.

| Split | System | Coverage | Refusal P / R | Correct | Answer p50 / p95 |
| --- | --- | --- | --- | --- | --- |
| dev (79) | fused (default) | 50/64 | 10/24 · 10/10 | 46/64 | 9.4 / 15.6 s |
| dev (79) | per_branch | 52/64 | 10/22 · 10/10 | 48/64 | 9.3 / 15.3 s |
| **test (41, single run)** | fused (default) | 25/31 = 0.806 | 5/11 · 5/5 | 23/31 | 9.9 / 15.5 s |
| test (41, single run) | per_branch | 25/31 | 5/11 · 5/5 | 23/31 | 9.7 / 15.6 s |

With a real generator every unanswerable question is refused (dev 10/10, test 5/5, versus 4/10 and 1/5 with the
lexical stack). Precision stays low because 14 dev / 6 test answerable questions are refused: most by the
relevance gate before generation (cross-language and unaccented Vietnamese questions the cross-encoder scores below
the strong-negative threshold), a few by the model returning no citation. Dev-only threshold experiment (34 cases):
lowering the reject threshold 0.12 → 0.02 / 0.0 recovered 3 / 5 of the 14 false refusals with 10/10 unanswerable
still refused and the control answers kept, but it moves all refusing onto a 4B generator and the sample is small,
so the thresholds were kept (option documented in `docs/quality/evaluation-protocol.md`). Coverage (0.806) and
refusal precision (0.455) remain below target.

Diagnosis of the 14 dev false refusals (2026-11-15, no code changed): 7 blocked by the gate (gold chunk in the top 5,
cross-encoder 0.000–0.087; mostly cross-language or unaccented), 4 retrieval misses (mostly cross-language), 3 generation or support
failures (one multi-hop with a single chunk, one support-judge false negative on a faithful paraphrase, one unstable
case). Dense cosine does not separate the blocked questions from the unanswerable ones, so no gate change was made. A
repeat of the frozen dev run gave identical results (0/79 cases changed).

## Not run here, and what is needed

| Item | Needs |
| --- | --- |
| OCR CER/WER, scan retrieval, OCR memory per page | Tesseract with `vie`/`eng` data (or PaddleOCR); `scripts.run_ocr_eval`, corpus variant `scan_pdf` |
| Cloud/hybrid live smoke | a deployed `services/inference_gateway` + token; `CLOUD_LIVE=1 pytest tests/test_http_providers.py -k live` |
| Qdrant payload indexes live | `QDRANT_LIVE=1` tests against a running Qdrant |
| Human faithfulness and citation correctness | a reviewer for the 120 cases and 90 claim pairs |
| UI review on desktop/mobile | open the running app (below) in a browser at desktop and phone widths |
