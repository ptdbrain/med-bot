# Local RAG runbook

Commands are shown for bash; PowerShell equivalents follow where they differ. Run everything from the repository
root (`DATA_DIR` defaults to the relative path `data`).

## 1. Setup

```bash
python3 -m venv .venv && source .venv/bin/activate        # Python >= 3.11
pip install -r requirements.txt                            # API, tests, lint
pip install -r requirements-rag.txt                        # optional: CPU torch + sentence-transformers (BGE-M3, cross-encoder)
pip install -r requirements-ocr.txt                        # optional: pytesseract + Pillow; also install the tesseract binary + vie/eng data
cd web && npm install && cd ..
```

The `.venv` folders checked out from Windows do not work on Linux; create a fresh one.

## 2. Configuration and `.env`

Nothing reads `.env` implicitly. Settings come from the profile (`RAG_PROFILE=demo|local|cloud|hybrid`), then
the process environment, then `scripts.doctor --set KEY=VALUE`. Load the same file for the API **and** every
CLI command, otherwise they look at different indexes:

```bash
set -a; source config/profiles/demo.env; set +a          # or local-quality.env.example / cloud / hybrid copies
uvicorn app.main:app --port 8000                           # API sees the exported variables
python -m scripts.check_index --json                       # so does every CLI in the same shell
```

`uvicorn --env-file .env` loads the file for the API process only. PowerShell:

```powershell
Get-Content config/profiles/demo.env | Where-Object { $_ -match '^\s*[^#].*=.*$' } | ForEach-Object {
  $name, $value = $_ -split '=', 2; Set-Item "Env:$name" $value }
```

Never commit `.env`, tokens or real patient data. `GATEWAY_TOKEN` is read from the environment only.

## 3. Doctor

```bash
python -m scripts.doctor --profile demo
python -m scripts.doctor --profile local --json            # exit 1 = blockers (missing model, Ollama down, ...)
python -m scripts.doctor --profile local --probe-models    # loads cached models, small Ollama generation
python -m scripts.doctor --profile cloud --probe-models    # only GET /v1/health on the gateway
```

The doctor never downloads models. `GET /health` is liveness; `GET /ready` returns 503 on configuration
blockers **or** when the active index generation does not match the configured embedding.

## 4. Models (explicit downloads)

```bash
huggingface-cli download BAAI/bge-m3 --local-dir data/models/bge-m3           # ~4.3 GB
huggingface-cli download BAAI/bge-reranker-v2-m3                               # HF cache
ollama pull qwen3:4b-instruct-2507-q4_K_M
```

Without root (Linux): download `https://ollama.com/download/ollama-linux-amd64.tar.zst`, check it
(`zstd -t`, `tar -tf` for absolute or `..` paths), extract into `~/.local/ollama`, and run
`~/.local/ollama/bin/ollama serve` and `~/.local/ollama/bin/ollama pull <model>`. On 16 CPUs without a GPU the 4B
model answers in about 10 s (p95 15 s) including the claim judge.

Set `EMBEDDING_MODEL=data/models/bge-m3` to use the local copy. Changing the embedding model needs a new index
generation (section 7).

## 5. Start services

```bash
docker compose up -d qdrant && curl -s localhost:6333/healthz
ollama serve &              # if not running; check: curl -s localhost:11434/api/tags
uvicorn app.main:app --port 8000
cd web && npm run dev       # http://localhost:3000 (NEXT_PUBLIC_API_URL defaults to http://localhost:8000)
```

Optional remote stages: `services/inference_gateway/README.md` (`docker compose --profile gateway up gateway`).

## 6. Ingest

```bash
python -m scripts.ingest_sample_data                                   # data/sample/*
python -m scripts.ingest_directory docs/lectures --dry-run             # preview a folder
python -m scripts.ingest_directory docs/lectures --wait --json         # queue as ingest jobs and wait
```

The web Ingest page shows job progress and the per-page extraction report. Scanned pages need a real OCR
provider (`OCR_PROVIDER=tesseract|paddle`); with the mock OCR they end as `needs_review`. Retry a job with
`POST /ingest/jobs/{id}/retry` (or the UI); a job interrupted by a crash is picked up again when its lease
expires.

Re-ingesting a file with the same name publishes a new revision of that document only; the old revision stays
for rollback (`INDEX_REVISION_RETENTION`). Changing `CHUNK_*`, the tokenizer or `CONTEXTUAL_INDEXING` requires
re-ingesting.

## 7. Index maintenance

```bash
python -m scripts.check_index --read-only --json             # consistency of metadata, vectors, active revisions
python -m scripts.migrate_index status
python -m scripts.migrate_index migrate --dry-run            # v1 index (before versioned ingest): preview
python -m scripts.migrate_index migrate                      # keeps a backup copy
python -m scripts.migrate_index rebuild --resume             # new embedding model: build generation k+1 (resumable)
python -m scripts.migrate_index activate 2                   # switch generations, then restart the API
python -m scripts.migrate_index rollback <document>          # previous revision of one document
python -m scripts.migrate_index gc --json
python -m scripts.reindex_vectors --resume --batch-size 32   # refill vectors of the active generation from SQLite
```

**This checkout's `data/indexes/metadata.db` is a v1 index**: run `migrate --dry-run` then `migrate` before the
API can open it. One writer process per index.

Reset only a demo index (refuses real-model indexes, needs confirmation):

```bash
python -m scripts.reset_demo_data --data-dir data/processed/demo --yes
```

## 8. Evaluation

```bash
python -m scripts.validate_eval_dataset --corpus evaluation/corpus/manifest.json --cases evaluation/cases
python -m scripts.build_rag_fixtures                                    # PDFs of the evaluation corpus
python -m scripts.run_benchmark --config config/benchmarks/rag-quality.json --split dev --output data/reports/rag-dev.json
python -m scripts.run_benchmark --config config/benchmarks/rag-quality-local.json --split dev --output data/reports/rag-local-dev.json
python -m app.evaluation.faithfulness_eval --split dev                  # claim-support verifier on draft pairs
python -m scripts.run_ocr_eval --provider tesseract                     # OCR CER/WER on synthetic scans
```

Tune on dev only; run the test split once per frozen configuration (`docs/quality/evaluation-protocol.md`).
All labels are drafts until reviewed.

## 9. Acceptance

```bash
python -m scripts.smoke_rag --base-url http://localhost:8000 --fixture-dir data/fixtures/rag --output data/reports/smoke.json
python -m scripts.benchmark_scale --chunks 10000 --output data/reports/scale-10k.json
python -m pytest -q && ruff check app scripts tests && black --check app scripts tests
cd web && npm test && npm run lint && npm run build
```

The smoke adds and deletes documents: point it at a disposable corpus (for example a demo `DATA_DIR`).
Crash/resume and restart are not automated by the smoke: kill the API during an ingest job, start it again,
confirm the job resumes, then run `scripts.check_index --read-only --json`. The checklist with current
statuses is `docs/quality/release-checklist.md`.
