# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

MedTutor Multimodal RAG Copilot: a Vietnamese medical-**education** RAG assistant (FastAPI backend + Next.js workspace). It is not a diagnostic or prescribing system. `AGENTS.md` holds the binding project rules; the key ones are repeated under "Non-negotiable rules" below.

## Commands

Run everything from the repo root: `DATA_DIR` defaults to the relative path `data`.

```bash
# Setup (Python >=3.11). The .venv / .venv-rag-quality dirs in this checkout were made on Windows and don't work on Linux; create a fresh venv.
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt            # core + pytest/ruff/black
pip install -r requirements-rag.txt        # optional: CPU torch + sentence-transformers (BGE-M3, cross-encoder)
pip install -r requirements-audio.txt      # optional: faster-whisper
pip install -r requirements-nlp.txt        # optional: sklearn stack for app/nlp_lab
pip install -r requirements-tokenization.txt  # optional: tiktoken
pip install -r requirements-langgraph.txt     # optional: AGENT_ENGINE=langgraph
pip install -r requirements-langfuse.txt      # optional: Langfuse export (includes requirements-otel.txt)
pip install -r requirements-ocr.txt       # optional: pytesseract + Pillow (also needs the tesseract binary + vie data)

# Backend
uvicorn app.main:app --reload --port 8000            # add --env-file .env for real-model mode
python -m scripts.ingest_sample_data                 # index data/sample/*

# Tests / lint (ruff + black, line length 120, py311)
python -m pytest tests -q
python -m pytest tests/test_api.py -q
python -m pytest tests/test_api.py::test_chat_api_returns_answer_and_sources_after_ingest -q
TEST_AGENT_ENGINE=langgraph python -m pytest tests -q -k "agent or document_access"   # agent suite on the other engine
python -m pytest tests/nlp -q                         # needs requirements-nlp.txt
ruff check app scripts tests && black --check app scripts tests

# Web (Next.js 16 / React 19, in web/)
cd web && npm run dev | npm run build | npm run lint | npm test
cd web && npx vitest run lib/api/chat.test.ts         # single test file

# Ops / evaluation scripts
python -m scripts.doctor --profile demo|local [--json] [--probe-models]   # exit 1 = blockers
python -m scripts.check_index --json                  # read-only index consistency check
python -m scripts.reindex_vectors --clear|--resume --batch-size 32       # repair the active generation from SQLite
python -m scripts.migrate_index status|migrate [--dry-run]|rebuild [--resume]|activate N|rollback DOC|gc [--json]
python -m scripts.ingest_directory FOLDER [--dry-run] [--wait|--process] [--json]   # queue a folder as ingest jobs
python -m scripts.run_eval --split dev                # DRAFT 6-case smoke set (app/evaluation/eval_dataset.json)
python -m scripts.validate_eval_dataset --corpus evaluation/corpus/manifest.json --cases evaluation/cases
python -m scripts.build_rag_fixtures                  # text/scan/variant PDFs of tests/fixtures/rag/source -> data/fixtures/rag
python -m scripts.run_benchmark --config config/benchmarks/rag-quality.json --split dev --output data/reports/rag-dev.json
python -m scripts.run_benchmark --config config/benchmarks/rag-quality.json --split dev --tune fusion --output data/reports/tune-fusion.json
python -m scripts.run_benchmark --config config/benchmarks/rag-quality.json --split dev --output /tmp/rag-dev.json --report-only
python -m scripts.check_regression --report /tmp/rag-dev.json --baseline config/benchmarks/baselines/rag-quality-dev.json  # CI; --write-baseline after review
python -m scripts.run_injection_eval [--profile local] --output /tmp/injection.json   # 12 synthetic indirect-injection cases
python -m scripts.load_test --base-url http://127.0.0.1:8000 --concurrency 4 --requests 40 [--stream] [--key-file F --host-header H]
python -m scripts.run_ablation --config config/benchmarks/rag-ablation-retrieval.json --output-dir /tmp/ablation [--skip-existing]  # or rag-ablation-ollama.json
python -m app.evaluation.faithfulness_eval --split dev  # claim-support verifier on draft claim pairs
python -m scripts.smoke_rag --base-url http://localhost:8000 --fixture-dir data/fixtures/rag --output data/reports/smoke.json   # adds/deletes docs: disposable corpus
python -m scripts.benchmark_scale --chunks 10000 --output data/reports/scale-10k.json
python -m scripts.reset_demo_data --data-dir data/processed/demo --yes   # refuses non-lexical (real) indexes
python -m scripts.manage_api_keys --file KEYS.json create --id alice --role user|admin [--groups k64]   # key shown once; list | set-groups | disable --id
python -m scripts.backup_index --dest DIR [--keep 7] [--no-raw]; python -m scripts.restore_index BACKUP [--replace]
python -m scripts.doctor --profile local --production   # settings against the production rules (fail-closed list)
docker compose -f deploy/docker-compose.prod.yml --env-file deploy/.env.production up -d --build   # production stack
python -m scripts.compare_rag --dataset data/benchmarks/rag_foundations/dataset.json --split dev \
  --modes naive hybrid rerank parent_child multi_query corrective agentic --variants plain contextual --top-k 5 --output /tmp/rag-dev.json
python -m scripts.run_agent_eval
python -m scripts.smoke_dense_ingest --json           # needs cached BGE-M3
python -m scripts.run_ocr_eval --provider tesseract   # live OCR CER/WER on synthetic vi/en scans
MODELS_LIVE=1 python -m pytest tests/test_token_chunker.py -k live -q   # real BGE-M3 tokenizer (cached) offsets/budgets
QDRANT_LIVE=1 QDRANT_URL=http://localhost:6333 python -m pytest tests/test_ingest_publication.py -k "qdrant or live" -q
```

Legacy Streamlit UI: `streamlit run frontend/streamlit_app.py`. `docker compose up --build` runs backend + Streamlit + Qdrant (`INSTALL_RAG=true INSTALL_AUDIO=true` for model deps). Docs and runbooks (`docs/runbooks/rag-local.md`) use PowerShell because the project was developed on Windows with Ollama running outside WSL. Bash equivalents work.

## Configuration model

- `app/config.py`: `Settings` is a frozen dataclass built from env vars. `get_settings()` reads `RAG_PROFILE` (`demo` default, or `local`). Precedence: profile defaults → process env → `scripts.doctor --set KEY=VALUE`. Nothing reads `.env` implicitly; pass `--env-file` to uvicorn or source a profile from `config/profiles/`.
- The default (`demo`) is fully offline: mock LLM, `lexical` embeddings, `memory` vector store (JSON at `data/indexes/vector_store.json`), lexical reranker, mock STT/OCR. Real mode is Ollama (Qwen3) + BGE-M3 + `qdrant` or `sqlite-dense` + `cross-encoder` reranker.
- Chunk boundaries are persisted. Changing `CHUNK_*` (incl. `CHUNK_UNIT`, `CHUNK_TOKEN_*`, `CHUNK_TOKENIZER`), `CONTEXTUAL_INDEXING`, or the tokenizer requires re-ingesting (each re-ingest becomes a new revision). Changing the embedding model needs `scripts.migrate_index rebuild` + `activate` (the service refuses to start otherwise); a new or reset vector store needs `reindex_vectors`.

## Architecture

**Wiring.** `app/main.py:create_app(settings)` builds one `RAGService` (`app/rag/service.py`) and one `AgentService` (`app/agent/service.py`) and stores them on `app.state`. API routers in `app/api/` are thin and call those services. `app = create_app()` runs at import, so importing `app.main` creates `data/indexes/` in the CWD with default settings.

**Providers go through factories.** `app/llm/factory.py`, `app/embeddings/factory.py`, `app/retrieval/factory.py` (memory / sqlite-dense / qdrant), `app/retrieval/reranker_factory.py`, and `create_speech_to_text` in `app/ingestion/audio_processor.py`. `RAGService.__init__` accepts `llm`, `embedding_provider`, `vector_store`, and `stt_provider` overrides; tests inject fakes there. Never call a provider directly from a route.

**Chat flow** (`RAGService.chat`): `redact_pii` → `MedicalGuardrails.check` (emergency detection first, then diagnosis/prescription refusal, all before any retrieval) → mode dispatch. Each RAG class repeats the same contract in `answer()`: guardrail check → `retrieve()` → the shared `RelevancePolicy` → if nothing is left, return `INSUFFICIENT_CONTEXT_MESSAGE` → otherwise `generate_grounded` (`naive_rag.py`): `GenerationContext.pack` (`app/rag/context_builder.py`; budget = `LLM_CONTEXT_WINDOW` − reserve − margin − `llm.prompt_overhead`, counted with the generator counter from `LLM_TOKEN_COUNTER`, sources numbered 1..n after packing, `source_header` shared with the Ollama prompt) → `AnswerService.answer` (`app/rag/answer_service.py`): `generate_structured` (draft = short answer + `CitedClaim`s; base adapter parses legacy `generate()` text) → `validate_generation` (`answer_validation.py`: packed IDs only, ≥1 citation, not empty/truncated/reasoning-only/malformed, no personal treatment directives) → claim support (`support_verifier.py`: extractive offline, Ollama JSON judge otherwise; each claim + short answer (judged with its question) vs only its cited sources; `unknown` never passes strict) → one repair: drop failing claims (either draft, no model call) or regenerate once → `render_answer` (four sections, sources from the source map, `MEDICAL_DISCLAIMER` by code); failure = insufficient-context message, no sources, `validation.status=failed` + trace ID. Parent-child filters children before expanding and windows each parent (`context_budget.window_around`); multi-query uses `QueryExpander` (original + ≤3 verbatim sub-questions); corrective retries once.

**RAG modes compose on `HybridRAG`.** Hybrid fuses dense + BM25 with weighted RRF (`rag_fusion.py`; ties break by best rank, source order, chunk ID). `HybridRAG.retrieve_candidates` searches each branch once (`HYBRID_DENSE_K`/`HYBRID_SPARSE_K`, 40); `retrieve(top_k)` cuts the fused list; wrappers (rerank, multi-query) call `retrieve_candidates` instead of multiplying `top_k`. `normalize_query` (`app/retrieval/query_normalizer.py`) gives the dense form (NFC, unchanged) and the BM25 form (`sparse_tokens`: folded words + decimal/unit/code/ion tokens); `BM25Store` keeps postings and statistics, rebuilt per epoch by `ActiveBM25Store`. Relevance: `RelevancePolicy` (`app/retrieval/relevance.py`, decisions in `app/schemas/relevance.py`) is shared by every mode via `RAGService.relevance_policy`: reranker score (accept / strong-negative reject) → dense cosine → lexical entity anchor or ≥ 0.5 coverage of topic words (titles/paths excluded); thresholds per model from `configs/relevance/provisional.json` (`calibration_status=provisional`). `CrossEncoderReranker` asks for raw logits, normalizes once (`reranker_score`, never overwriting the dense `semantic_score`), budgets pairs (`RERANKER_MAX_TOKENS`), and raises `RerankerUnavailable` (HTTP 503) unless `RERANKER_FALLBACK=lexical`. Rerank mode: `candidates()` (`RERANKER_CANDIDATE_POLICY`: `fused` top-k, or `per_branch` = each branch's top half, which keeps cross-language dense hits) → `score()` → relevance → `select_diverse` (duplicate merge + MMR). `rerank`, `parent_child`, `multi_query`, and `corrective` wrap the `HybridRAG` instance. `agentic` is `RuleBasedAgenticRouter` picking one of the other modes. To add a mode: add it to `SUPPORTED_RAG_MODES` and `_rag_for_mode`, then add tests and a README section (required by AGENTS.md).

**Index consistency (versioned revisions).** SQLite (`app/retrieval/metadata_store.py`, `data/indexes/metadata.db`, schema in `index_schema.py`) is the source of truth.
- Revisions are immutable. `doc_id` is the revision ID (`identity.py`: source key + raw bytes + text/OCR fingerprint + chunker/context fingerprint); `document_key` (= `source_key`) is the stable document. Chunk/parent IDs derive from `doc_id`, so revisions never share vector points.
- `IndexPublisher` (`app/retrieval/publication.py`) runs under `write_lock`: stage raw (`data/raw/.revisions/<rev>/`) + rows → upsert vectors in batches → verify IDs/digest → `publish_revision` (compare-and-swap of `active_documents`, epoch + 1, raw activation, one transaction) → `collect_garbage`. Failure before the pointer moves leaves the old revision untouched; `recover()` at startup purges abandoned revisions and retries vector/raw cleanup.
- Readers never take the write lock: `metadata_store.reader()` pins an epoch (context variable) and serves a cached snapshot; `ActiveVectorStore`/`ActiveBM25Store` (`active_store.py`) filter to it. `RAGService.chat`/`retrieve` pin once per request. GC skips revisions pinned by in-process readers.
- `INDEX_REVISION_RETENTION` superseded revisions are kept for `rollback_document`; delete = tombstone then GC.
- `IndexManifest` (`index_manifest.py`) + `index_generations`: the service refuses another embedding fingerprint/dimension (`IndexCompatibilityError`). Generation k>1 uses `__g<k>` collections / `.g<k>` files; `scripts.migrate_index rebuild|activate` switches. A v1 database raises `IndexMigrationRequired` until `scripts.migrate_index migrate` (backup first).
- This design supports **one writer process per index**; don't add multi-worker assumptions. Design: `docs/superpowers/specs/2026-11-12-versioned-ingest-design.md`.

**Ingest jobs.** `app/jobs/ingest_jobs.py`: SQLite queue `data/indexes/ingest_jobs.db` (states `queued → extracting → chunking → embedding → publishing → completed`, plus `needs_review`/`failed`/`cancelled`; `require_transition`), per-job leases renewed while running, one `IngestWorker` thread started by the app lifespan (`INGEST_WORKER_ENABLED`; tests call `app.state.ingest_worker.run_once()`). Uploads are staged in `data/jobs/<id>/` (`enqueue_upload`: size, extension, magic bytes from `app/ingestion/uploads.py`). The worker calls `RAGService.load_upload` → `pipeline.partial_issues` (`app/ingestion/partial.py`; failed or lost pages → `needs_review` unless `allow_partial`) → `prepare_document` → `pipeline.publish(hooks=PublishHooks(...))` (progress, cancel checkpoints, `before_publish`). Routes in `app/api/ingest_jobs.py`; `create_app(settings, rag_service=...)` accepts an injected service. Design: `docs/superpowers/specs/2026-11-12-ingest-jobs-design.md`.

**Agent (`/agent/*`)** is separate from `/chat`. `AgentPlanner` builds a typed plan (`app/agent/schemas.py`). `AgentExecutor` runs it through a `ToolRegistry` of allow-listed read-only tools (`app/agent/tools/`: retrieve, search, compare, summarize) under step/tool/context budgets. The rules live in `PlanRun` (`app/agent/executor.py`); `AGENT_ENGINE` picks what drives it: the native loop or the LangGraph graph in `langgraph_engine.py` (chosen by `app/agent/engine.py`). Change rules in `PlanRun` only, never in a graph node; keep LangSmith tracing off and add no LangGraph checkpointer (the session store is the checkpoint). `summarize_evidence` (`tools/evidence_tools.py`) answers through `AnswerService.attempt`, the gate `/chat` uses (always strict; `ExtractiveVerifier` when none is configured), and records the accepted claims; never parse model free text there. Then `verifier.draft_from_trace`/`verify_claims` re-check provenance without a model, `AnswerComposer` writes the answer, and the agent abstains when nothing passed (`draft_verification_failed` plus `validation_errors` codes). Tools get `ToolContext.is_abandoned`: make no provider call once it is true. Traces, idempotency, and preferences persist in `data/indexes/agent_sessions.db` (`session_store.py`) with resume/cancel/confirm endpoints. External URL ingestion is off unless `AGENT_EXTERNAL_INGESTION_ENABLED=true` and needs explicit confirmation. Retrieved document text is untrusted data, never instructions. Phase status: `docs/agent/`.

**PDF/image extraction and OCR.** `PdfLoader` (`app/ingestion/pdf_loader.py`) validates the PDF with pypdf (whose text is the fallback), asks `pdf_renderer.PdfiumDocument` (pypdfium2) for image coverage, and classifies each page with `extraction_quality.classify_page` (text/scan/mixed/blank). Only scan/mixed pages are rendered and sent to the `OCRProvider` (`app/ingestion/ocr/`: mock, tesseract, paddle; `create_ocr_provider`). Mixed pages drop OCR lines that repeat native text. With `PDF_LAYOUT=blocks` (default), native lines come from `PdfiumDocument.text_lines` (positions, font size, bold) and, with OCR lines, go through `normalizer.find_repeated_margins` (header/footer removal across pages) and `layout.analyze_lines` (tables, column reading order, headings/lists/captions, `normalize_block`). Output is still Markdown with `<!-- page:N -->` markers, so the chunker is unchanged; `PDF_LAYOUT=legacy` gives the old byte-identical pypdf text. The per-page `ExtractionReport` (`app/schemas/extraction.py`) lives in `Document.metadata["extraction"]`. The chunker excludes it from chunks and adds only the page's `extraction_method`/`ocr_confidence`/`page_label`. `RAGService` never passes mock OCR to `PdfLoader`. Errors: `ExtractionError(code)` is a `ValueError` (HTTP 400); `OCRUnavailableError` is a `RuntimeError`. Designs: `docs/superpowers/specs/2026-11-11-ocr-extraction-design.md` and `2026-11-11-layout-normalization-design.md`. `layout.py` is pure geometry (normalized top-left boxes); keep PDF/OCR library calls out of it.

**Chunking.** `pipeline.create_chunker` picks `TokenChunker` (`app/ingestion/token_chunker.py`, `CHUNK_UNIT=tokens`, default) or the older character `TextChunker` (`CHUNK_UNIT=chars`). `TokenChunker.chunk_document` splits sections (heading or page) into blocks and pieces (sentences, list items, table rows with repeated caption/header), packs them to `CHUNK_TOKEN_TARGET` and never exceeds `CHUNK_TOKEN_MAX` on the indexed text built by `app/ingestion/index_text.py` (the same function `chunk_search_text` uses). It returns chunks with `source_spans` (offsets into `Document.text`), original-text `ParentSection`s (stored via `replace_document_chunks(parents=...)`) and a `chunk_quality` report saved as `Document.metadata["chunking"]`. Token counters live in `tokenization.py` (`lexical`, `tiktoken`, `embedding` = the embedding model's fast tokenizer with offsets). Design: `docs/superpowers/specs/2026-11-12-token-chunking-design.md`.

**Educational side modules.** `app/nlp_basics/` (dependency-free tokenizer/TF-IDF/attention/bigram LM) and `app/nlp_lab/` (sklearn classification, sentiment, recommendation, tagging; configs in `configs/nlp/`, CLIs in `scripts/nlp/`) are independent of medical answer generation.

**Access control and production (`app/security/`, `app/observability/`, `deploy/`).** With `AUTH_MODE=api_key` every route declares its rule with a dependency from `app/security/access.py` (`USER`, `USER_CHAT`, `ADMIN`, `ADMIN_INGEST`, `RAW_DOWNLOAD`); a test fails when a route has none (only `/health` and `/ready` are public, and they show details to an admin only). Keys are random tokens stored as SHA-256 in a JSON file (`ApiKeyStore`, re-read when the file changes, so `disable` is immediate); roles `user` < `admin`; in-process token buckets (`chat`, `ingest`, `default`) per key plus a failed-key throttle per client address; `SecurityHeadersMiddleware` adds headers and a sanitized request ID. With auth off (development, demo, tests) every caller is an anonymous admin and nothing is limited. `DEPLOY_ENV=production` runs `production_problems` at `create_app` (and in `doctor`, `/ready`): no auth, mock/lexical/memory providers, non-https origins, empty `ALLOWED_HOSTS` or agent URL ingestion refuse to start; docs endpoints are hidden. Logs are JSON in production and never contain a question: the access log (`ObservabilityMiddleware`) records method, route template, status, duration, key ID and request ID only, and uvicorn's own access log is off because it prints query strings. `GET /metrics` (admin; the proxy does not route it) uses a per-app Prometheus registry with bounded labels. `app/runtime/backup.py` snapshots SQLite with the online backup API plus raw files into a hashed, verified folder; restore verifies first and moves aside what it replaces. `deploy/` holds the production images, the Caddy config (TLS, headers, `/api` proxy) and the compose file (plus `docker-compose.api.yml` for web-on-Vercel, and for a machine behind NAT either `docker-compose.tunnel.yml` + `Caddyfile.tunnel` (Cloudflare Tunnel; Caddy trusts `Cf-Connecting-Ip` from the tunnel container only) or `docker-compose.funnel.yml` + `Caddyfile.funnel` (Tailscale Funnel on the host; Caddy listens on loopback and trusts the `X-Forwarded-For` Funnel sets)); the runbook is `docs/runbooks/production.md`, the plan `docs/superpowers/plans/2026-11-16-production-deployment.md`. One backend process only.

**Web (`web/`).** App Router pages: chat, agent, ingest, documents, evaluation, settings. A key prompt (`components/access-gate.tsx`, key in `sessionStorage` via `lib/auth/session.ts`) shows when `/auth/me` answers 401; `apiRequest` attaches the key, and originals open through `openRawDocument` (fetch + blob URL), never a plain link. Typed fetch clients with zod live in `web/lib/api/` (base URL `NEXT_PUBLIC_API_URL`, default `http://localhost:8000`, CORS via `FRONTEND_ORIGINS`). State uses TanStack Query and zustand (`web/stores/`). UI must follow `DESIGN.md` (dark research-workspace tokens; bans gradients, glassmorphism, nested cards, and raw JSON in user-facing views) and `PRODUCT.md` (Vietnamese UI, evidence shown as part of the answer, only implemented capabilities shown).

**Tracing, streaming and the chat path's extra guards.** `RAGService.chat` runs inside `tracing.trace(...)`
(`app/observability/tracing.py`, a context variable): spans for each stage and `record_llm` calls from the LLM
adapters (duration, tokens, outcome). Outside a trace both are no-ops. Finished traces go to `rag_service.trace_listeners`
(set by `create_app`: Prometheus stage/LLM series, one `medtutor.trace` log line, optional OTLP export in
`app/observability/otel.py`, optional Langfuse export in `langfuse_export.py`; `Trace.score` adds outcome scores) and come back as `ChatResult.trace`; the answer's `validation.trace_id` is the trace ID.
`POST /chat/stream` turns the live span events into server-sent `stage` events and sends one `result` (the /chat body,
after validation) or `error`; never stream answer text. `generate_grounded` first runs `sanitize_results`
(`app/safety/source_sanitizer.py`, `SOURCE_SANITIZER`): sentences addressed to the assistant and hidden HTML comments
are removed from retrieved text before packing. Keep added span attributes to numbers and code-chosen identifiers.

**Document groups.** `app/retrieval/access_scope.py` holds the request's visible revision IDs (None = everything).
Routes wrap service calls in `scoped_call(request_scope(request), ...)` (`app/api/scope.py`); `ActiveVectorStore` and
`ActiveBM25Store` filter by it before top-k, and `RAGService.list_documents` too. With `AUTH_MODE=api_key`
(`RAGService.require_document_scope`), an unset scope means public documents only, so new code paths that read
documents in another thread must pass the scope (`scoped_call`, or `contextvars.copy_context()` as the agent tool pool
does). Groups live in the `document_access` table keyed by `document_key`; keys carry `groups` in the key file.

## Testing conventions

- Never let tests touch the real `data/`. `tests/conftest.py` points `DATA_DIR` at a temporary directory (importing `app.main` builds a service with default settings). Build isolated settings: `Settings(data_dir=tmp_path, index_path=tmp_path/"indexes"/"vector_store.json", metadata_db_path=tmp_path/"indexes"/"metadata.db")`, then `TestClient(create_app(settings))` or `RAGService(settings, llm=..., ...)`.
- The default test path needs no models, network, Qdrant, or Ollama. Keep it that way; real-model tests must stay opt-in or mocked.
- The benchmark always works in `/tmp/medtutor-benchmark-run` (stable chunk IDs); tests that run it delete that directory, so do not run pytest while a benchmark or ablation is running.
- Answer tests assert on the exact disclaimer and insufficient-context strings (`app/safety/policy.py`, `app/llm/mock_llm.py`).

## Non-negotiable rules (from AGENTS.md)

- Keep ingestion / retrieval / safety / LLM / API / UI in separate modules. Prefer deterministic code over framework magic.
- Every medical answer keeps the disclaimer `Thông tin chỉ phục vụ học tập/tham khảo, không thay thế tư vấn của bác sĩ.` (`MEDICAL_DISCLAIMER`).
- Emergency symptoms trigger the emergency/care-seeking response before retrieval.
- With no relevant context, answer `Tôi chưa tìm thấy thông tin này trong tài liệu đã được cung cấp.` Never invent citations.
- No `.env`, keys, real patient records, or sensitive medical data in commits. Sample content is fake.
- Evaluation sets are explicitly unreviewed/draft (`evaluation/`: 120 cases, 90 claim pairs, all `reviewed_by: null`; protocol in `docs/quality/evaluation-protocol.md`). Tune on the `dev` split only, don't tune on `test`, and don't present results as release-quality claims (see `data/benchmarks/rag_foundations/README.md`, `docs/RAG_FOUNDATIONS_RESULTS.md`).

Design specs live in `docs/superpowers/specs/` and implementation plans in `docs/superpowers/plans/` (dated filenames). Check the newest relevant plan before starting multi-step work.
