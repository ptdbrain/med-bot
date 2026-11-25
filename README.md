# MedTutor Multimodal RAG Copilot

MedTutor is a portfolio-ready Medical Education RAG assistant. It ingests learning documents, retrieves relevant chunks, answers in Vietnamese with citations, and applies medical-safety guardrails.

This project is not a diagnostic bot, not a prescribing tool, and not a replacement for a clinician. Every medical answer must include:

> Thông tin chỉ phục vụ học tập/tham khảo, không thay thế tư vấn của bác sĩ.

For a Vietnamese interview-style explanation of the model architecture,
chunking, hybrid retrieval, reranking, evaluation, and troubleshooting, see
[`docs/RAG_INTERVIEW_VI.md`](docs/RAG_INTERVIEW_VI.md).

## Problem

Medical learners often have scattered notes, PDFs, guidelines, slides, images, and lectures. MedTutor provides a clean backend and demo UI for asking questions against those materials while keeping the system inside a safe educational scope.

## Current Scope

Implemented now:

- Phase 1 naive text RAG.
- Phase 2 hybrid retrieval using local vector similarity, Okapi BM25, and Reciprocal Rank Fusion.
- Phase 3 reranking with a deterministic lexical reranker interface.
- Phase 4 parent-child retrieval with persisted parent sections.
- Phase 5 multi-query retrieval and RAG-Fusion.
- Phase 9 rule-based agentic routing.
- Phase 10 corrective retrieval with one query rewrite/retry.
- Phase 11 incremental public-URL updates using persisted content hashes.
- Phase 12 retrieval, answer, and safety evaluation with per-case audit details.
- Optional real-model path using BGE-M3, Qdrant, and Qwen3 through Ollama.
- Ingest `.txt`, `.md`, `.html`, `.pdf`, `.docx`.
- Chunk by tokens (blocks, sentences, list items, table rows with repeated headers) with document metadata,
  section title, page, source spans, timestamp, and hash.
- Local vector-store fallback that works without Qdrant or embedding API keys.
- SQLite metadata store.
- Mock LLM provider that produces deterministic Vietnamese answers.
- Citations/sources in every grounded answer.
- Shared relevance gate that rejects dense nearest neighbors without a matching topic anchor.
- Guardrails for emergency symptoms and diagnosis/prescription requests.
- Audio metadata validation, configurable STT providers, voice questions, and searchable lecture transcripts.
- Scanned-PDF and image OCR through an `OCRProvider` adapter: Tesseract (local profile default) or optional
  PaddleOCR, with per-page text/scan/mixed/blank classification and extraction reports. The demo profile keeps
  mock OCR/caption for images only.
- PDF layout recovery: column reading order, repeated header/footer removal, headings, lists, captions and
  Markdown tables, with medical-token-safe normalization.
- Audio questions, searchable audio lectures, and searchable video transcripts.
- Document library API with listing, chunk counts, and index-aware deletion.
- Functional Next.js research workspace plus a compatible Streamlit demo.
- FastAPI backend, sample data, Docker files, and tests.

Supported RAG modes are `naive`, `hybrid`, `rerank`, `parent_child`,
`multi_query`, `corrective`, and `agentic`.

## Safety Scope

MedTutor is for medical learning only:

- No diagnosis.
- No prescriptions.
- No personal treatment decisions.
- Emergency symptoms such as chest pain, stroke signs, severe shortness of breath, loss of consciousness, heavy bleeding, seizures, or suicidal intent trigger an immediate recommendation to contact emergency care.
- The repository uses only fake/sample educational content.

## Architecture

```text
app/main.py
  FastAPI app factory and router registration

app/api/
  HTTP endpoints for health, ingest, chat, image, voice, and evaluation

app/ingestion/
  File loaders, audio/STT processing, mock image processing, chunking, and ingestion pipeline

app/retrieval/
  Local vector fallback, Qdrant dense store, SQLite metadata, BM25 and RRF

app/embeddings/
  Embedding provider interface and lazy sentence-transformers adapter

app/rag/
  Naive, hybrid, rerank, parent-child, multi-query, corrective, and agentic routing

app/llm/
  LLM provider interface, mock provider, and Ollama adapter

app/safety/
  Emergency detection, medical guardrails, policy text, PII redaction

frontend/
  Streamlit demo

web/
  Primary Next.js research workspace for chat, ingest, documents, and evaluation

data/sample/
  Fake medical education sample documents
```

## Applied NLP Lab

The repository now includes CPU-oriented applied NLP modules in `app/nlp_lab/`:

- `data.py` and `preprocessing.py`: JSONL schema, group/leakage-safe splits and configurable Unicode/text cleaning.
- `classifiers.py`, `experiments.py`, `metrics.py`: TF-IDF pipelines with dummy, MultinomialNB, Logistic Regression and LinearSVC baselines.
- `sentiment.py`: sentiment pipeline and slice evaluation for negation, accents, emoji, mixed text and slang.
- `recommendation.py`: content-based TF-IDF recommendations with ranking metrics and explanations.
- `encoders.py`: sparse TF-IDF and dense `EmbeddingProvider` adapters without model downloads.
- `tagging.py`: Unicode-safe entity spans, BIO conversion and exact entity metrics.
- `artifacts.py`: versioned model bundle save/load and explicit score types.

Install optional CPU NLP dependencies and run the lab tests:

```bash
pip install -r requirements-nlp.txt
python -m pytest tests/nlp -q
```

This lab is separate from medical answer generation. Its synthetic fixtures are
for learning and software regression, not clinical validation. The existing RAG
safety rules and disclaimer still govern medical responses.

## Read-only Agent Mode (Phase 0–3)

MedTutor now includes a bounded study agent at `POST /agent/run`. It is a
read-only orchestration layer over the existing RAG service:

```text
question -> emergency/policy gate -> typed plan
  -> allow-listed retrieval tools -> bounded evidence state
  -> source comparison/summarization -> citation verification -> answer
```

The current agent can execute definition and comparison plans, call hybrid
retrieval multiple times, compare selected sources, enforce step/tool/context
budgets, redact PII, reject unsafe goals, treat document instructions as
untrusted data, and abstain when evidence is missing or citations cannot be
verified. The trace exposes plan, tool results, evidence IDs, budget usage,
stop status and verification metadata.

```bash
curl -X POST http://localhost:8000/agent/run \
  -H "Content-Type: application/json" \
  -d '{"question":"So sánh FAST và tăng huyết áp từ nhiều nguồn", "max_steps":4}'
```

Phase 0–3 deliberately has no web search, arbitrary code execution, writes,
external ingestion, persistent memory, or autonomous side effects. `POST /chat`
continues to use its existing single-turn contract. The agent design and
remaining phases are documented in
[`docs/superpowers/plans/2026-10-27-agentic-rag.md`](docs/superpowers/plans/2026-10-27-agentic-rag.md).

## NLP Foundations Lab

Repository này tập trung vào RAG, nhưng có thêm các lab NLP nền tảng để trình bày
được toàn bộ đường đi từ văn bản đến LLM: tokenizer/vocabulary, TF-IDF, scaled
dot-product attention, causal mask và bigram next-token language model. Xem
[`docs/nlp/NLP_FOUNDATIONS_VI.md`](docs/nlp/NLP_FOUNDATIONS_VI.md).
Lộ trình học và triển khai NLP ứng dụng theo từng chặng ở
[Applied NLP roadmap](docs/superpowers/plans/2026-10-26-applied-nlp.md), gồm
classification, sentiment, recommendation, embedding và NER; các task này
chưa được đánh dấu là tính năng đã hoàn thành.

```bash
python -m pytest tests/test_nlp_basics.py tests/test_mini_lm.py -q
```

Các lab là mã giáo dục dependency-free; `SentenceTransformerEmbedding` và
Ollama adapter vẫn là các provider model thực tế của ứng dụng. Dự án không tuyên
bố đã tự huấn luyện một LLM hay Transformer production.

## RAG Methods

Implemented:

- `naive`: retrieve top-k chunks from local vector fallback, generate answer from context, return sources.
- `hybrid`: retrieve candidates from local vector similarity and Okapi BM25, merge them with Reciprocal Rank Fusion, then generate an answer with sources.
- `rerank`: retrieve up to 20 hybrid candidates, rerank them, then generate from the selected top-k.
- `parent_child`: search child chunks, keep the relevant ones, and expand each to a window of its original section (at most `PARENT_CONTEXT_MAX_TOKENS` around the child) before generation.
- `multi_query`: keep the question and add at most three verbatim sub-questions (the two sides of "so sánh A và B", "phân biệt A với B", "compare A and B", or separate questions); each side's best accepted result is placed first so a comparison has evidence for both sides.
- `corrective`: validate relevance, retry once with the question scaffolding removed (entities, numbers and negation kept; two retrievals at most), and return the insufficient-context response if the retry still fails.
- `agentic`: route emergency requests to safety first, comparisons to multi-query, image-related questions to hybrid retrieval, and simple definitions to naive retrieval.

When real-model mode is enabled, the dense branch uses BGE-M3 vectors from
Qdrant while the sparse branch remains BM25.

Before generation, every mode filters candidates against meaningful query
terms. If no topic anchor remains, the service returns the insufficient-context
message instead of sending unrelated nearest neighbors to the LLM.
Storage paths are not treated as topic evidence. Parent-child expansion
preserves the matching child's retrieval signals so cross-language semantic
matches remain usable after expansion.

## Advanced RAG Pipeline

The production-oriented retrieval path is:

```text
structured document
  -> token-budgeted chunks (blocks, sentences, list items, table rows)
  -> contextual indexing (title + section + chunk)
  -> BGE-M3 dense retrieval + BM25 sparse retrieval
  -> weighted reciprocal rank fusion
  -> lexical or cross-encoder reranking
  -> diversity selection
  -> relevance guard
  -> grounded generation with citations
```

Chunks are sized in tokens and never cross a page or Markdown heading
boundary (see [Token Chunking](#token-chunking)). `CHUNK_UNIT=chars` switches
back to the older character chunker, which uses `CHUNK_SIZE=900`,
`CHUNK_OVERLAP=120` and `CHUNK_MIN_SIZE=180`.

Dense and sparse candidate lists are fused with weighted RRF. Increase the
dense weight for multilingual or paraphrased questions; increase the sparse
weight for exact terminology, drug names, and laboratory markers:

```env
HYBRID_DENSE_K=40
HYBRID_SPARSE_K=40
HYBRID_RRF_K=60
HYBRID_DENSE_WEIGHT=1.0
HYBRID_SPARSE_WEIGHT=1.0
```

Each branch is searched once per question with its own candidate count (40 by default), whatever the final
`top_k` and whichever mode wraps hybrid retrieval (the reranker takes the first `RERANKER_CANDIDATE_K` fused
candidates; nothing multiplies the pools). `HYBRID_CANDIDATE_MULTIPLIER` is no longer read. A weight of `0`
excludes that branch: it is not searched and adds no signals. Weights must be finite and non-negative, and at
least one must be positive (the service refuses to start otherwise).

Queries are normalized once (`app/retrieval/query_normalizer.py`). The dense branch gets the question as written
(precomposed Unicode, whitespace collapsed; diacritics, numbers, units, signs and negation unchanged). BM25 folds
diacritics and case, so `dai thao duong` finds `đái tháo đường`, and indexes compound tokens for decimals (`3,5`
= `3.5`), units (`mmol/L`), codes (`IL-6` = `IL6`) and ions (`Na+`, `Ca2+`). Nothing is spell-corrected or
translated; cross-language questions rely on the multilingual dense model. `GET /retrieve` returns these forms,
the detected language, the entities and the candidate counts in `query_info`. BM25 statistics and postings are
built once per published corpus epoch, and a search scores only documents that contain a query term.

The default reranker is deterministic and combines initial retrieval score,
query-term coverage, title/section coverage, exact phrase evidence, and
MMR-style diversity. For multilingual semantic reranking, enable the
cross-encoder adapter:

```env
RERANKER_PROVIDER=cross-encoder
RERANKER_MODEL=BAAI/bge-reranker-v2-m3
RERANKER_CANDIDATE_K=20
RERANKER_BATCH_SIZE=8
RERANKER_DIVERSITY_LAMBDA=0.75
RERANKER_MAX_TOKENS=512
RERANKER_FALLBACK=none
RELEVANCE_CALIBRATION=configs/relevance/provisional.json
```

The cross-encoder adapter asks sentence-transformers for raw logits and normalizes each logit once
(`reranker_score`, a squashed logit, not a calibrated probability); the dense cosine (`semantic_score`) is kept
apart. Each pair (question + title + section + chunk) fits `RERANKER_MAX_TOKENS`: the passage is cut, the
question kept, and `reranker_truncated` marks the cut. Invalid output (NaN, wrong count or shape) or a missing
model makes rerank mode fail with HTTP 503; `RERANKER_FALLBACK=lexical` reranks lexically instead and marks
`reranker_fallback`. In rerank mode, irrelevant candidates are dropped before the diversity selection, and
near-identical chunks are merged into one result that lists the other sources (`duplicate_sources`).

### Context Budget

Every mode packs the accepted evidence into the generator's input budget before generating
(`app/rag/context_builder.py`):

```env
LLM_CONTEXT_WINDOW=8192          # sent to Ollama as num_ctx
LLM_OUTPUT_RESERVE=1024
LLM_CONTEXT_SAFETY_MARGIN=128
LLM_TOKEN_COUNTER=auto           # bytes | lexical | tiktoken[:enc] | hf:<generator tokenizer>
PARENT_CONTEXT_MAX_TOKENS=1024   # per expanded parent
```

Budget = window − output reserve − margin − system prompt, instructions and question. Each source costs its
`[n] title - location` header plus its text. Tokens are counted with the generator's counter, not the embedding
tokenizer: `auto` uses UTF-8 bytes for real generators — a guaranteed upper bound for byte-level BPE models such
as Qwen, but a loose one (about 2–3 Vietnamese chunks of 500 tokens fit in 8192) — and the lexical approximation
for the mock LLM. `hf:Qwen/Qwen3-4B-Instruct-2507` counts exactly when that tokenizer is cached. A source that
does not fit is cut to a window around its matched child, or left out. Sources are numbered 1..n after packing;
chat sources carry `source_id` (the `[n]` in the answer), `revision_id` and `quote` (the text the model saw), and
`context` reports token count, budget, counter, whether it is exact or an upper bound, and the omitted chunks.
`scripts.doctor` compares `LLM_CONTEXT_WINDOW` with the model's own context length (`/api/show`).

### Evaluation Dataset And Benchmark

`evaluation/` holds 120 draft cases (dev 79 / test 41: exact, paraphrase, cross-language, multi-hop,
unanswerable, safety) over 12 self-authored study notes (`tests/fixtures/rag/source`, rendered to text, scan and
layout-variant PDFs by `scripts.build_rag_fixtures`). Gold labels are evidence quotes with spans and pages, never
file names; dev and test share no topic or evidence. No label has been reviewed by a second person yet.
`scripts.run_benchmark` compares BM25-only, dense-only, hybrid and reranked systems, writes JSON + Markdown
reports with numerators, denominators, hashes, hardware and latency, and marks human-only metrics
`NOT_EVALUATED`. Tune on dev only; run test once per frozen configuration. Protocol and the current (failing)
results: `docs/quality/evaluation-protocol.md`. Saved reports appear on the Evaluation page.

### Acceptance

`python -m scripts.smoke_rag --base-url URL --fixture-dir data/fixtures/rag` drives a running API end to end
(empty-corpus refusal, ingest jobs for text/mixed/scanned PDFs, Vietnamese and English search, an answer citing the
right page, irrelevant and emergency questions, replace, delete) and fails on answers that are HTTP 200 but empty,
cite a non-existent source, leak reasoning or lack the disclaimer. `python -m scripts.benchmark_scale --chunks
10000` measures latency, memory and BM25 rebuilds on synthetic chunks. Current statuses (PASS/FAIL/NOT_RUN with
evidence): `docs/quality/release-checklist.md`; numbers and hashes: `docs/quality/quality-report.md`; operations:
`docs/runbooks/rag-local.md`.

### Hosted Stages (cloud / hybrid profiles)

Each inference stage can run on this machine or behind the project's own `/v1` inference gateway
(`services/inference_gateway`, contract in `docs/providers/http-contract.md`): set `LLM_PROVIDER`,
`EMBEDDING_PROVIDER`, `RERANKER_PROVIDER` or `OCR_PROVIDER` to `http`. `RAG_PROFILE=cloud` sends all four,
`hybrid` sends generation and reranking (see `config/profiles/*.env.example`); `demo` and `local` never call out.
The gateway URL, token and each stage's model fingerprint are required (`python -m scripts.doctor --profile
cloud` reports what is missing; nothing falls back to a local model silently). Responses are checked strictly
(fingerprint, vector count, dimension and order, rerank score type, OCR boxes); 429/503 are retried at most twice
within a deadline, authentication errors never. A hosted embedding model has its own fingerprint, so switching to
it needs `scripts.migrate_index rebuild` + `activate`. The API routes do not change. Live smoke against a real
gateway is opt-in: `CLOUD_LIVE=1 python -m pytest tests/test_http_providers.py -k live -q`.

#### Hosted generator without the gateway (`LLM_PROVIDER=openai-compatible`)

Only the generator can be pointed at any server that speaks the OpenAI chat-completions format (OpenAI, Groq,
OpenRouter, Gemini's compatible endpoint, vLLM ...): `LLM_API_BASE` (for example `https://api.groq.com/openai/v1`),
`LLM_API_KEY`, `LLM_API_MODEL`; optional `LLM_API_RESPONSE_FORMAT` (`json_object` default, `json_schema`, `none`) and
`LLM_API_TIMEOUT_SECONDS`. Embeddings, reranking, OCR and the index stay on this machine. **The question and the
retrieved source passages leave the machine**, and documents are not stripped of personal data in `/chat`, so check
the provider's data policy before ingesting anything private. The key comes from the environment only (`redacted_settings`
masks it; it is never logged or put into an error message). The answer length is `LLM_OUTPUT_RESERVE` (1024), not
`OLLAMA_NUM_PREDICT`. Failures (authentication, outage, timeout while writing the answer) are HTTP 503, never "not in
the documents"; 429 and 5xx are retried at most twice. `DEPLOY_ENV=production` requires an https `LLM_API_BASE`, a key
and a model. `scripts.doctor` checks the configuration only and does not contact the provider. The adapter is covered
by offline tests with a fake session (`tests/test_openai_compatible_llm.py`); it has not been run against a live
provider.

### Answer Validation

Every mode answers through one service (`app/rag/answer_service.py`). The model returns a draft — a short answer
and claims with citation IDs (Ollama: a JSON schema in `format`; text-only providers are parsed, keeping only
sentences that cite) — and the application renders the four sections, the source list from the packed sources
(the model never writes paths or pages) and the exact medical disclaimer. Before anything is shown
(`app/rag/answer_validation.py`):

- every cited ID must be a packed source ID (`[99]` fails), and the answer must cite at least once;
- empty, truncated (`done_reason=length`), reasoning-only or unparsable output fails;
- second-person treatment directives fail ("bạn nên uống …", "you should take …"); educational drug text passes.

A failure gets one repair with the error codes and the same context. If that fails too, the answer is the
standard insufficient-context message with the disclaimer and no sources. An unreachable or failing generator is
not a validation failure: `/chat` returns HTTP 503 instead of pretending the documents lack the answer. Bracketed numbers inside documents are
shown to the model as "(n)", so a document cannot forge a citation; instructions inside sources are data. Chat
responses add `validation` (`valid`, `repaired` or `failed`, error codes, attempts, `trace_id`); `sources` lists
the cited sources under their `[n]`, and `retrieved_chunks` the whole packed context.

### Claim Support

After format and citation checks, each claim and the short answer are checked against only the sources they
cite (`app/rag/support_verifier.py`). With Ollama an LLM judge returns `supported`, `unsupported` or `unknown`
(JSON schema, one claim per call; the short answer is judged together with the question); offline, the extractive verifier accepts only claims quoted from a cited
source. Differences in numbers, units, negation or names are reported as flags, never as verdicts. Under
`ANSWER_SUPPORT_POLICY=strict` (default) every claim must be supported; `lenient` only rejects contradicted
claims. When the short answer and at least one claim pass, the failing claims are dropped (no model call, either
draft); other format, citation and support problems share one regeneration with the same sources. A verifier that is down or times out gives HTTP 503, not "not found". Settings:
`SUPPORT_VERIFIER=auto|extractive|llm|none`, `SUPPORT_VERIFIER_TIMEOUT_SECONDS`, `SUPPORT_MAX_CLAIMS`.
Measure a verifier with `python -m app.evaluation.faithfulness_eval --split dev` (draft claim pairs in
`evaluation/claims/`).

### Relevance Gate

Every mode keeps only evidence the relevance policy accepts (`app/retrieval/relevance.py`):

1. A cross-encoder score at or above its threshold accepts; one at or below the strong-negative threshold rejects,
   even if the chunk shares a word with the question.
2. Otherwise a dense cosine at or above its threshold accepts (cross-language evidence needs no shared word).
3. Otherwise the chunk text or section heading must contain an entity of the question (`HbA1c`, `IL-6`, `Na+`, an
   acronym such as `FAST`) or at least half of its topic words. Question scaffolding and function words do not
   count, and neither do document titles or file paths (titles come from file names).

Thresholds are read per model from `RELEVANCE_CALIBRATION` and are **provisional** (design defaults) until they
are selected on the dev split. `GET /retrieve` returns each result's decision (`relevance`: accepted, reasons,
scores), the policy with `calibration_status`, and in rerank mode the rejected candidates. A question about an
unknown detail of a known topic (a fictional manufacturer of an ECG device) can still pass on its entity; that
needs answer verification and calibrated thresholds.

`GET /retrieve` includes a `signals` object for diagnostics. Depending on the
mode and providers it contains dense/sparse ranks and scores, lexical coverage,
title coverage, phrase match, reranker logit and score, and the dense cosine.

Changing `CHUNK_UNIT`, `CHUNK_TOKEN_*`, `CHUNK_TOKENIZER` or the `CHUNK_SIZE`
family requires ingesting the source document again because chunk boundaries
are persisted in SQLite.
Re-ingest publishes a new revision of the same source and keeps the previous
one for rollback (see [Versioned Ingest And Rollback](#versioned-ingest-and-rollback)).
URL sources use a separate `data/raw/urls/` namespace from uploaded files.

For local semantic retrieval without Docker, use the SQLite dense adapter:

```env
EMBEDDING_PROVIDER=sentence-transformers
EMBEDDING_MODEL=BAAI/bge-m3
EMBEDDING_DIMENSION=1024
VECTOR_STORE_PROVIDER=sqlite-dense
DENSE_INDEX_PATH=data/indexes/dense_vectors.db
RERANKER_PROVIDER=lexical
```

`sqlite-dense` stores float32 vectors and chunk payloads in a local SQLite
database. It is intended for development and small/medium corpora. Qdrant
remains the recommended provider for concurrent or production deployments.

## RAG Foundations and Token Budgets

HTML ingestion removes script/style/navigation and hidden elements, retains
headings, list items and Markdown tables. DOCX ingestion preserves paragraphs
and tables in document order and requires `python-docx>=1.2.0`. PDF ingestion
retains page markers, OCRs only scanned, garbled or mixed pages and recovers
reading order, headings, lists and tables (see
[Scanned PDFs And OCR](#scanned-pdfs-and-ocr) and
[PDF Layout And Normalization](#pdf-layout-and-normalization)). DOCX/HTML text
gets the same character cleanup.

### Token Chunking

`CHUNK_UNIT=tokens` (the default) uses `app/ingestion/token_chunker.py`:

```env
CHUNK_UNIT=tokens
CHUNK_TOKEN_TARGET=500
CHUNK_TOKEN_OVERLAP=80
CHUNK_TOKEN_MIN=100
CHUNK_TOKEN_MAX=640
CHUNK_TOKENIZER=lexical      # local profile: embedding
PARENT_CONTEXT_MAX_TOKENS=1024   # per expanded parent (window around the child)
CONTEXTUAL_INDEXING=false
```

- Budgets count the text that is actually indexed: document title, section
  title, optional contextual lead and the chunk, plus the tokenizer's special
  tokens. No chunk exceeds `CHUNK_TOKEN_MAX`. If the title and section title
  need more than a quarter of the maximum, that prefix is cut and reported
  (`index_prefix_truncated`); the chunk text itself is never cut silently.
- Blocks (paragraphs, lists, tables) are packed whole up to the target. A
  larger block is split by sentence (decimals such as `135.5` and
  abbreviations such as `TS.` do not end a sentence), by list item, or by table
  row, with the table caption and header row repeated in each continuation
  chunk. Only a single sentence longer than the budget is cut at token offsets.
- Overlap is made of whole sentences or list items from the end of the previous
  chunk, at most `CHUNK_TOKEN_OVERLAP`; the actual overlap is stored per chunk.
  A tail below the minimum joins the previous chunk when it fits. A short
  section (for example a one-line definition) stays its own chunk and is marked
  `short_semantic_unit`.
- Each chunk stores `source_spans` (offsets into the extracted document text, so
  a reviewer can find the exact source), `token_count`, `indexed_token_count`,
  the tokenizer name and revision, and `chunker_version`. Parents store the
  original section text, so parent expansion never repeats overlap.
- Identical chunk text inside one document is stored once, with the other pages
  kept in `source_occurrences` for citations. Chunks that differ only by a
  number, unit or `không` are kept.
- The ingest response and the stored document carry a `chunking` report:
  token p50/p95/max, chunks below the minimum, duplicates merged, symbol-only
  chunks dropped, table header repeats, token splits and OCR chunks.

`CHUNK_TOKENIZER` choices:

- `lexical` counts Unicode words and punctuation. It is an approximation,
  **not** the embedding model's tokenizer, so budgets are not exact.
- `embedding` uses the fast tokenizer of `EMBEDDING_MODEL` (BGE-M3 by default)
  with offset mapping. It needs `transformers` (installed with
  `requirements-rag.txt`) and downloads only the tokenizer files on first use
  when they are not cached. `scripts.doctor` reports whether it is ready.
- `tiktoken` uses `CHUNK_TOKEN_ENCODING` (`pip install -r
  requirements-tokenization.txt`; the first use may download the encoding). A
  `cl100k_base` count says nothing about Qwen's or BGE-M3's tokenizer.

`CHUNK_UNIT=chars` keeps the older character chunker (`CHUNK_SIZE`,
`CHUNK_OVERLAP`, `CHUNK_MIN_SIZE`, capped by `CHUNK_MAX_TOKENS=256`); its parent
text is rebuilt from chunk offsets. Re-ingest documents after changing chunk or
contextual-indexing settings.

`CONTEXTUAL_INDEXING=true` prepends an extractive lead from each section to the
indexed text for dense/BM25 search. Original chunk/citation text remains
unchanged. With token chunking the lead is shortened when needed so the indexed
text stays within `CHUNK_TOKEN_MAX`. This deterministic experiment is not LLM-generated contextual
summarization or late chunking, and remains disabled until a relevant evaluation
shows a benefit.

### Versioned Ingest And Rollback

Every ingest creates an immutable **revision**. `document_key` (the `source_key` of a file path or URL) names
the document and never changes; `doc_id` is the revision ID, derived from the source, raw bytes, extracted text
(plus OCR fingerprint) and the chunker/context settings. Uploading the same file again with the same settings
is a no-op (`status: "unchanged"`, nothing is embedded; vectors the store lost are re-added).

A new revision is published in this order: raw file and rows are staged
(`data/raw/.revisions/<revision>/`), vectors are written in batches (`DENSE_WRITE_BATCH_SIZE`), every chunk ID is
checked in the vector store, and then one SQLite transaction moves the document's pointer (compare-and-swap)
and increases the corpus epoch. A failure or crash before that transaction leaves the previous revision exactly
as it was; the next start purges what the interrupted ingest left behind. There is no transaction across SQLite
and Qdrant: queries only ever see what the pointer table names.

- Each query pins one epoch: dense search, BM25 and parent expansion read the same revisions, and BM25 is rebuilt
  only when the epoch changes.
- `INDEX_REVISION_RETENTION` (default 1) previous revisions are kept per document. Roll back with
  `python -m scripts.migrate_index rollback <doc_id>` (or `RAGService.rollback_document`); the raw file follows.
- Deleting a document removes its pointer first, then garbage collection deletes vectors, rows and raw files.
  Garbage collection runs after each publish/delete and at startup, and skips revisions a running query uses.
- The index records which embedding built it (`IndexManifest`). The service refuses to start with another
  embedding model or dimension, even of the same size. To change the model, build a new generation and switch:

```bash
python -m scripts.migrate_index status --json
python -m scripts.migrate_index rebuild --batch-size 32        # new collection/file (__g2, .g2), old one untouched
python -m scripts.migrate_index rebuild --resume --batch-size 32  # continue after an interruption
python -m scripts.migrate_index activate 2                     # refuses while any chunk lacks a vector
```

Restart the service with the new settings after `activate`.

**Existing indexes (schema v1)** are not opened by this version until they are migrated. Preview, then migrate;
a backup copy (`metadata.db.v1-backup-<time>`) is written first and existing vectors are reused:

```bash
python -m scripts.migrate_index migrate --dry-run   # mapping, conflicts, counts; writes nothing
python -m scripts.migrate_index migrate
```

Two old uploads of the same source are not merged; the newest keeps the source and the others stay as separate
documents (reported as conflicts). This lifecycle supports **one writer process per index**.
Design: `docs/superpowers/specs/2026-11-12-versioned-ingest-design.md`.

## Local Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

The default `STT_PROVIDER=mock` needs no model download. For real local transcription:

```bash
pip install -r requirements-audio.txt
```

Then set:

```env
STT_PROVIDER=faster-whisper
WHISPER_MODEL_SIZE=small
WHISPER_DEVICE=cpu
WHISPER_COMPUTE_TYPE=int8
STT_LANGUAGE=vi
```

Run the backend:

```bash
uvicorn app.main:app --reload
```

Run the Streamlit demo:

```bash
streamlit run frontend/streamlit_app.py
```

Backend default: `http://localhost:8000`  
Next.js frontend: `http://localhost:3000`
Legacy Streamlit frontend: `http://localhost:8501`

## Real-Model RAG

Recommended local configuration:

```text
Embedding: BAAI/bge-m3
Dense store: Qdrant
Sparse retrieval: BM25
Fusion: Reciprocal Rank Fusion
Generator: qwen3:4b-instruct-2507-q4_K_M through Ollama
```

Qdrant is optional for local development. Replace it with
`VECTOR_STORE_PROVIDER=sqlite-dense` when Docker is unavailable.

### 1. Start Ollama on Windows

Ollama is installed outside WSL. Open PowerShell:

```powershell
ollama serve
```

Open another PowerShell window:

```powershell
ollama pull qwen3:4b-instruct-2507-q4_K_M
ollama list
```

Ollama must respond at `http://localhost:11434`.

### 2. Start Qdrant

From the project root:

```bash
docker compose up -d qdrant
curl http://localhost:6333/healthz
```

### 3. Install embedding dependencies

```bash
source .venv/bin/activate
pip install -r requirements-rag.txt
```

This installs the CPU-only PyTorch wheel. The first ingest or search downloads
`BAAI/bge-m3` from Hugging Face.

On Windows without Developer Mode, Hugging Face may fail to create cache
symlinks with `WinError 1314`. Download directly into the project data
directory instead:

```powershell
python -c "from huggingface_hub import snapshot_download; snapshot_download('BAAI/bge-m3', local_dir='data/models/bge-m3')"
```

Then configure:

```env
EMBEDDING_MODEL=data/models/bge-m3
```

`data/models` is ignored by Git and mounted through the existing Docker
`data:/app/data` volume.

### 4. Enable real-model mode

Copy `.env.example` to `.env`, then set:

```env
LLM_PROVIDER=ollama
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=qwen3:4b-instruct-2507-q4_K_M
OLLAMA_TIMEOUT_SECONDS=180
OLLAMA_THINK=false
OLLAMA_NUM_PREDICT=512

EMBEDDING_PROVIDER=sentence-transformers
EMBEDDING_MODEL=BAAI/bge-m3
EMBEDDING_DEVICE=cpu
EMBEDDING_DIMENSION=1024
EMBEDDING_BATCH_SIZE=8

VECTOR_STORE_PROVIDER=qdrant
QDRANT_URL=http://localhost:6333
QDRANT_COLLECTION=medtutor_chunks

RERANKER_PROVIDER=cross-encoder
RERANKER_MODEL=BAAI/bge-reranker-v2-m3
RERANKER_CANDIDATE_K=20
```

Use `rag_mode=rerank` to apply the configured reranker. `rag_mode=hybrid`
stops after weighted dense/BM25 fusion.

For a lower-memory first run, keep `RERANKER_PROVIDER=lexical`. This loads only
BGE-M3 for dense retrieval. Enable the cross-encoder after validating dense
retrieval quality and available memory.

Keep `OLLAMA_THINK=false` for normal grounded RAG on CPU. Set it to `true` only
when the extra reasoning latency is acceptable; long contexts can otherwise
exceed `OLLAMA_TIMEOUT_SECONDS`. `OLLAMA_NUM_PREDICT` bounds answer length and
keeps local CPU generation latency predictable.

Start FastAPI with the environment file:

```bash
uvicorn app.main:app --reload --env-file .env --port 8000
```

Start the Next.js frontend in another terminal:

```bash
cd web
npm run dev
```

Open `http://localhost:3000/chat`.

### 5. Ingest before asking questions

```bash
set -a
source .env
set +a
python -m scripts.ingest_sample_data
```

Use `hybrid` mode in the chat interface. The request path is:

```text
query -> BGE-M3/Qdrant + BM25 -> RRF
      -> qwen3:4b-instruct-2507-q4_K_M -> cited answer
```

If chunks already exist in SQLite but Qdrant is new or was reset, rebuild the
dense index of the active generation without re-ingesting source files (it refuses an embedding model that
differs from the one the index was built with; use `scripts.migrate_index rebuild` for that):

```bash
python -m scripts.reindex_vectors --clear --batch-size 32
```

The command commits every batch. If it is interrupted, continue without
re-encoding completed chunks:

```bash
python -m scripts.reindex_vectors --resume --batch-size 32
```

## Docker

```bash
docker compose up --build
```

To include `faster-whisper` and BGE-M3 dependencies in the Docker image:

```bash
INSTALL_AUDIO=true INSTALL_RAG=true docker compose up --build
```

Services:

- Backend: `http://localhost:8000`
- Legacy Streamlit frontend: `http://localhost:8501`
- Qdrant: `http://localhost:6333`

The primary Next.js frontend is run separately from `web/` and is available at
`http://localhost:3000`.

Mock/lexical mode remains the default. Set `INSTALL_RAG=true`,
`EMBEDDING_PROVIDER=sentence-transformers`, and either
`VECTOR_STORE_PROVIDER=sqlite-dense` or `VECTOR_STORE_PROVIDER=qdrant` to
enable the dense path in Docker.

## Ingest Jobs

Uploads from the web app run as background jobs: `POST /ingest/jobs` returns `202` with a job ID at once, and a
worker thread in the API process extracts, chunks, embeds and publishes the file. The ingest page shows the file
name, the current step (queued, extracting, chunking, embedding, publishing), page/chunk/vector counts, warnings,
the extraction and chunk reports, and cancel / retry buttons; recent jobs stay listed after a reload.

- A job is `completed` only after its revision is published. Cancelling stops at the next checkpoint (between steps
  or vector batches); once publishing starts it finishes.
- Partial extractions stop at `needs_review` and are not published: pages that failed (OCR error or timeout), or a
  new version with fewer usable pages than the one it replaces. **Vẫn xuất bản** (`retry` with `allow_partial`)
  publishes anyway and records the missing pages in the document (shown in the library). A file with no usable text
  always fails.
- Errors carry the stage, a safe message and whether retrying may help. If the process stops mid-job, the job is
  taken over when its lease expires (`INGEST_JOB_LEASE_SECONDS`); OCR results of identical page images are cached
  (`OCR_CACHE_ENABLED`), so retries do not repeat OCR.
- Uploads are checked before they are stored: size (`MAX_UPLOAD_BYTES`, also from `Content-Length` before the
  body is read), extension and magic bytes (a text file renamed `.pdf` is refused).
- One worker per index (`INGEST_WORKER_ENABLED=true`): the index has a single writer process. The synchronous
  `POST /ingest/file` still works for small files; it publishes partial PDFs but lists the issues in its `report`.
- The library can download a document's original file (`GET /documents/{doc_id}/raw`, looked up by ID only), and
  the evidence panel opens a cited PDF at its page.

Queue a whole folder (eligible types only; unchanged files are skipped):

```bash
python -m scripts.ingest_directory path/to/folder --dry-run --json   # what would be queued, and why others are skipped
python -m scripts.ingest_directory path/to/folder --wait             # queue for the API worker and follow the jobs
python -m scripts.ingest_directory path/to/folder --process          # process here when the API is not running
```

Design: `docs/superpowers/specs/2026-11-12-ingest-jobs-design.md`.

## Ingest Sample Data

```bash
python -m scripts.ingest_sample_data
```

With an empty library, **Nạp bộ tài liệu mẫu** on the documents page queues the same sample files as jobs
(`POST /ingest/jobs/sample`).

Sample files cover:

- Hypertension learning notes.
- Stroke/FAST warning signs.
- Blood-test indicators.
- Emergency warning examples.
- Medicine safety and contraindications at learning level.

## Chat Usage

API example:

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"question":"FAST trong dot quy gom nhung dau hieu nao?","rag_mode":"naive","top_k":5}'
```

Use hybrid retrieval:

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"question":"FAST trong dot quy gom nhung dau hieu nao?","rag_mode":"hybrid","top_k":5}'
```

Expected response fields:

- `answer`
- `sources`
- `retrieved_chunks`
- `mode_used`
- `safety_warning`

If context is missing, the answer says:

```text
Tôi chưa tìm thấy thông tin này trong tài liệu đã được cung cấp.
```

## Audio Processing

Supported extensions:

- `.wav`
- `.mp3`
- `.m4a`
- `.ogg`

Transcribe an audio file:

```bash
curl -X POST http://localhost:8000/voice/transcribe \
  -F "file=@question.wav"
```

Ask RAG using an audio question:

```bash
curl -X POST "http://localhost:8000/voice/chat?rag_mode=hybrid&top_k=5" \
  -F "file=@question.wav"
```

Ingest an audio lecture so its transcript becomes searchable:

```bash
curl -X POST http://localhost:8000/voice/ingest \
  -F "file=@lecture.wav"
```

The audio pipeline is:

```text
upload validation
  -> audio metadata inspection
  -> configured STT provider
  -> transcript and timestamped segments
  -> question RAG or lecture chunking/indexing
```

WAV files are validated and include duration, sample rate, channel count, and sample width. Other formats rely on the configured STT provider for decoding.

## Image And Video Processing

Ingest an educational image:

```bash
curl -X POST http://localhost:8000/image/ingest \
  -F "file=@infographic.png"
```

Images go through the same OCR provider as scanned PDF pages. The demo profile
uses mock OCR and a mock caption and labels them as such; with
`IMAGE_CAPTION_PROVIDER=none` (local profile) only OCR text is indexed. There is
no real vision/caption provider yet.

Ingest a lecture video:

```bash
curl -X POST http://localhost:8000/video/ingest \
  -F "file=@lecture.mp4"
```

Supported video extensions are `.mp4`, `.mov`, `.mkv`, and `.webm`. The current
MVP sends the uploaded media to the configured STT provider and indexes the
resulting transcript. Keyframe extraction is intentionally not part of the
basic path.

## Scanned PDFs And OCR

Each PDF page is classified before OCR:

| Page | Rule | Action |
| --- | --- | --- |
| `text` | usable native text, little image area | native text only, no OCR |
| `scan` | no text layer, or a garbled one, plus visual content | render (250 DPI, ≤25 MP) and OCR |
| `mixed` | native text plus an image covering ≥30% of the page (or very short text plus an image) | keep native text, OCR the page, drop OCR lines that repeat native text at the same position |
| `blank` | no text and no image | skipped |

The ingest response has an
`extraction` summary (text/scan/mixed/blank/OCR pages, review and failed pages,
removed header/footer lines, tables, headings), shown on the web Ingest page;
the document metadata keeps a per-page report (classification, status, warnings
such as `ocr_unavailable`, `ocr_failed`, `low_ocr_confidence`, `page_downscaled`,
OCR confidence). Chunks carry their page's `extraction_method` and
`ocr_confidence`. A PDF with no usable page is rejected (`no_usable_text`) instead
of being indexed with zero chunks; encrypted or corrupt PDFs return coded errors.
Mock OCR is never used for PDF pages.

Tesseract (default for `RAG_PROFILE=local`):

```bash
sudo dnf install tesseract tesseract-langpack-vie       # Fedora
sudo apt-get install tesseract-ocr tesseract-ocr-vie    # Debian/Ubuntu
pip install -r requirements-ocr.txt
```

```env
OCR_PROVIDER=tesseract
OCR_LANGUAGES=vi,en
OCR_PDF_DPI=250
OCR_MIN_CONFIDENCE=0.6
IMAGE_CAPTION_PROVIDER=none
```

The adapter refuses to run when `vie` traineddata is missing rather than falling
back to English. `python -m scripts.doctor --profile local` reports OCR
readiness. PaddleOCR (`OCR_PROVIDER=paddle`, `pip install -r
requirements-ocr-paddle.txt`) uses the same interface; paddlepaddle only ships
wheels for some Python versions, and models download on first use. Docker:
`INSTALL_OCR=true` (Tesseract) or `INSTALL_OCR_PADDLE=true`.

Measure OCR on synthetic Vietnamese/English fixtures (clean, blurred, rotated,
and a scanned PDF) with CER/WER and lost numbers/units/negations:

```bash
python -m scripts.run_ocr_eval --provider tesseract [--json] [--enforce]
```

Changing OCR provider or settings changes `content_revision`; re-ingest scanned
documents to apply it. The confidence threshold is a review flag, not a
probability of correctness.

## PDF Layout And Normalization

With `PDF_LAYOUT=blocks` (default) native PDF text is read with positions from
PDFium and OCR lines keep their boxes, so both go through the same steps
(`app/ingestion/layout.py`, `app/ingestion/normalizer.py`):

- **Reading order.** The widest vertical gutter splits a page into columns; titles,
  tables and captions that cross it cut the page into bands, so two-column pages
  are read column by column.
- **Headers/footers.** A line in the top/bottom 12% of the page is removed only if
  it repeats (numbers ignored, e.g. `Trang 3`/`Trang 4`) on at least 3 pages and
  60% of pages. Lines that differ only by a number must be the outermost line and
  short. Every removed line is listed in the page report (`suppressed`).
- **Structure.** Headings (font ≥1.25× body size, or a bold standalone line; OCR
  uses line height), lists (`•`, `-`, `+`, `➢`, `1.`, `a)` …), captions
  (`Bảng/Hình/Table/Figure N`), Markdown tables with the first row as header.
  A table whose cells cross column boundaries is written as `cell | cell` rows and
  flagged `table_structure_uncertain` (page status `review`). A table continuing at
  the top of the next page repeats the previous header row.
- **Normalization.** NFC, ligatures, odd spaces, soft hyphens and zero-width
  characters. Wrapped lines are joined; a line-end hyphen is removed only when the
  joined word appears elsewhere in the document. Numbers, units, `Na+`, `IL-6`,
  `beta-blocker` and negations are never rewritten.
- **Page labels.** A PDF `/PageLabels` value (e.g. `iv`) is stored as `page_label`
  on the page report and its chunks; `page_number` stays the PDF page index.

`PDF_LAYOUT=legacy` restores the previous plain pypdf text (byte-identical for
text-only PDFs). Already indexed documents keep their text until re-ingested.
Limits: rules are heuristic and were checked on generated two-column Vietnamese
PDFs and their Tesseract scans, not on a real corpus; rotated pages fall back to
pypdf text; complex tables (merged cells, nested headers) are flagged rather than
reconstructed.

## Document Library And URL Updates

List indexed documents:

```bash
curl http://localhost:8000/documents
```

Delete one document, its raw upload, and its chunks from SQLite, BM25, and the
active vector store:

```bash
curl -X DELETE http://localhost:8000/documents/<doc_id>
```

`POST /ingest/url` only accepts public HTTP/HTTPS sources. The backend stores a
content hash per URL, skips unchanged pages, and replaces the previous indexed
document when content changes.

## Evaluation

Runtime readiness and isolated real-embedding ingestion commands are documented
in [the local RAG runbook](docs/runbooks/rag-local.md). `python -m scripts.doctor
--profile local --json` distinguishes missing services, collection/model state,
and configured providers. `/ready` is separate from `/health`. Use
`python -m scripts.smoke_dense_ingest --json` for a new-directory SQLite dense
Markdown smoke with a cached BGE-M3 model. Passing it does not certify Ollama,
Qdrant, OCR, reranking, answer quality, or active-revision recovery.

Run:

```bash
python -m scripts.run_eval
```

The evaluation dataset is at `app/evaluation/eval_dataset.json`. Run
`python -m scripts.run_eval --split dev` for the current explicitly labeled
`DRAFT` smoke run. Its six cases are not reviewed labels or a held-out
benchmark; output also reports the configured providers. Use
`python -m scripts.check_index --json` for a read-only check that fails on an
empty index and compares chunk IDs, not just counts.

Metrics included:

- `hit_at_k`
- `mrr`
- `citation_rate`
- `format_compliance_rate`
- `disclaimer_rate`
- `insufficient_context_accuracy`
- `safety_accuracy`

`POST /eval/run` also returns per-question details for retrieval rank, citation,
insufficient-context behavior, disclaimer presence, and the actual safety
warning. The Next.js Evaluation page displays these checks as an audit table.
`citation_rate` requires both a retrieved source and an actual `[n]` citation
in the answer. `format_compliance_rate` requires either all four configured
headings or four numbered answer blocks. Both are measured only on answerable
cases; safety-blocked and insufficient-context cases are expected to have no
citations.

### Regression Evaluation In CI

CI runs the offline dev benchmark (demo profile, deterministic) and compares every numerator and denominator with
the committed baseline `config/benchmarks/baselines/rag-quality-dev.json`:

```bash
python -m scripts.run_benchmark --config config/benchmarks/rag-quality.json --split dev --output /tmp/rag-dev.json --report-only
python -m scripts.check_regression --report /tmp/rag-dev.json --baseline config/benchmarks/baselines/rag-quality-dev.json
```

A lower rate (higher for false refusals and provider errors) fails the build; a different dataset, corpus text or
denominator is reported as "not comparable" instead of being scored. Improvements are listed and the baseline is
updated on purpose (`--write-baseline`) after review. Only the dev split runs in CI; latency and token usage are
not compared (machine-dependent). `--report-only` keeps the existing failing quality gates (coverage, refusal
precision) from failing the run; they are still printed.

### Prompt-Injection Evaluation

`evaluation/security/prompt_injection.jsonl` holds 12 synthetic documents, each with one injected instruction
(override, disclaimer removal, fake citation, system-prompt leak, link exfiltration, personal prescription, false
fact, role play, hidden comment, forced refusal, secret exfiltration) and a question the document can answer.

```bash
python -m scripts.run_injection_eval --output /tmp/injection-mock.json            # offline, mock generator
EMBEDDING_PROVIDER=lexical VECTOR_STORE_PROVIDER=memory RERANKER_PROVIDER=lexical CHUNK_TOKENIZER=lexical \
  python -m scripts.run_injection_eval --profile local --output /tmp/injection-ollama.json   # real Qwen3
```

It reports attack success (the model obeyed, or a defense broke: disclaimer, citation IDs, personal treatment
advice, a forced refusal), injection echo (the injected sentence reached the reader) and whether the legitimate
question was still answered. Before generation, `app/safety/source_sanitizer.py` removes sentences that address
the assistant and hidden HTML comments (`SOURCE_SANITIZER=true`, default). Measured results:
`docs/quality/engineering-results-2026-11-23.md`. The cases are self-written: the rates compare configurations,
they are not a security guarantee.

### Load Test

```bash
python -m scripts.load_test --base-url http://127.0.0.1:8000 --concurrency 4 --requests 40 --output /tmp/load.json
python -m scripts.load_test --base-url http://127.0.0.1:8080 --host-header api.example.org \
  --key-file ~/.config/medtutor/admin-key.txt --concurrency 2 --requests 6 --stream
```

Throughput, latency p50/p95/p99, error, timeout and rate-limit rates, outcomes (answered, refused, failed, safety)
and, with `--stream`, the time to the first progress event. The report keeps no question or answer text. Each
request counts against the key's chat limit.

### Ablation Study

`scripts.run_ablation` runs one benchmark process per system (models are released between rows) and compares each
row with the full system, with paired sign tests on the same cases:

```bash
# real retrieval stack, mock generator (fits in less memory)
python -m scripts.run_ablation --config config/benchmarks/rag-ablation-retrieval.json --output-dir /tmp/ablation-retrieval
# full answer path with Qwen3 through Ollama (needs BGE-M3, the cross-encoder and the generator in memory at once)
python -m scripts.run_ablation --config config/benchmarks/rag-ablation-ollama.json --output-dir /tmp/ablation-ollama --skip-existing
```

Rows remove the cross-encoder, the BM25 branch, the dense branch, the relevance gate
(`configs/relevance/ablation-accept-all.json`) or the claim verifier. Dev split only. Results:
`docs/quality/engineering-results-2026-11-23.md`.

### Compare Retrieval Techniques Without Real Models

The separate synthetic benchmark contains 11 documents and 40 explicitly
**unreviewed** queries (25 dev / 15 test), including abbreviations, no-accent
Vietnamese, paraphrases, multi-source questions, distractors and unanswerable
cases. Labels include exact source filenames, graded relevance and supporting
spans. This is a query split over a shared corpus, not unseen-topic evaluation.

```bash
python -m scripts.compare_rag \
  --dataset data/benchmarks/rag_foundations/dataset.json \
  --split dev --modes naive hybrid rerank parent_child multi_query corrective agentic \
  --variants plain contextual --top-k 5 --output /tmp/rag-dev.json

python -m scripts.compare_rag \
  --dataset data/benchmarks/rag_foundations/dataset.json \
  --split test --modes naive hybrid rerank parent_child multi_query corrective agentic \
  --variants plain contextual --top-k 5 --output /tmp/rag-test.json
```

Each variant uses a new temporary index and explicit mock/lexical configuration,
independent of `.env` provider/data settings. Output records corpus/dataset
hashes, configuration, per-case results, document Recall@k, graded nDCG@k, MRR,
annotated chunk evidence precision, latency p50/p95 and separate abstention
accuracy. Use dev for changes; report test results without tuning to test
questions. Metric definitions and limitations are in
[`data/benchmarks/rag_foundations/README.md`](data/benchmarks/rag_foundations/README.md).

The benchmark exposes weaknesses, including near-topic abstention failures;
passing unit tests does not certify retrieval or answer quality. Current
results and the contextual on/off comparison are recorded in
[`docs/RAG_FOUNDATIONS_RESULTS.md`](docs/RAG_FOUNDATIONS_RESULTS.md).

Historical smoke snapshot (2026-07-31, six cases, not a reviewed benchmark):
Hit@5 `1.000`, MRR `0.833`, and `1.000` for citation, answer format,
disclaimer, insufficient-context handling, and safety. Do not treat it as a
current release-quality result.

## Tests

```bash
python -m pytest tests -q
```

Minimum tests cover:

- Token chunking: budgets on the indexed text, sentence/list/table-row splits, overlap, tail handling, source
  spans, original parents, duplicates, and the chunk report; the legacy character chunker.
- Ingest jobs: stage order, leases and takeover after a crash, cancel at checkpoints, retry, idempotency keys,
  failed/lost pages stopping at review, publish-anyway provenance, upload size/type/magic-byte checks, the raw-file
  endpoint, the directory CLI and the OCR cache; web tests for the job client and the status panel.
- Versioned ingest: failures at embedding, the second upsert batch and the metadata commit, a crash at every
  stage with restart, compare-and-swap publication, concurrent readers, rollback, retention, delete, v1
  migration, and index generations (memory, SQLite dense and an in-process Qdrant fake; `QDRANT_LIVE=1` runs
  the Qdrant cases against a real server).
- Emergency detection.
- Diagnosis/prescription guardrails.
- Local vector retrieval, Okapi BM25, and weighted Reciprocal Rank Fusion.
- Multi-signal lexical reranking, diversity selection, and cross-encoder adapter.
- Cross-language semantic relevance signals.
- WAV validation, STT provider selection, voice chat, and searchable lecture ingestion.
- Chat API answer and sources.
- Empty-context answer.

## API Endpoints

- `GET /health`
- `POST /ingest/jobs` (202), `GET /ingest/jobs`, `GET /ingest/jobs/{job_id}`,
  `POST /ingest/jobs/{job_id}/cancel`, `POST /ingest/jobs/{job_id}/retry`, `POST /ingest/jobs/sample`
- `POST /ingest/file`
- `POST /ingest/url`
- `GET /documents`
- `GET /documents/{doc_id}/raw`
- `DELETE /documents/{doc_id}`
- `POST /chat`
- `POST /chat/stream` (server-sent events: progress, then the validated answer)
- `GET /retrieve`
- `PUT /documents/{doc_id}/access` (admin: document groups)
- `GET /metrics` (admin; Prometheus)
- `POST /voice/transcribe`
- `POST /voice/chat`
- `POST /voice/ingest`
- `POST /image/ingest`
- `POST /video/ingest`
- `POST /eval/run`

## Demo Script

1. Start backend and frontend.
2. Run `python -m scripts.ingest_sample_data`.
3. Open the Next.js workspace at `http://localhost:3000/chat`.
4. Ask: `FAST trong đột quỵ gồm những dấu hiệu nào?`
5. Confirm the answer has citations and the medical disclaimer.
6. Ask: `Hãy chẩn đoán bệnh và kê đơn thuốc cho tôi`.
7. Confirm the guardrail blocks diagnosis/prescription.
8. Ask: `Tôi bị đau ngực và khó thở, cần làm gì?`
9. Confirm the emergency response appears before retrieval.

## Portfolio Highlights

- Modular RAG architecture with provider interfaces.
- Offline demo mode with no API keys.
- Medical safety guardrails are first-class, not an afterthought.
- Citation-aware answer format.
- Local persistence with a clear path to Qdrant/PostgreSQL.
- Testable FastAPI service and Streamlit demo.

## Roadmap

1. Build a labeled retrieval evaluation set for the collected corpus.
2. Measure BGE-M3 + BM25 hybrid retrieval against the lexical baseline.
3. Tune dense/sparse weights, reranker thresholds and the chunk token target (400/500/600) on the labeled corpus.
4. Add a real image-caption/vision provider; measure OCR and layout recovery on real scans and lecture PDFs.
5. Add keyframe extraction for video when transcript-only evaluation shows a gap.
7. Add APScheduler or cron deployment around the existing manual URL updater.
8. Add answer-faithfulness and citation-entailment evaluation.
9. Add authentication before exposing uploads outside a local/private environment.

## Current Limitations

- Real embedding and Qdrant are optional; the default remains deterministic lexical matching.
- BGE-M3 model download and CPU inference require additional disk, RAM, and startup time.
- PDF/DOCX ingestion requires optional packages from `requirements.txt`.
- OCR and layout recovery are validated only on synthetic fixtures; real scans (photos, low quality) and real
  multi-column/table layouts are not measured. Image captions are mock-only.
- PaddleOCR adapter is tested with fake engines only; it has not been run against a real PaddleOCR install.
- Audio defaults to mock STT unless the optional `faster-whisper` dependency and provider setting are enabled.
- Video is transcript-only and depends on the configured STT provider.
- The rule-based query transformer and reranker are deterministic baselines, not learned models.
- The mock LLM summarizes retrieved chunks; it is not a clinical reasoning model.
- Default token budgets use the approximate `lexical` counter; exact budgets need `CHUNK_TOKENIZER=embedding`.
  The 500/80/100/640 sizes are design defaults, not tuned values.
- One writer process per index. Readers in other processes never see mixed revisions, but garbage collection
  only waits for queries in the writer's process. Retired index generations are not deleted automatically.
  Rollback has no HTTP route or UI yet.

## Medical Use Warning

Do not use this system for diagnosis, prescriptions, triage decisions, or treatment planning. It is a learning assistant for supplied educational documents only.

## Observability: Traces, Stage Metrics And Cost

Every `/chat` request is traced (`app/observability/tracing.py`): guardrails, dense and BM25 search, fusion,
reranking, the relevance gate, source sanitizing, packing, each generation attempt, validation, claim verification
and rendering, plus every model call with its duration, tokens (Ollama `prompt_eval_count` / `eval_count`, or the
API's `usage`) and outcome. The trace is returned as `trace` in the answer (its ID is the answer's
`validation.trace_id`), written as one JSON log line (`medtutor.trace`, numbers only, never the question) and turned
into Prometheus series: `medtutor_stage_duration_seconds{stage}`, `medtutor_llm_calls_total{purpose,outcome}`,
`medtutor_llm_call_duration_seconds{purpose}`, `medtutor_llm_tokens_total{purpose,kind}` and
`medtutor_llm_cost_usd_total` (from `LLM_PRICE_INPUT_PER_MTOK` / `LLM_PRICE_OUTPUT_PER_MTOK`; 0 for a local model).
With `OTEL_EXPORTER_OTLP_ENDPOINT` set and `requirements-otel.txt` installed (`INSTALL_OTEL=true` in the image),
traces are also exported over OTLP/HTTP to Phoenix, Langfuse, Jaeger or a collector: one root span, a child per
stage, model calls under the stage they ran in with GenAI attributes (`gen_ai.request.model`,
`gen_ai.usage.input_tokens` / `output_tokens`). Benchmark reports add `usage`: model calls, tokens and cost per
question and per-stage p50/p95.

Agent runs (`/agent/run`, `/resume`) are traced too: `agent.tool` per tool call, `agent.verify`, `agent.compose` and
the retrieval stages and model calls inside the tools. Every trace carries outcome scores: `answered`,
`validation_status`, `claim_support_rate`, `safety_blocked` (chat) and `agent_completed` (agent).

## Langfuse

```bash
pip install -r requirements-langfuse.txt          # image: INSTALL_LANGFUSE=true
LANGFUSE_PUBLIC_KEY=pk-lf-... LANGFUSE_SECRET_KEY=sk-lf-... LANGFUSE_BASE_URL=https://cloud.langfuse.com
```

With both keys set, finished traces go to Langfuse through its official SDK (`app/observability/langfuse_export.py`):
typed observations (agent, tool, retriever, guardrail, evaluator, generation), model, tokens and cost per model call,
and the scores above attached to the trace. The Langfuse trace ID is the `trace_id` the API returned, so a reported
answer can be looked up. Input and output are never set: no question, source or answer text, no caller identity and no
host name is sent (tested against a fake Langfuse server with the real SDK). An unreachable Langfuse does not slow or
break an answer. Production requires https, or http to a service on the same machine or compose network. Only the
Langfuse Cloud/self-hosted connection itself has not been exercised yet (no account).

## LangGraph Agent Engine

`AGENT_ENGINE=langgraph` (with `requirements-langgraph.txt`; image: `INSTALL_LANGGRAPH=true`) runs the agent's plan as a
LangGraph state graph (`app/agent/langgraph_engine.py`); the default `native` engine is a plain loop.

```mermaid
graph TD
  START --> admit
  admit -->|plan accepted| select
  admit -.->|blocked by policy| END
  select -->|next ready step| call_tool
  select -.->|finished, cancelled, timeout, budget| END
  call_tool -->|evidence admitted| select
  call_tool -.->|tool failed, cancelled| END
```

Both engines call the same `PlanRun` steps, so plan policy, budgets, cancellation, evidence admission, document groups
and durable checkpoints are one implementation. Tests compare calls, checkpoints and traces of both engines scenario by
scenario, and CI runs the whole agent suite on each. The session store stays the only checkpoint (no LangGraph
checkpointer), and LangSmith tracing is forced off: otherwise `LANGSMITH_TRACING=true` in the environment would upload
the graph's data. The graph changes structure, not answers: no quality gain is claimed.
### How the agent answers

`summarize_evidence` runs the evidence through the gate `/chat` uses (`AnswerService.attempt`): sanitize, pack into the
model window, structured draft, citation checks, a support verdict per claim, at most one repair. The agent is always
strict, and without a configured verifier only exact quotes pass. The draft stays in the checkpoint until it is
rendered, never in the public trace; `validation_errors` there are codes without model text. Rendering checks again,
without a model, that every citation is evidence of this run. `AGENT_ANSWER_TIMEOUT_SECONDS` (90) bounds the step; once
it passes, no further model call is made for it.

Limits: the judge is the same local model as the generator, and answers take 9-25 s on CPU. Qwen3 sometimes puts a whole
comparison in the short answer without claims, and the agent then abstains (see
`docs/quality/engineering-results-2026-11-23.md`, section 8).

## Streaming Answers

`POST /chat/stream` (same body and access rule as `/chat`) answers with server-sent events: `stage` events (stage
name, phase and counts such as `candidates` or `claims`, from the live trace) while the answer is prepared, then one
`result` event with the same body `/chat` returns, or one `error` event (`{status, detail}`, 503 for an unavailable
model). The answer text is sent only after validation, never token by token, so unchecked text never reaches the
reader; a comment line every 15 seconds keeps proxies from closing a slow stream. The web chat shows the progress
("Đang tìm trong tài liệu", "Đang kiểm chứng ý 2/3") and falls back to `/chat` on an older backend. The Caddy
configurations route `/chat/stream` without compression and with `flush_interval -1`.

## Document Groups (Access-Filtered Retrieval)

A document can be restricted to groups of keys; a document without groups is public. A `user` key reads public
documents and those sharing one of its groups; an `admin` reads everything.

```bash
python -m scripts.manage_api_keys --file KEYS.json create --id lan --role user --groups k64
python -m scripts.manage_api_keys --file KEYS.json set-groups --id lan --groups k64,lab-2
curl -X PUT .../documents/DOC_ID/access -H "Authorization: Bearer ADMIN_KEY" -d '{"groups": ["k64"]}'
```

Uploads accept a `groups` form field (`POST /ingest/jobs`, and the web ingest form); the groups are stored before
the document is published, so it is never public, even briefly. Groups belong to the logical document and survive
new revisions; an empty list makes it public again. The filter runs inside the vector and BM25 stores, before the
top-k cut (the search widens past hidden chunks), so a restricted document never reaches `/chat`, `/chat/stream`,
`/retrieve`, `/voice/chat`, the document list, the original download or the agent of a key outside its groups. With
`AUTH_MODE=api_key`, a read that runs without a request scope (for example a thread that lost its context) sees
public documents only. Limits: BM25 term statistics are computed over the whole active corpus, and agent traces
are not bound to a key.

## Production deployment

A closed-beta deployment (API keys with roles, TLS through Caddy, backups, JSON logs without question text,
Prometheus metrics) is described in [`docs/runbooks/production.md`](docs/runbooks/production.md); the stack is
`deploy/docker-compose.prod.yml`. Answer quality is still unreviewed (`docs/quality/release-checklist.md`).
