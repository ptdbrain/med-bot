# Hosted stages and the /v1 inference gateway (Task 14) — design

Date: 2026-11-13. Scope: Task 14 of `docs/superpowers/plans/2026-09-22-rag-quality-completion.md`.

- Contract: `docs/providers/http-contract.md` (`POST /v1/ocr|embeddings|rerank|generate`, `GET /v1/health`,
  bearer token, `request_id` + `model_fingerprint` in every response).
- Transport (`app/providers/http_transport.py`): (connect, read) timeouts, total deadline, at most 2 retries for
  429/503 with capped `Retry-After`, none for 401/403/timeouts, cancel callback, typed errors, logs without
  payloads or token.
- Adapters with the existing interfaces: `HttpOCRProvider`, `HttpEmbeddingProvider` (declared fingerprint and
  dimension, count/order/finite checks, client-side normalization, fingerprint `http:<declared>:normalized`),
  `HttpReranker` (logit vs probability semantics like the local cross-encoder), `HttpLLM` (structured drafts,
  support judge; reasoning dropped; failures → `LLMUnavailable`).
- Configuration: `GATEWAY_URL`, `GATEWAY_TOKEN` (repr hidden, redacted in reports), `*_HTTP_FINGERPRINT`,
  `HTTP_*` timeouts; profiles `cloud` (all stages) and `hybrid` (llm + reranker); `demo`/`local` make no
  outbound calls; missing values are doctor errors and factory `ValueError`s, never a silent local fallback.
- Gateway (`services/inference_gateway`): FastAPI, constant-time token check, request limits, local backends
  (Tesseract/PaddleOCR, BGE-M3, cross-encoder logits, Ollama), refuses to start without a token.
- Tests: fake HTTP for every contract violation and retry rule; adapters against the gateway in-process;
  `CLOUD_LIVE=1` live smoke (≤3 requests). Live smoke: **not run** (no deployment or credentials).
