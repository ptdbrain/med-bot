# Inference gateway HTTP contract, version 1

The app's `http` stages (`LLM_PROVIDER`, `EMBEDDING_PROVIDER`, `RERANKER_PROVIDER`, `OCR_PROVIDER`) speak this
contract to one base URL (`GATEWAY_URL`). `services/inference_gateway` implements it; any other server can, but
this project does not claim compatibility with a specific SaaS API. Mapping a SaaS provider means writing a small
gateway (or backend) that returns exactly these shapes.

## Common rules

- `POST`, JSON in and out, `Authorization: Bearer <GATEWAY_TOKEN>`. The client sends `X-Request-ID`; every
  response carries `request_id` (echoed or new) and the stage's `model_fingerprint`.
- The client declares the fingerprint it expects (`*_HTTP_FINGERPRINT`); a different one is rejected, never
  adopted. Embedding dimension is declared too (`EMBEDDING_DIMENSION`).
- Status codes: 401/403 → not retried; 429/503 → retried at most twice, honoring `Retry-After` up to
  `HTTP_RETRY_AFTER_CAP_SECONDS`; 413/422 → request too large or invalid; other errors → not retried. Each attempt
  has connect/read timeouts and the call has a total deadline (`HTTP_DEADLINE_SECONDS`).
- Bodies are not logged on either side; logs hold stage, status, attempt and latency.

## `POST /v1/ocr`

Request: `{"image_base64": "<PNG/JPEG>", "page_number": 1, "languages": ["vi", "en"]}`

Response: `{"request_id", "model_fingerprint", "blocks": [{"text", "bbox": [x0, y0, x1, y1] | null,
"confidence": 0..1 | null, "kind": "paragraph|heading|list|table|caption"}], "confidence": 0..1 | null,
"warnings": []}`. Boxes are normalized with a top-left origin. `null` confidence means unknown (not 0).

## `POST /v1/embeddings`

Request: `{"texts": ["..."], "purpose": "query" | "document"}`

Response: `{"request_id", "model_fingerprint", "dimension", "vectors": [[...]], "indices"?: [..]}`. One vector per
text, in request order (or reordered by `indices`, which must be a permutation). The client L2-normalizes.

## `POST /v1/rerank`

Request: `{"query": "...", "documents": [{"id": "c1", "text": "..."}]}`

Response: `{"request_id", "model_fingerprint", "score_type": "logit" | "probability",
"results": [{"id": "c1", "score": 2.0}]}`. Every document is scored exactly once. Logits are normalized by the
client exactly like the local cross-encoder (`normalize_logit`); probabilities must lie in [0, 1].

## `POST /v1/generate`

Request: `{"messages": [{"role": "system|user|assistant", "content": "..."}], "schema": {JSON schema} | null,
"max_output_tokens": 1024, "temperature": 0.1}`

Response: `{"request_id", "model_fingerprint", "content": "...", "finish_reason": "stop" | "length",
"usage": {"prompt_tokens", "completion_tokens"}}`. With a schema, `content` is the JSON document. Reasoning or
thinking text is never returned; the client ignores such fields if a server sends them.

## `GET /v1/health`

Unauthenticated liveness: `{"status": "ok", "stages": [...]}`; no model call, no data.
