# MedTutor inference gateway

Serves the project's `/v1` contract (`docs/providers/http-contract.md`) so OCR, embeddings, reranking and
generation can run on another machine (a GPU box or a private cloud VM) while the API keeps the same routes.

```bash
pip install -r requirements.txt -r services/inference_gateway/requirements.txt -r requirements-rag.txt
export GATEWAY_TOKEN=$(python -c "import secrets; print(secrets.token_urlsafe(32))")
export GATEWAY_LLM_FINGERPRINT=qwen3-4b-instruct-2507-q4_K_M GATEWAY_OLLAMA_MODEL=qwen3:4b-instruct-2507-q4_K_M
uvicorn --factory services.inference_gateway.app:create_app_from_env --host 0.0.0.0 --port 9000
```

Backends (loaded on first use): Tesseract or PaddleOCR (`GATEWAY_OCR_ENGINE`), sentence-transformers
`GATEWAY_EMBEDDING_MODEL` (BAAI/bge-m3), cross-encoder `GATEWAY_RERANKER_MODEL` (raw logits), Ollama
`GATEWAY_OLLAMA_URL`/`GATEWAY_OLLAMA_MODEL`. Fingerprints (`GATEWAY_*_FINGERPRINT`) are what clients must
declare. Limits: `GATEWAY_MAX_TEXTS` (64), `GATEWAY_MAX_DOCUMENTS` (64), `GATEWAY_MAX_IMAGE_BYTES` (20 MB),
`GATEWAY_MAX_OUTPUT_TOKENS` (2048). The gateway refuses to start without `GATEWAY_TOKEN`; put TLS in front of it
(a reverse proxy) before exposing it beyond a private network.

Point the app at it with `config/profiles/cloud.env.example` or `hybrid.env.example`, then check with
`python -m scripts.doctor --profile cloud --probe-models` (calls only `GET /v1/health`).

Live smoke against a real deployment (opt-in, at most 3 requests and 128 generated tokens):
`CLOUD_LIVE=1 python -m pytest tests/test_http_providers.py -k live -q`.

Status in this repository: contract, adapters and gateway are tested with fakes; no live gateway deployment has
been smoke-tested yet.
