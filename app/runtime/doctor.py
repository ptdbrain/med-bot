from __future__ import annotations

import importlib.util
import json
import math
import os
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from urllib.parse import quote

import requests

from app.config import Settings
from app.security.production import production_problems

CheckStatus = Literal["ok", "missing", "error", "not_checked"]


@dataclass(frozen=True)
class RuntimeCheck:
    name: str
    status: CheckStatus
    message: str


def is_ready(checks: list[RuntimeCheck]) -> bool:
    return all(check.status not in {"missing", "error"} for check in checks)


def _package_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _cached_model_path(model_name: str) -> Path | None:
    model_path = Path(model_name).expanduser()
    if model_path.is_dir():
        return model_path if _model_files_present(model_path) else None

    cache_root = Path(os.getenv("HF_HOME", Path.home() / ".cache" / "huggingface"))
    hub = Path(os.getenv("HF_HUB_CACHE", os.getenv("HUGGINGFACE_HUB_CACHE", cache_root / "hub")))
    model_cache = hub / f"models--{model_name.replace('/', '--')}"
    snapshots = model_cache / "snapshots"
    if not snapshots.is_dir():
        return None
    candidates = [path for path in snapshots.iterdir() if path.is_dir() and _model_files_present(path)]
    return max(candidates, key=lambda path: path.stat().st_mtime) if candidates else None


def _model_files_present(path: Path) -> bool:
    if not (path / "config.json").is_file():
        return False
    for name in ("model.safetensors", "pytorch_model.bin"):
        weight = path / name
        if weight.is_file() and weight.stat().st_size > 0:
            return True
    for name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
        manifest = path / name
        if manifest.is_file():
            try:
                shards = set(json.loads(manifest.read_text(encoding="utf-8"))["weight_map"].values())
                return bool(shards) and all(
                    (path / shard).is_file() and (path / shard).stat().st_size > 0 for shard in shards
                )
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                return False
    return False


def _check_ollama_context(settings: Settings) -> RuntimeCheck:
    """Compare LLM_CONTEXT_WINDOW (sent as num_ctx) with the model's own limit from /api/show (no inference)."""
    window = settings.llm_context_window
    try:
        response = requests.post(
            f"{settings.ollama_base_url}/api/show", json={"model": settings.ollama_model}, timeout=5
        )
        response.raise_for_status()
        info = response.json().get("model_info") or {}
    except (requests.RequestException, ValueError):
        return RuntimeCheck(
            "ollama_context", "not_checked", f"Could not read the model's context length (window {window})."
        )
    lengths = [int(value) for key, value in info.items() if key.endswith(".context_length") and isinstance(value, int)]
    if not lengths:
        return RuntimeCheck("ollama_context", "not_checked", f"The model reports no context length (window {window}).")
    if window > lengths[0]:
        return RuntimeCheck(
            "ollama_context",
            "error",
            f"LLM_CONTEXT_WINDOW={window} exceeds the model's context length {lengths[0]}.",
        )
    return RuntimeCheck(
        "ollama_context", "ok", f"Context window {window} is within the model's {lengths[0]} tokens (sent as num_ctx)."
    )


def _check_ollama(settings: Settings, probe_models: bool) -> list[RuntimeCheck]:
    try:
        response = requests.get(f"{settings.ollama_base_url}/api/tags", timeout=2)
    except requests.RequestException:
        return [
            RuntimeCheck("ollama", "missing", "Ollama is unreachable at the configured local endpoint."),
            RuntimeCheck("ollama_model", "not_checked", "Ollama service is unavailable."),
        ]
    if response.status_code != 200:
        return [
            RuntimeCheck("ollama", "error", f"Ollama returned HTTP {response.status_code}."),
            RuntimeCheck("ollama_model", "not_checked", "Model listing failed."),
        ]

    models = response.json().get("models", [])
    model_names = {str(item.get("name", item.get("model", ""))) for item in models}
    if settings.ollama_model not in model_names:
        return [
            RuntimeCheck("ollama", "ok", "Ollama service responded."),
            RuntimeCheck("ollama_model", "missing", f"Configured model '{settings.ollama_model}' is not installed."),
        ]

    checks = [
        RuntimeCheck("ollama", "ok", "Ollama service responded."),
        RuntimeCheck("ollama_model", "ok", f"Configured model '{settings.ollama_model}' is installed."),
        _check_ollama_context(settings),
    ]
    if probe_models:
        try:
            result = requests.post(
                f"{settings.ollama_base_url}/api/generate",
                json={
                    "model": settings.ollama_model,
                    "prompt": "Reply with the single word OK.",
                    "stream": False,
                    "options": {"temperature": 0, "num_predict": 8},
                },
                timeout=settings.ollama_timeout_seconds,
            )
            result.raise_for_status()
            generated = result.json().get("response")
            valid_output = isinstance(generated, str) and bool(generated.strip())
            status: CheckStatus = "ok" if valid_output else "error"
            message = (
                "Real generation probe returned output." if valid_output else "Generation probe returned no valid text."
            )
        except requests.RequestException:
            status, message = "error", "Ollama generation probe failed or timed out."
        checks.append(RuntimeCheck("ollama_inference", status, message))
    else:
        checks.append(RuntimeCheck("ollama_inference", "not_checked", "Use --probe-models to run generation."))
    return checks


def _check_qdrant(settings: Settings) -> list[RuntimeCheck]:
    base_url = settings.qdrant_url.rstrip("/")
    try:
        health = requests.get(f"{base_url}/healthz", timeout=2)
    except requests.RequestException:
        return [
            RuntimeCheck("qdrant", "missing", "Qdrant is unreachable at the configured endpoint."),
            RuntimeCheck("qdrant_collection", "not_checked", "Qdrant service is unavailable."),
        ]
    if health.status_code != 200:
        return [
            RuntimeCheck("qdrant", "error", f"Qdrant returned HTTP {health.status_code} on /healthz."),
            RuntimeCheck("qdrant_collection", "not_checked", "Qdrant health check failed."),
        ]

    encoded_collection = quote(settings.qdrant_collection, safe="")
    try:
        collection = requests.get(f"{base_url}/collections/{encoded_collection}", timeout=2)
    except requests.RequestException:
        return [
            RuntimeCheck("qdrant", "ok", "Qdrant service responded."),
            RuntimeCheck("qdrant_collection", "error", "Collection probe failed or timed out."),
        ]
    if collection.status_code == 404:
        return [
            RuntimeCheck("qdrant", "ok", "Qdrant service responded."),
            RuntimeCheck("qdrant_collection", "missing", f"Collection '{settings.qdrant_collection}' does not exist."),
        ]
    if collection.status_code != 200:
        return [
            RuntimeCheck("qdrant", "ok", "Qdrant service responded."),
            RuntimeCheck("qdrant_collection", "error", f"Collection probe returned HTTP {collection.status_code}."),
        ]

    vectors = collection.json().get("result", {}).get("config", {}).get("params", {}).get("vectors", {})
    if not isinstance(vectors, dict) or "size" not in vectors:
        return [
            RuntimeCheck("qdrant", "ok", "Qdrant service responded."),
            RuntimeCheck("qdrant_collection", "error", "The configured adapter requires an unnamed dense vector."),
        ]
    if int(vectors["size"]) != settings.embedding_dimension:
        return [
            RuntimeCheck("qdrant", "ok", "Qdrant service responded."),
            RuntimeCheck("qdrant_collection", "error", "Collection vector size does not match EMBEDDING_DIMENSION."),
        ]
    return [
        RuntimeCheck("qdrant", "ok", "Qdrant service responded."),
        RuntimeCheck("qdrant_collection", "ok", f"Collection '{settings.qdrant_collection}' is available."),
    ]


def _check_embedding(settings: Settings, probe_models: bool) -> RuntimeCheck:
    provider = settings.embedding_provider.strip().lower()
    if provider in {"lexical", "local"}:
        return RuntimeCheck("embedding_model", "not_checked", "Lexical mode does not use dense embeddings.")
    if provider == "http":
        return RuntimeCheck(
            "embedding_model",
            "not_checked",
            f"Hosted embeddings '{settings.embedding_http_fingerprint}' (declared dimension "
            f"{settings.embedding_dimension}); checked through the gateway.",
        )
    if provider != "sentence-transformers":
        return RuntimeCheck("embedding_model", "error", f"Unsupported embedding provider '{provider}'.")
    if not _package_available("sentence_transformers"):
        return RuntimeCheck("embedding_model", "missing", "Install sentence-transformers to use dense embeddings.")
    model_path = _cached_model_path(settings.embedding_model)
    if model_path is None:
        return RuntimeCheck(
            "embedding_model", "missing", "Embedding model is not fully cached; doctor will not download it."
        )
    if not probe_models:
        return RuntimeCheck(
            "embedding_model", "ok", "Embedding dependency and local model cache are present; inference not run."
        )

    try:
        from app.embeddings.sentence_transformer import SentenceTransformerEmbedding

        vector = SentenceTransformerEmbedding(
            str(model_path), settings.embedding_device, local_files_only=True
        ).embed_query("runtime doctor probe")
        if len(vector) != settings.embedding_dimension or not all(math.isfinite(value) for value in vector):
            return RuntimeCheck("embedding_model", "error", "Embedding inference returned invalid values or dimension.")
    except Exception as exc:  # noqa: BLE001 - model initialization errors must be reported as a probe result.
        return RuntimeCheck("embedding_model", "error", f"Embedding inference failed ({type(exc).__name__}).")
    return RuntimeCheck("embedding_model", "ok", f"Real embedding inference passed at dimension {len(vector)}.")


def _check_chunk_tokenizer(settings: Settings) -> RuntimeCheck:
    name = "chunk_tokenizer"
    if settings.chunk_unit != "tokens":
        return RuntimeCheck(name, "not_checked", "CHUNK_UNIT=chars: chunks are sized in characters, not tokens.")
    tokenizer = settings.chunk_tokenizer
    if tokenizer == "lexical":
        return RuntimeCheck(
            name, "not_checked", "Lexical counts approximate the embedding model's tokens; budgets are not exact."
        )
    if tokenizer == "tiktoken":
        if not _package_available("tiktoken"):
            return RuntimeCheck(
                name, "missing", "Install requirements-tokenization.txt to use CHUNK_TOKENIZER=tiktoken."
            )
        return RuntimeCheck(name, "ok", f"tiktoken {settings.chunk_token_encoding}; it may download its encoding once.")
    if not _package_available("transformers"):
        return RuntimeCheck(
            name, "missing", "Install requirements-rag.txt (transformers) for CHUNK_TOKENIZER=embedding."
        )
    if _cached_model_path(settings.embedding_model) is None:
        return RuntimeCheck(
            name, "missing", "The embedding model's tokenizer is not cached; doctor will not download it."
        )
    return RuntimeCheck(name, "ok", f"Chunks are counted with the cached {settings.embedding_model} tokenizer.")


def _check_reranker(settings: Settings, probe_models: bool) -> RuntimeCheck:
    provider = settings.reranker_provider.strip().lower()
    if provider in {"lexical", "local"}:
        return RuntimeCheck("reranker_model", "not_checked", "Lexical reranking does not load a model.")
    if provider == "http":
        return RuntimeCheck(
            "reranker_model",
            "not_checked",
            f"Hosted reranker '{settings.reranker_http_fingerprint}'; checked through the gateway.",
        )
    if provider not in {"cross-encoder", "cross_encoder"}:
        return RuntimeCheck("reranker_model", "error", f"Unsupported reranker provider '{provider}'.")
    if not _package_available("sentence_transformers"):
        return RuntimeCheck("reranker_model", "missing", "Install sentence-transformers to use the cross-encoder.")
    model_path = _cached_model_path(settings.reranker_model)
    if model_path is None:
        return RuntimeCheck(
            "reranker_model", "missing", "Reranker model is not fully cached; doctor will not download it."
        )
    if not probe_models:
        return RuntimeCheck(
            "reranker_model", "ok", "Reranker dependency and local model cache are present; inference not run."
        )

    try:
        from sentence_transformers import CrossEncoder

        scores = CrossEncoder(str(model_path), device=settings.embedding_device, local_files_only=True).predict(
            [["runtime doctor query", "runtime doctor evidence"]],
            show_progress_bar=False,
        )
        if len(scores) != 1 or not math.isfinite(float(scores[0])):
            return RuntimeCheck("reranker_model", "error", "Cross-encoder inference returned an invalid score.")
    except Exception as exc:  # noqa: BLE001 - model initialization errors must be reported as a probe result.
        return RuntimeCheck("reranker_model", "error", f"Cross-encoder inference failed ({type(exc).__name__}).")
    return RuntimeCheck("reranker_model", "ok", "Real cross-encoder inference passed.")


def _check_ocr(settings: Settings) -> RuntimeCheck:
    from app.ingestion.errors import OCRUnavailableError
    from app.ingestion.ocr.factory import create_ocr_provider

    provider_name = settings.ocr_provider.strip().lower()
    if provider_name in {"mock", "none"}:
        return RuntimeCheck(
            "pdf_ocr", "not_checked", f"OCR_PROVIDER={provider_name}: scanned PDF pages cannot be read."
        )
    if provider_name == "http":
        return RuntimeCheck(
            "pdf_ocr", "not_checked", f"Hosted OCR '{settings.ocr_http_fingerprint}'; checked through the gateway."
        )
    try:
        provider = create_ocr_provider(settings)
    except ValueError as exc:
        return RuntimeCheck("pdf_ocr", "error", str(exc))
    if provider_name == "paddle":
        if not _package_available("paddleocr"):
            return RuntimeCheck("pdf_ocr", "missing", "Install requirements-ocr-paddle.txt to use PaddleOCR.")
        return RuntimeCheck(
            "pdf_ocr", "ok", "PaddleOCR is installed; models are not loaded here and may download on first use."
        )
    if not (_package_available("pytesseract") and _package_available("PIL")):
        return RuntimeCheck("pdf_ocr", "missing", "Install requirements-ocr.txt (pytesseract, Pillow).")
    try:
        revision = provider.revision  # runs `tesseract --version` / `--list-langs`; no OCR inference
    except OCRUnavailableError as exc:
        return RuntimeCheck("pdf_ocr", "missing", str(exc))
    return RuntimeCheck("pdf_ocr", "ok", f"Tesseract ready ({revision}); recognition quality not measured here.")


def check_index_manifest(settings: Settings, embedding_provider: object = None) -> RuntimeCheck:
    """Read-only: can this configuration read the active index generation? (`None` = derive from settings.)"""
    from app.retrieval.index_manifest import (
        FROM_SETTINGS,
        IndexCompatibilityError,
        IndexManifest,
        build_manifest,
        manifest_notes,
        require_compatible,
    )
    from app.retrieval.index_schema import schema_version

    path = settings.metadata_db_path
    if not path.exists():
        return RuntimeCheck("index_manifest", "not_checked", "No index yet; it is created at the first start.")
    try:
        with closing(sqlite3.connect(f"file:{path.resolve().as_posix()}?mode=ro", uri=True)) as connection:
            version = schema_version(connection)
            if version == 1:
                return RuntimeCheck(
                    "index_manifest",
                    "error",
                    "Index schema v1: the service will not open it. Preview with `python -m scripts.migrate_index "
                    "migrate --dry-run`, then run `python -m scripts.migrate_index migrate` (keeps a backup copy).",
                )
            row = (
                connection.execute(
                    "SELECT generation, manifest_json, assumed FROM index_generations WHERE state = 'active'"
                ).fetchone()
                if version
                else None
            )
    except sqlite3.Error as exc:
        return RuntimeCheck("index_manifest", "error", f"Cannot read the index metadata: {exc}")
    if row is None:
        return RuntimeCheck("index_manifest", "not_checked", "No index generation yet; created at the first start.")
    actual = IndexManifest.from_dict(json.loads(row[1]))
    requested = build_manifest(settings, FROM_SETTINGS if embedding_provider is None else embedding_provider)
    try:
        require_compatible(actual, requested)
    except IndexCompatibilityError as exc:
        return RuntimeCheck("index_manifest", "error", str(exc))
    notes = manifest_notes(actual, requested)
    if row[2]:
        notes.append("the manifest was assumed from the settings when the existing index was first opened")
    detail = f" Notes: {'; '.join(notes)}." if notes else ""
    return RuntimeCheck(
        "index_manifest",
        "ok",
        f"Generation {row[0]} matches ({actual.embedding_fingerprint}, dimension {actual.vector_dimension}).{detail}",
    )


def _check_gateway(settings: Settings, probe_models: bool) -> list[RuntimeCheck]:
    """Hosted stages need the gateway URL, a token and each stage's declared model fingerprint.

    Nothing is sent unless `probe_models` is set; then only `GET /v1/health` (no data, no token in output).
    """
    from app.providers import outbound_stages

    stages = outbound_stages(settings)
    if not stages:
        return []
    required = {"GATEWAY_URL": settings.gateway_url, "GATEWAY_TOKEN": settings.gateway_token}
    fingerprints = {
        "llm": ("LLM_HTTP_FINGERPRINT", settings.llm_http_fingerprint),
        "embedding": ("EMBEDDING_HTTP_FINGERPRINT", settings.embedding_http_fingerprint),
        "reranker": ("RERANKER_HTTP_FINGERPRINT", settings.reranker_http_fingerprint),
        "ocr": ("OCR_HTTP_FINGERPRINT", settings.ocr_http_fingerprint),
    }
    required.update(dict(fingerprints[stage] for stage in stages))
    missing = [name for name, value in required.items() if not str(value or "").strip()]
    if missing:
        message = f"Hosted stages {', '.join(stages)} need: {', '.join(missing)} (no local fallback is used)."
        return [RuntimeCheck("gateway", "error", message)]
    if not probe_models:
        return [
            RuntimeCheck("gateway", "not_checked", f"Gateway configured for {', '.join(stages)}; use --probe-models.")
        ]
    try:
        response = requests.get(f"{settings.gateway_url}/v1/health", timeout=5)
    except requests.RequestException:
        return [RuntimeCheck("gateway", "missing", "The inference gateway is unreachable.")]
    if response.status_code != 200:
        return [RuntimeCheck("gateway", "error", f"The gateway health check returned HTTP {response.status_code}.")]
    return [RuntimeCheck("gateway", "ok", f"Gateway responded; stages {', '.join(stages)}.")]


def _check_llm_api(settings: Settings) -> RuntimeCheck:
    """Configuration only: nothing is sent to the provider, and the key never appears in the message."""
    required = {
        "LLM_API_BASE": settings.llm_api_base,
        "LLM_API_KEY": settings.llm_api_key,
        "LLM_API_MODEL": settings.llm_api_model,
    }
    missing = [name for name, value in required.items() if not str(value or "").strip()]
    if missing:
        return RuntimeCheck("llm_api", "error", f"The hosted generator needs: {', '.join(missing)}.")
    return RuntimeCheck(
        "llm_api",
        "not_checked",
        f"Questions and retrieved passages are sent to '{settings.llm_api_model}' at the configured API; "
        "the connection itself is not probed.",
    )


def _check_optional_packages(settings: Settings) -> list[RuntimeCheck]:
    """Features switched on by a setting whose package is optional. Nothing is sent anywhere."""
    checks = []
    if settings.agent_engine == "langgraph":
        found = importlib.util.find_spec("langgraph") is not None
        message = "The agent runs as a LangGraph graph." if found else "Install requirements-langgraph.txt."
        checks.append(RuntimeCheck("agent_engine", "ok" if found else "missing", message))
    if settings.langfuse_public_key:
        found = importlib.util.find_spec("langfuse") is not None
        message = (
            f"Traces and scores (no text) go to {settings.langfuse_base_url}; the connection is not probed."
            if found
            else "LANGFUSE_* keys are set but requirements-langfuse.txt is not installed."
        )
        checks.append(RuntimeCheck("langfuse", "not_checked" if found else "missing", message))
    return checks


def check_runtime(settings: Settings, *, probe_models: bool = False, include_index: bool = False) -> list[RuntimeCheck]:
    """`include_index` also reads (read-only) the index metadata named by the settings."""
    checks: list[RuntimeCheck] = []
    if settings.llm_provider.strip().lower() == "ollama":
        try:
            checks.extend(_check_ollama(settings, probe_models))
        except (ValueError, KeyError, TypeError, AttributeError):
            checks.append(RuntimeCheck("ollama", "error", "Ollama returned an invalid response payload."))
    elif settings.llm_provider.strip().lower() == "http":
        pass  # covered by the gateway check below
    elif settings.llm_provider.strip().lower() == "openai-compatible":
        checks.append(_check_llm_api(settings))
    elif settings.llm_provider.strip().lower() == "mock":
        checks.append(RuntimeCheck("ollama", "not_checked", "Mock LLM configured; this is not real generation."))
    else:
        checks.append(RuntimeCheck("ollama", "error", f"Unsupported local LLM provider '{settings.llm_provider}'."))

    checks.extend(_check_optional_packages(settings))
    checks.extend(_check_gateway(settings, probe_models))
    checks.append(_check_embedding(settings, probe_models))
    checks.append(_check_chunk_tokenizer(settings))
    vector_provider = settings.vector_store_provider.strip().lower()
    dense_provider = settings.embedding_provider.strip().lower() in {"sentence-transformers", "http"}
    dense_store = vector_provider in {"qdrant", "sqlite-dense", "dense-local"}
    if dense_provider != dense_store:
        checks.append(
            RuntimeCheck(
                "provider_compatibility", "error", "Dense embeddings and dense vector store must be selected together."
            )
        )
    if vector_provider == "qdrant":
        try:
            checks.extend(_check_qdrant(settings))
        except (ValueError, KeyError, TypeError, AttributeError):
            checks.append(RuntimeCheck("qdrant_collection", "error", "Qdrant returned an invalid response payload."))
    elif vector_provider in {"sqlite-dense", "dense-local"}:
        checks.append(RuntimeCheck("vector_store", "ok", "SQLite dense store is configured."))
    elif vector_provider in {"memory", "local"}:
        checks.append(RuntimeCheck("vector_store", "not_checked", "In-memory/local lexical store is configured."))
    else:
        checks.append(RuntimeCheck("vector_store", "error", f"Unsupported vector-store provider '{vector_provider}'."))

    checks.append(_check_reranker(settings, probe_models))
    checks.append(_check_ocr(settings))
    checks.extend(RuntimeCheck("production", "error", problem) for problem in production_problems(settings))
    if include_index:
        checks.append(check_index_manifest(settings))
    return checks
