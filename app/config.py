from __future__ import annotations

import math
import os
import re
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    profile_name: str = "demo"
    project_name: str = "MedTutor Multimodal RAG Copilot"
    llm_provider: str = "mock"
    openai_api_key: str = field(default="", repr=False)
    # Provider "openai-compatible": any server speaking the OpenAI chat-completions format. The question and the
    # retrieved passages are sent to it; the key comes from the environment only and is never logged.
    llm_api_base: str = ""
    llm_api_key: str = field(default="", repr=False)
    llm_api_model: str = ""
    llm_api_response_format: str = "json_object"
    llm_api_timeout_seconds: int = 60
    # Estimated cost per million tokens for traces and metrics (0 = not priced, e.g. a local model).
    llm_price_input_per_mtok: float = 0.0
    llm_price_output_per_mtok: float = 0.0
    # Optional OpenTelemetry export of request traces (no question or answer text): an OTLP/HTTP endpoint such as
    # http://localhost:4318 (Phoenix, Langfuse, Jaeger, an OTel collector). Empty = off. Needs requirements-otel.txt.
    otel_endpoint: str = ""
    otel_service_name: str = "medtutor-api"
    # Langfuse (requirements-langfuse.txt): off unless both keys are set. Receives timings, model calls, tokens, cost and
    # quality scores; never question, source or answer text.
    langfuse_public_key: str = ""
    langfuse_secret_key: str = field(default="", repr=False)
    langfuse_base_url: str = "https://cloud.langfuse.com"
    langfuse_environment: str = "default"
    # Remove sentences that address the assistant from retrieved passages before generation (app/safety).
    source_sanitizer: bool = True
    # Hosted stages (provider "http") call the project's /v1 inference gateway; nothing is sent elsewhere.
    # Fingerprints are declared, never inferred from responses; the token comes from the environment only.
    gateway_url: str = ""
    gateway_token: str = field(default="", repr=False)
    llm_http_fingerprint: str = ""
    embedding_http_fingerprint: str = ""
    reranker_http_fingerprint: str = ""
    ocr_http_fingerprint: str = ""
    http_connect_timeout_seconds: float = 5.0
    http_read_timeout_seconds: float = 120.0
    http_deadline_seconds: float = 180.0
    http_max_retries: int = 2
    http_retry_after_cap_seconds: float = 10.0
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen3:4b-instruct-2507-q4_K_M"
    ollama_timeout_seconds: int = 180
    ollama_think: bool = False
    ollama_num_predict: int = 512
    embedding_provider: str = "lexical"
    embedding_model: str = "BAAI/bge-m3"
    embedding_device: str = "cpu"
    embedding_dimension: int = 1024
    embedding_batch_size: int = 8
    chunk_size: int = 900
    chunk_overlap: int = 120
    chunk_min_size: int = 180
    chunk_max_tokens: int | None = 256
    chunk_tokenizer: str = "lexical"
    chunk_token_encoding: str = "cl100k_base"
    # "tokens": TokenChunker (sizes below, counted on the indexed text); "chars": the old TextChunker (rollback).
    # Token sizes have their own names so CHUNK_SIZE=900 is never read as 900 tokens.
    chunk_unit: str = "tokens"
    chunk_token_target: int = 500
    chunk_token_overlap: int = 80
    chunk_token_min: int = 100
    chunk_token_max: int = 640
    # Tokens of one expanded parent: a window around the matched child (the request budget is LLM_CONTEXT_*).
    parent_context_max_tokens: int = 1024
    # Generator input budget = window - output reserve - margin - prompt overhead. LLM_TOKEN_COUNTER: auto (UTF-8
    # bytes, an upper bound, for real generators; lexical approximation for the mock), bytes, lexical,
    # tiktoken[:enc], hf:<generator tokenizer> (exact).
    llm_context_window: int = 8192
    llm_output_reserve: int = 1024
    llm_context_safety_margin: int = 128
    llm_token_counter: str = "auto"
    contextual_indexing: bool = False
    # Candidates per branch (spec 6.2); independent of top_k and of the reranker's candidate count.
    hybrid_dense_k: int = 40
    hybrid_sparse_k: int = 40
    hybrid_rrf_k: int = 60
    hybrid_dense_weight: float = 1.0
    hybrid_sparse_weight: float = 1.0
    reranker_provider: str = "lexical"
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    reranker_candidate_k: int = 20
    reranker_batch_size: int = 8
    reranker_diversity_lambda: float = 0.75
    # Cross-encoder pair budget (query + title + section + chunk); "none" = fail with HTTP 503 when the
    # cross-encoder cannot score, "lexical" = rerank lexically and mark `reranker_fallback`.
    reranker_max_tokens: int = 512
    reranker_fallback: str = "none"
    # What the reranker scores: "fused" = the first RERANKER_CANDIDATE_K fused results; "per_branch" = the best
    # RERANKER_CANDIDATE_K/2 of the dense and of the sparse branch (keeps cross-language dense hits in play).
    reranker_candidate_policy: str = "fused"
    # Claim support (Task 13): auto = LLM judge for real generators, extractive check for the mock; none = off.
    # strict = every claim (and the short answer) supported; lenient = none contradicted.
    support_verifier: str = "auto"
    answer_support_policy: str = "strict"
    support_verifier_timeout_seconds: int = 60
    support_max_claims: int = 8
    # Relevance thresholds per model; provisional until selected on the dev split.
    relevance_calibration_path: Path = Path("configs/relevance/provisional.json")
    vector_store_provider: str = "memory"
    # Vector upsert batch size for ingest and rebuilds (all stores), and the SQLite dense store's write batch.
    dense_write_batch_size: int = 64
    # Superseded revisions kept per document for rollback; older ones are garbage-collected.
    index_revision_retention: int = 1
    # Ingest jobs: one worker thread in the API process; a job's lease is renewed while it runs.
    ingest_worker_enabled: bool = True
    ingest_job_lease_seconds: int = 120
    sample_data_dir: Path = Path("data/sample")
    # Reuse OCR results of identical page images (data/indexes/ocr_cache) when a job is retried or resumed.
    ocr_cache_enabled: bool = True
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "medtutor_chunks"
    database_url: str = "sqlite:///data/indexes/metadata.db"
    use_mock_llm: bool = True
    use_local_embeddings: bool = True
    stt_provider: str = "mock"
    mock_stt_transcript: str = "Đây là transcript mẫu cho chế độ demo."
    stt_language: str | None = "vi"
    whisper_model_size: str = "small"
    whisper_device: str = "cpu"
    whisper_compute_type: str = "int8"
    max_upload_bytes: int = 15 * 1024 * 1024
    frontend_origins: tuple[str, ...] = ("http://localhost:3000",)
    data_dir: Path = Path("data")
    index_path: Path = Path("data/indexes/vector_store.json")
    dense_index_path: Path = Path("data/indexes/dense_vectors.db")
    metadata_db_path: Path = Path("data/indexes/metadata.db")
    # What drives the agent's plan: "native" (a loop) or "langgraph" (requirements-langgraph.txt).
    agent_engine: str = "native"
    # Model calls of one agent answer: the draft, a verdict per claim and at most one repair.
    agent_answer_timeout_seconds: float = 90.0
    agent_external_ingestion_enabled: bool = False
    agent_session_retention_seconds: int = 86400
    agent_confirmation_ttl_seconds: int = 300
    ocr_provider: str = "mock"
    ocr_languages: tuple[str, ...] = ("vi", "en")
    ocr_pdf_dpi: int = 250
    ocr_max_pages: int = 1000
    ocr_max_pixels: int = 25_000_000
    ocr_min_confidence: float = 0.6
    tesseract_cmd: str = ""
    image_caption_provider: str = "mock"
    # "blocks": reading order, header/footer removal, headings/lists/tables; "legacy": plain pypdf text.
    pdf_layout: str = "blocks"
    # Deployment hardening (app/security). `production` makes the service refuse unsafe configurations.
    deploy_env: str = "development"
    auth_mode: str = "off"
    api_keys_file: Path | None = None
    rate_limit_default_per_minute: int = 120
    rate_limit_chat_per_minute: int = 20
    rate_limit_ingest_per_minute: int = 10
    auth_failures_per_minute: int = 10
    raw_download_role: str = "user"
    allowed_hosts: tuple[str, ...] = ()
    log_format: str = "text"

    def __post_init__(self) -> None:
        if self.deploy_env not in {"development", "production"}:
            raise ValueError("deploy_env must be development or production")
        if self.auth_mode not in {"off", "api_key"}:
            raise ValueError("auth_mode must be off or api_key")
        if self.raw_download_role not in {"user", "admin"}:
            raise ValueError("raw_download_role must be user or admin")
        if self.log_format not in {"text", "json"}:
            raise ValueError("log_format must be text or json")
        if (
            min(
                self.rate_limit_default_per_minute,
                self.rate_limit_chat_per_minute,
                self.rate_limit_ingest_per_minute,
                self.auth_failures_per_minute,
            )
            < 0
        ):
            raise ValueError("rate limits must be >= 0 (0 disables a limit)")
        if self.chunk_max_tokens is not None and self.chunk_max_tokens <= 0:
            raise ValueError("chunk_max_tokens must be positive or None")
        if self.parent_context_max_tokens <= 0:
            raise ValueError("parent_context_max_tokens must be positive")
        if self.chunk_tokenizer not in {"lexical", "tiktoken", "embedding"}:
            raise ValueError("chunk_tokenizer must be lexical, tiktoken or embedding")
        if self.chunk_unit not in {"tokens", "chars"}:
            raise ValueError("chunk_unit must be tokens or chars")
        if not 0 < self.chunk_token_min <= self.chunk_token_target <= self.chunk_token_max:
            raise ValueError("chunk token sizes must satisfy 0 < min <= target <= max")
        if not 0 <= self.chunk_token_overlap < self.chunk_token_target:
            raise ValueError("chunk_token_overlap must be within [0, chunk_token_target)")
        if not 0 < self.ocr_pdf_dpi <= 1200:
            raise ValueError("ocr_pdf_dpi must be within (0, 1200]")
        if self.ocr_max_pages <= 0 or self.ocr_max_pixels <= 0:
            raise ValueError("ocr_max_pages and ocr_max_pixels must be positive")
        if not 0.0 <= self.ocr_min_confidence <= 1.0:
            raise ValueError("ocr_min_confidence must be within [0, 1]")
        if not self.ocr_languages:
            raise ValueError("ocr_languages must not be empty")
        if self.image_caption_provider not in {"mock", "none"}:
            raise ValueError("image_caption_provider must be mock or none")
        if self.pdf_layout not in {"blocks", "legacy"}:
            raise ValueError("pdf_layout must be blocks or legacy")
        if self.index_revision_retention < 0:
            raise ValueError("index_revision_retention must be >= 0")
        if self.dense_write_batch_size <= 0:
            raise ValueError("dense_write_batch_size must be positive")
        weights = (self.hybrid_dense_weight, self.hybrid_sparse_weight)
        if any(not math.isfinite(weight) or weight < 0 for weight in weights) or not any(w > 0 for w in weights):
            raise ValueError("hybrid weights must be finite, non-negative, and at least one must be positive")
        if self.llm_context_window - self.llm_output_reserve - self.llm_context_safety_margin < 256:
            raise ValueError("llm_context_window must leave at least 256 tokens after the output reserve and margin")
        if self.llm_output_reserve < self.ollama_num_predict:
            raise ValueError("llm_output_reserve must be at least ollama_num_predict")
        if self.llm_api_response_format not in {"json_object", "json_schema", "none"}:
            raise ValueError("llm_api_response_format must be json_object, json_schema or none")
        if self.llm_api_timeout_seconds <= 0:
            raise ValueError("llm_api_timeout_seconds must be positive")
        if min(self.llm_price_input_per_mtok, self.llm_price_output_per_mtok) < 0:
            raise ValueError("LLM prices must not be negative")
        if self.agent_engine not in {"native", "langgraph"}:
            raise ValueError("agent_engine must be native or langgraph")
        if self.agent_answer_timeout_seconds <= 0:
            raise ValueError("agent_answer_timeout_seconds must be positive")
        if bool(self.langfuse_public_key) != bool(self.langfuse_secret_key):
            raise ValueError("set both LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY, or neither")
        if not re.fullmatch(r"(?!langfuse)[a-z0-9_-]{1,40}", self.langfuse_environment):
            raise ValueError("langfuse_environment: lowercase letters, digits, - and _, not starting with 'langfuse'")
        if not 0 <= self.http_max_retries <= 2:
            raise ValueError("http_max_retries must be between 0 and 2")
        if min(self.http_connect_timeout_seconds, self.http_read_timeout_seconds, self.http_deadline_seconds) <= 0:
            raise ValueError("HTTP timeouts and the deadline must be positive")
        if self.support_verifier not in {"auto", "extractive", "llm", "none"}:
            raise ValueError("support_verifier must be auto, extractive, llm or none")
        if self.answer_support_policy not in {"strict", "lenient"}:
            raise ValueError("answer_support_policy must be strict or lenient")
        if self.support_verifier_timeout_seconds <= 0 or self.support_max_claims <= 0:
            raise ValueError("support_verifier_timeout_seconds and support_max_claims must be positive")
        if self.reranker_candidate_policy not in {"fused", "per_branch"}:
            raise ValueError("reranker_candidate_policy must be fused or per_branch")
        if self.reranker_fallback not in {"none", "lexical"}:
            raise ValueError("reranker_fallback must be none or lexical")
        if self.reranker_max_tokens < 64:
            raise ValueError("reranker_max_tokens must be at least 64")
        if self.hybrid_dense_k <= 0 or self.hybrid_sparse_k <= 0:
            raise ValueError("hybrid_dense_k and hybrid_sparse_k must be positive")
        if self.ingest_job_lease_seconds < 10:
            raise ValueError("ingest_job_lease_seconds must be at least 10")


_PROFILE_DEFAULTS: dict[str, dict[str, object]] = {
    "demo": {
        "llm_provider": "mock",
        "use_mock_llm": True,
        "embedding_provider": "lexical",
        "vector_store_provider": "memory",
        "reranker_provider": "lexical",
        "ocr_provider": "mock",
        "image_caption_provider": "mock",
    },
    # Every inference stage through the gateway; vectors in Qdrant (self-hosted next to the gateway).
    "cloud": {
        "llm_provider": "http",
        "use_mock_llm": False,
        "embedding_provider": "http",
        "vector_store_provider": "qdrant",
        "reranker_provider": "http",
        "ocr_provider": "http",
        "image_caption_provider": "none",
        "chunk_tokenizer": "lexical",
    },
    # Heavy stages (generation, reranking) through the gateway; extraction, embeddings and the index stay local.
    "hybrid": {
        "llm_provider": "http",
        "use_mock_llm": False,
        "embedding_provider": "sentence-transformers",
        "vector_store_provider": "qdrant",
        "reranker_provider": "http",
        "ocr_provider": "tesseract",
        "image_caption_provider": "none",
        "chunk_tokenizer": "embedding",
    },
    "local": {
        "llm_provider": "ollama",
        "use_mock_llm": False,
        "embedding_provider": "sentence-transformers",
        "vector_store_provider": "qdrant",
        "reranker_provider": "cross-encoder",
        "ocr_provider": "tesseract",
        "image_caption_provider": "none",
        "chunk_tokenizer": "embedding",
    },
}

_PROFILE_ENV_FIELDS = {
    "LLM_PROVIDER": "llm_provider",
    "OLLAMA_BASE_URL": "ollama_base_url",
    "OLLAMA_MODEL": "ollama_model",
    "OLLAMA_TIMEOUT_SECONDS": "ollama_timeout_seconds",
    "LLM_API_BASE": "llm_api_base",
    "LLM_API_MODEL": "llm_api_model",
    "LLM_API_RESPONSE_FORMAT": "llm_api_response_format",
    "LLM_API_TIMEOUT_SECONDS": "llm_api_timeout_seconds",
    "EMBEDDING_PROVIDER": "embedding_provider",
    "EMBEDDING_MODEL": "embedding_model",
    "EMBEDDING_DEVICE": "embedding_device",
    "EMBEDDING_DIMENSION": "embedding_dimension",
    "VECTOR_STORE_PROVIDER": "vector_store_provider",
    "QDRANT_URL": "qdrant_url",
    "QDRANT_COLLECTION": "qdrant_collection",
    "RERANKER_PROVIDER": "reranker_provider",
    "RERANKER_MODEL": "reranker_model",
    "USE_MOCK_LLM": "use_mock_llm",
    "DATA_DIR": "data_dir",
    "DENSE_INDEX_PATH": "dense_index_path",
    "OCR_PROVIDER": "ocr_provider",
    "OCR_LANGUAGES": "ocr_languages",
    "IMAGE_CAPTION_PROVIDER": "image_caption_provider",
    "PDF_LAYOUT": "pdf_layout",
    "CHUNK_UNIT": "chunk_unit",
    "CHUNK_TOKENIZER": "chunk_tokenizer",
    "SUPPORT_VERIFIER": "support_verifier",
    "SOURCE_SANITIZER": "source_sanitizer",
    "GATEWAY_URL": "gateway_url",
    "GATEWAY_TOKEN": "gateway_token",
    "LLM_HTTP_FINGERPRINT": "llm_http_fingerprint",
    "EMBEDDING_HTTP_FINGERPRINT": "embedding_http_fingerprint",
    "RERANKER_HTTP_FINGERPRINT": "reranker_http_fingerprint",
    "OCR_HTTP_FINGERPRINT": "ocr_http_fingerprint",
    "ANSWER_SUPPORT_POLICY": "answer_support_policy",
}


def _parse_profile_value(field_name: str, value: str) -> object:
    if field_name in {"data_dir", "dense_index_path"}:
        return Path(value)
    if field_name in {"use_mock_llm", "source_sanitizer"}:
        return value.strip().lower() in {"1", "true", "yes", "on"}
    if field_name == "embedding_dimension":
        return int(value)
    if field_name in {"ollama_timeout_seconds", "llm_api_timeout_seconds"}:
        return int(value)
    if field_name == "ocr_languages":
        return _split_csv(value)
    return value.rstrip("/") if field_name.endswith("_url") else value


def resolve_profile(name: str, overrides: dict[str, str] | None = None) -> Settings:
    profile = name.strip().lower()
    if profile not in _PROFILE_DEFAULTS:
        raise ValueError(f"Unknown profile '{name}'. Supported profiles: {', '.join(sorted(_PROFILE_DEFAULTS))}.")
    unknown = set(overrides or {}) - _PROFILE_ENV_FIELDS.keys()
    if unknown:
        raise ValueError(f"Unknown profile override keys: {', '.join(sorted(unknown))}.")

    values = dict(_PROFILE_DEFAULTS[profile])
    for source in (os.environ, overrides or {}):
        for env_name, field_name in _PROFILE_ENV_FIELDS.items():
            value = source.get(env_name)
            if value is not None and value.strip():
                values[field_name] = _parse_profile_value(field_name, value)

    if overrides and overrides.get("DATA_DIR"):
        root = Path(overrides["DATA_DIR"])
        values.update(
            index_path=root / "indexes" / "vector_store.json",
            metadata_db_path=root / "indexes" / "metadata.db",
        )
        if not overrides.get("DENSE_INDEX_PATH"):
            values["dense_index_path"] = root / "indexes" / "dense_vectors.db"
    return replace(_settings_from_environment(), profile_name=profile, **values)


SECRET_FIELDS = frozenset({"gateway_token", "openai_api_key", "llm_api_key"})


def redacted_settings(settings: Settings) -> dict:
    """Settings for reports and logs: secrets replaced by "***" (or "" when unset), paths as strings."""
    values = {}
    for key, value in asdict(settings).items():
        if key in SECRET_FIELDS:
            values[key] = "***" if value else ""
        else:
            values[key] = str(value) if isinstance(value, Path) else value
    return values


def _bool_env(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _split_csv(value: str) -> tuple[str, ...]:
    return tuple(item.strip() for item in value.split(",") if item.strip())


def _csv_env(name: str, default: tuple[str, ...]) -> tuple[str, ...]:
    value = os.getenv(name)
    if value is None:
        return default
    return _split_csv(value)


def get_settings() -> Settings:
    return resolve_profile(os.getenv("RAG_PROFILE", "demo"))


def _settings_from_environment() -> Settings:
    data_dir = Path(os.getenv("DATA_DIR", "data"))
    return Settings(
        llm_provider=os.getenv("LLM_PROVIDER", "mock"),
        openai_api_key=os.getenv("OPENAI_API_KEY", ""),
        llm_api_base=os.getenv("LLM_API_BASE", "").strip().rstrip("/"),
        llm_api_key=os.getenv("LLM_API_KEY", ""),
        llm_api_model=os.getenv("LLM_API_MODEL", "").strip(),
        llm_api_response_format=os.getenv("LLM_API_RESPONSE_FORMAT", "json_object").strip().lower(),
        llm_api_timeout_seconds=int(os.getenv("LLM_API_TIMEOUT_SECONDS", "60")),
        llm_price_input_per_mtok=float(os.getenv("LLM_PRICE_INPUT_PER_MTOK", "0")),
        llm_price_output_per_mtok=float(os.getenv("LLM_PRICE_OUTPUT_PER_MTOK", "0")),
        otel_endpoint=os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", "").strip().rstrip("/"),
        otel_service_name=os.getenv("OTEL_SERVICE_NAME", "medtutor-api").strip() or "medtutor-api",
        langfuse_public_key=os.getenv("LANGFUSE_PUBLIC_KEY", "").strip(),
        langfuse_secret_key=os.getenv("LANGFUSE_SECRET_KEY", "").strip(),
        langfuse_base_url=(os.getenv("LANGFUSE_BASE_URL", "").strip() or "https://cloud.langfuse.com").rstrip("/"),
        langfuse_environment=os.getenv("LANGFUSE_TRACING_ENVIRONMENT", "").strip() or "default",
        source_sanitizer=_bool_env("SOURCE_SANITIZER", True),
        ollama_base_url=os.getenv(
            "OLLAMA_BASE_URL",
            "http://localhost:11434",
        ).rstrip("/"),
        ollama_model=os.getenv(
            "OLLAMA_MODEL",
            "qwen3:4b-instruct-2507-q4_K_M",
        ),
        ollama_timeout_seconds=int(os.getenv("OLLAMA_TIMEOUT_SECONDS", "180")),
        ollama_think=_bool_env("OLLAMA_THINK", False),
        ollama_num_predict=int(os.getenv("OLLAMA_NUM_PREDICT", "512")),
        embedding_provider=os.getenv("EMBEDDING_PROVIDER", "lexical"),
        embedding_model=os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3"),
        embedding_device=os.getenv("EMBEDDING_DEVICE", "cpu"),
        embedding_dimension=int(os.getenv("EMBEDDING_DIMENSION", "1024")),
        embedding_batch_size=int(os.getenv("EMBEDDING_BATCH_SIZE", "8")),
        chunk_size=int(os.getenv("CHUNK_SIZE", "900")),
        chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "120")),
        chunk_min_size=int(os.getenv("CHUNK_MIN_SIZE", "180")),
        chunk_max_tokens=int(os.getenv("CHUNK_MAX_TOKENS", "256")),
        chunk_tokenizer=os.getenv("CHUNK_TOKENIZER", "lexical"),
        chunk_token_encoding=os.getenv("CHUNK_TOKEN_ENCODING", "cl100k_base"),
        chunk_unit=os.getenv("CHUNK_UNIT", "tokens"),
        chunk_token_target=int(os.getenv("CHUNK_TOKEN_TARGET", "500")),
        chunk_token_overlap=int(os.getenv("CHUNK_TOKEN_OVERLAP", "80")),
        chunk_token_min=int(os.getenv("CHUNK_TOKEN_MIN", "100")),
        chunk_token_max=int(os.getenv("CHUNK_TOKEN_MAX", "640")),
        parent_context_max_tokens=int(os.getenv("PARENT_CONTEXT_MAX_TOKENS", "1024")),
        llm_context_window=int(os.getenv("LLM_CONTEXT_WINDOW", "8192")),
        llm_output_reserve=int(os.getenv("LLM_OUTPUT_RESERVE", "1024")),
        llm_context_safety_margin=int(os.getenv("LLM_CONTEXT_SAFETY_MARGIN", "128")),
        llm_token_counter=os.getenv("LLM_TOKEN_COUNTER", "auto").strip(),
        contextual_indexing=_bool_env("CONTEXTUAL_INDEXING", False),
        hybrid_dense_k=int(os.getenv("HYBRID_DENSE_K", "40")),
        hybrid_sparse_k=int(os.getenv("HYBRID_SPARSE_K", "40")),
        hybrid_rrf_k=int(os.getenv("HYBRID_RRF_K", "60")),
        hybrid_dense_weight=float(os.getenv("HYBRID_DENSE_WEIGHT", "1.0")),
        hybrid_sparse_weight=float(os.getenv("HYBRID_SPARSE_WEIGHT", "1.0")),
        reranker_provider=os.getenv("RERANKER_PROVIDER", "lexical"),
        reranker_model=os.getenv(
            "RERANKER_MODEL",
            "BAAI/bge-reranker-v2-m3",
        ),
        reranker_candidate_k=int(os.getenv("RERANKER_CANDIDATE_K", "20")),
        reranker_batch_size=int(os.getenv("RERANKER_BATCH_SIZE", "8")),
        reranker_diversity_lambda=float(os.getenv("RERANKER_DIVERSITY_LAMBDA", "0.75")),
        reranker_max_tokens=int(os.getenv("RERANKER_MAX_TOKENS", "512")),
        reranker_fallback=os.getenv("RERANKER_FALLBACK", "none").strip().lower(),
        reranker_candidate_policy=os.getenv("RERANKER_CANDIDATE_POLICY", "fused").strip().lower(),
        gateway_url=os.getenv("GATEWAY_URL", "").strip().rstrip("/"),
        gateway_token=os.getenv("GATEWAY_TOKEN", ""),
        llm_http_fingerprint=os.getenv("LLM_HTTP_FINGERPRINT", "").strip(),
        embedding_http_fingerprint=os.getenv("EMBEDDING_HTTP_FINGERPRINT", "").strip(),
        reranker_http_fingerprint=os.getenv("RERANKER_HTTP_FINGERPRINT", "").strip(),
        ocr_http_fingerprint=os.getenv("OCR_HTTP_FINGERPRINT", "").strip(),
        http_connect_timeout_seconds=float(os.getenv("HTTP_CONNECT_TIMEOUT_SECONDS", "5")),
        http_read_timeout_seconds=float(os.getenv("HTTP_READ_TIMEOUT_SECONDS", "120")),
        http_deadline_seconds=float(os.getenv("HTTP_DEADLINE_SECONDS", "180")),
        http_max_retries=int(os.getenv("HTTP_MAX_RETRIES", "2")),
        http_retry_after_cap_seconds=float(os.getenv("HTTP_RETRY_AFTER_CAP_SECONDS", "10")),
        support_verifier=os.getenv("SUPPORT_VERIFIER", "auto").strip().lower(),
        answer_support_policy=os.getenv("ANSWER_SUPPORT_POLICY", "strict").strip().lower(),
        support_verifier_timeout_seconds=int(os.getenv("SUPPORT_VERIFIER_TIMEOUT_SECONDS", "60")),
        support_max_claims=int(os.getenv("SUPPORT_MAX_CLAIMS", "8")),
        relevance_calibration_path=Path(os.getenv("RELEVANCE_CALIBRATION", "configs/relevance/provisional.json")),
        vector_store_provider=os.getenv("VECTOR_STORE_PROVIDER", "memory"),
        dense_write_batch_size=int(os.getenv("DENSE_WRITE_BATCH_SIZE", "64")),
        index_revision_retention=int(os.getenv("INDEX_REVISION_RETENTION", "1")),
        ingest_worker_enabled=_bool_env("INGEST_WORKER_ENABLED", True),
        ingest_job_lease_seconds=int(os.getenv("INGEST_JOB_LEASE_SECONDS", "120")),
        sample_data_dir=Path(os.getenv("SAMPLE_DATA_DIR", "data/sample")),
        ocr_cache_enabled=_bool_env("OCR_CACHE_ENABLED", True),
        qdrant_url=os.getenv("QDRANT_URL", "http://localhost:6333"),
        qdrant_collection=os.getenv("QDRANT_COLLECTION", "medtutor_chunks"),
        database_url=os.getenv("DATABASE_URL", "sqlite:///data/indexes/metadata.db"),
        use_mock_llm=_bool_env("USE_MOCK_LLM", True),
        use_local_embeddings=_bool_env("USE_LOCAL_EMBEDDINGS", True),
        stt_provider=os.getenv("STT_PROVIDER", "mock"),
        mock_stt_transcript=os.getenv(
            "MOCK_STT_TRANSCRIPT",
            "Đây là transcript mẫu cho chế độ demo.",
        ),
        stt_language=os.getenv("STT_LANGUAGE", "vi") or None,
        whisper_model_size=os.getenv("WHISPER_MODEL_SIZE", "small"),
        whisper_device=os.getenv("WHISPER_DEVICE", "cpu"),
        whisper_compute_type=os.getenv("WHISPER_COMPUTE_TYPE", "int8"),
        max_upload_bytes=int(os.getenv("MAX_UPLOAD_BYTES", str(15 * 1024 * 1024))),
        frontend_origins=_csv_env(
            "FRONTEND_ORIGINS",
            ("http://localhost:3000",),
        ),
        data_dir=data_dir,
        index_path=data_dir / "indexes" / "vector_store.json",
        dense_index_path=Path(
            os.getenv(
                "DENSE_INDEX_PATH",
                str(data_dir / "indexes" / "dense_vectors.db"),
            )
        ),
        metadata_db_path=data_dir / "indexes" / "metadata.db",
        agent_engine=os.getenv("AGENT_ENGINE", "native").strip().lower() or "native",
        agent_answer_timeout_seconds=float(os.getenv("AGENT_ANSWER_TIMEOUT_SECONDS", "90")),
        agent_external_ingestion_enabled=_bool_env("AGENT_EXTERNAL_INGESTION_ENABLED", False),
        agent_session_retention_seconds=int(os.getenv("AGENT_SESSION_RETENTION_SECONDS", "86400")),
        agent_confirmation_ttl_seconds=int(os.getenv("AGENT_CONFIRMATION_TTL_SECONDS", "300")),
        ocr_provider=os.getenv("OCR_PROVIDER", "mock"),
        ocr_languages=_csv_env("OCR_LANGUAGES", ("vi", "en")),
        ocr_pdf_dpi=int(os.getenv("OCR_PDF_DPI", "250")),
        ocr_max_pages=int(os.getenv("OCR_MAX_PAGES", "1000")),
        ocr_max_pixels=int(os.getenv("OCR_MAX_PIXELS", "25000000")),
        ocr_min_confidence=float(os.getenv("OCR_MIN_CONFIDENCE", "0.6")),
        tesseract_cmd=os.getenv("TESSERACT_CMD", ""),
        image_caption_provider=os.getenv("IMAGE_CAPTION_PROVIDER", "mock"),
        pdf_layout=os.getenv("PDF_LAYOUT", "blocks"),
        deploy_env=os.getenv("DEPLOY_ENV", "development").strip().lower(),
        auth_mode=os.getenv("AUTH_MODE", "off").strip().lower(),
        api_keys_file=Path(os.environ["API_KEYS_FILE"]) if os.getenv("API_KEYS_FILE") else None,
        rate_limit_default_per_minute=int(os.getenv("RATE_LIMIT_DEFAULT_PER_MINUTE", "120")),
        rate_limit_chat_per_minute=int(os.getenv("RATE_LIMIT_CHAT_PER_MINUTE", "20")),
        rate_limit_ingest_per_minute=int(os.getenv("RATE_LIMIT_INGEST_PER_MINUTE", "10")),
        auth_failures_per_minute=int(os.getenv("AUTH_FAILURES_PER_MINUTE", "10")),
        raw_download_role=os.getenv("RAW_DOWNLOAD_ROLE", "user").strip().lower(),
        allowed_hosts=_csv_env("ALLOWED_HOSTS", ()),
        log_format=os.getenv("LOG_FORMAT", "text").strip().lower(),
    )
