"""What produced an index, and whether a configuration may read it.

Vectors from different embedding models are not comparable even when their dimension matches, so the embedding
fingerprint, dimension and schema must match exactly. Chunking and extraction settings may differ between
revisions (each revision records its own fingerprint); a difference is reported, not rejected.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

from app.config import Settings

SCHEMA_VERSION = "2"
LEXICAL_EMBEDDING = "lexical-bow-v1"
CONTEXT_PROVIDER = "extractive-section-v1"
REBUILD_HINT = (
    "Build a new index generation for this configuration with `python -m scripts.migrate_index rebuild`, "
    "then `python -m scripts.migrate_index activate <generation>`, or restore the previous settings."
)
FROM_SETTINGS = object()  # build_manifest: derive the embedding from settings instead of a provider object


class IndexCompatibilityError(ValueError):
    """The configured embedding, dimension or schema cannot read the active index generation."""


@dataclass(frozen=True)
class IndexManifest:
    schema_version: str
    embedding_fingerprint: str
    chunker_fingerprint: str
    extraction_fingerprint: str
    vector_dimension: int

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> IndexManifest:
        values = {field.name: data[field.name] for field in fields(cls)}
        return cls(**{**values, "vector_dimension": int(values["vector_dimension"])})


def require_compatible(actual: IndexManifest, requested: IndexManifest) -> None:
    if actual.schema_version != requested.schema_version:
        raise IndexCompatibilityError(
            f"Index schema {actual.schema_version} differs from the code's schema {requested.schema_version}; "
            "run `python -m scripts.migrate_index migrate`."
        )
    if actual.embedding_fingerprint != requested.embedding_fingerprint:
        raise IndexCompatibilityError(
            f"The index was embedded with '{actual.embedding_fingerprint}' but the configuration uses "
            f"'{requested.embedding_fingerprint}'. Vectors of different embedding models cannot be compared, "
            f"even with the same dimension. {REBUILD_HINT}"
        )
    if actual.vector_dimension != requested.vector_dimension:
        raise IndexCompatibilityError(
            f"The index vector dimension is {actual.vector_dimension} but the configuration expects "
            f"{requested.vector_dimension}. {REBUILD_HINT}"
        )


def manifest_notes(actual: IndexManifest, requested: IndexManifest) -> list[str]:
    notes = []
    if actual.chunker_fingerprint != requested.chunker_fingerprint:
        notes.append(
            f"chunking settings changed ({actual.chunker_fingerprint} -> {requested.chunker_fingerprint}); "
            "existing documents keep their chunks until they are re-ingested"
        )
    if actual.extraction_fingerprint != requested.extraction_fingerprint:
        notes.append(
            f"extraction settings changed ({actual.extraction_fingerprint} -> {requested.extraction_fingerprint}); "
            "existing documents keep their text until they are re-ingested"
        )
    return notes


def uses_embeddings(settings: Settings) -> bool:
    return settings.vector_store_provider.strip().lower() not in {"memory", "local"}


def embedding_fingerprint(settings: Settings, embedding_provider=FROM_SETTINGS) -> str:
    if embedding_provider is FROM_SETTINGS:
        if not uses_embeddings(settings) or settings.embedding_provider.strip().lower() in {"lexical", "local"}:
            return LEXICAL_EMBEDDING
        if settings.embedding_provider.strip().lower() == "http":
            return f"http:{settings.embedding_http_fingerprint}:normalized"
        return f"{settings.embedding_provider.strip().lower()}:{settings.embedding_model}:normalized"
    if embedding_provider is None:
        return LEXICAL_EMBEDDING
    fingerprint = getattr(embedding_provider, "fingerprint", None)
    if isinstance(fingerprint, str) and fingerprint:
        return fingerprint
    kind = type(embedding_provider)
    return f"{kind.__module__}.{kind.__qualname__}:{settings.embedding_model}"


def settings_chunker_fingerprint(settings: Settings) -> str:
    if settings.chunk_unit == "tokens":
        sizes = (
            f"{settings.chunk_token_target}/{settings.chunk_token_overlap}/"
            f"{settings.chunk_token_min}/{settings.chunk_token_max}"
        )
    else:
        sizes = f"{settings.chunk_size}/{settings.chunk_overlap}/{settings.chunk_min_size}/{settings.chunk_max_tokens}"
    context = CONTEXT_PROVIDER if settings.contextual_indexing else "none"
    return f"{settings.chunk_unit}:{settings.chunk_tokenizer}:{sizes}:context={context}"


def extraction_fingerprint(settings: Settings) -> str:
    languages = ",".join(settings.ocr_languages)
    ocr = settings.ocr_provider
    if ocr.strip().lower() == "http":
        ocr = f"http@{settings.ocr_http_fingerprint}"  # another hosted OCR model means new extraction output
    return (
        f"pdf_layout={settings.pdf_layout};ocr={ocr}:{languages};"
        f"dpi={settings.ocr_pdf_dpi};min_confidence={settings.ocr_min_confidence}"
    )


def build_manifest(settings: Settings, embedding_provider=FROM_SETTINGS) -> IndexManifest:
    """The manifest a configuration needs; `embedding_provider` is the embedding the vector store will use."""
    fingerprint = embedding_fingerprint(settings, embedding_provider)
    dimension = 0 if fingerprint == LEXICAL_EMBEDDING else settings.embedding_dimension
    return IndexManifest(
        SCHEMA_VERSION, fingerprint, settings_chunker_fingerprint(settings), extraction_fingerprint(settings), dimension
    )


def store_embedding(settings: Settings, embedding_provider, vector_store=None):
    """The embedding a vector store actually uses: the memory store is lexical whatever the settings say."""
    if vector_store is not None:
        return getattr(vector_store, "embedding_provider", None)
    return embedding_provider if uses_embeddings(settings) else None


def chunker_fingerprint(chunker) -> str:
    from app.ingestion.chunker import TextChunker
    from app.ingestion.token_chunker import CHUNKER_VERSION, TokenChunker

    if isinstance(chunker, TokenChunker):
        counter = chunker.counter
        name = getattr(counter, "name", type(counter).__name__)
        sizes = f"{chunker.target_tokens}/{chunker.overlap_tokens}/{chunker.min_tokens}/{chunker.max_tokens}"
        return f"tokens:{CHUNKER_VERSION}:{name}@{getattr(counter, 'revision', 'unknown')}:{sizes}"
    if isinstance(chunker, TextChunker):
        counter = chunker.token_counter
        name = getattr(counter, "name", type(counter).__name__)
        sizes = f"{chunker.chunk_size}/{chunker.chunk_overlap}/{chunker.min_chunk_size}/{chunker.max_tokens}"
        return f"chars:{sizes}:{name}"
    simple = sorted(
        (key, value) for key, value in vars(chunker).items() if isinstance(value, (bool, int, float, str, type(None)))
    )
    return f"{type(chunker).__qualname__}:{simple}"


def index_fingerprint(chunker, settings: Settings) -> str:
    """Everything besides the text that decides a revision's chunks and indexed text."""
    context = CONTEXT_PROVIDER if settings.contextual_indexing else "none"
    return f"{chunker_fingerprint(chunker)};context={context}"


def generation_settings(settings: Settings, generation: int) -> Settings:
    """Generation 1 keeps the configured collection and files; later generations get their own namespace."""
    if generation <= 1:
        return settings
    suffix = f"g{generation}"
    return replace(
        settings,
        qdrant_collection=f"{settings.qdrant_collection}__{suffix}",
        dense_index_path=_suffixed(settings.dense_index_path, suffix),
        index_path=_suffixed(settings.index_path, suffix),
    )


def _suffixed(path: Path, suffix: str) -> Path:
    return path.with_name(f"{path.stem}.{suffix}{path.suffix}")
