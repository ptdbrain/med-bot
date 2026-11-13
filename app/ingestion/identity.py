"""Document identity: a stable source key, and a revision ID derived from content and index settings.

`source_key` names the logical document (file path or URL) and never changes. `doc_id` is the revision ID:
the same source, raw bytes, text, extraction fingerprint and index fingerprint (chunker + context settings) always
give the same ID, and anything else gives a new one. Chunk and parent IDs derive from `doc_id`, so two revisions never
share a vector point.
"""

from pathlib import Path

from app.schemas.document import Document
from app.utils.hashing import short_hash, stable_hash


def source_key(source_path: str, source_type: str, metadata: dict) -> str:
    location = metadata.get("url")
    if location:
        identity = f"url:{location}"
    else:
        identity = f"file:{source_type}:{Path(source_path).resolve().as_posix()}"
    return stable_hash(identity)


def identify_document(document: Document, index_fingerprint: str = "") -> None:
    key = source_key(document.source_path, document.source_type, document.metadata)
    document.metadata["source_key"] = key
    revision_input = document.text
    extraction = document.metadata.get("extraction")
    fingerprint = extraction.get("fingerprint") if isinstance(extraction, dict) else None
    if fingerprint:
        # OCR output depends on engine/config; a new OCR configuration is a new revision.
        revision_input = f"{document.text}\x00ocr:{fingerprint}"
    content_revision = stable_hash(revision_input)
    document.metadata["content_revision"] = content_revision
    document.metadata["index_fingerprint"] = index_fingerprint
    # The raw file belongs to the revision: new bytes with the same extracted text are still a new revision.
    raw = str(document.metadata.get("raw_sha256", ""))
    revision = short_hash(f"{key}\x00{content_revision}\x00{index_fingerprint}\x00{raw}")
    document.doc_id = f"{document.source_type}-{revision}"
