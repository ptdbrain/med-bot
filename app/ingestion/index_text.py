"""The exact text that is embedded and BM25-indexed for a chunk.

Token budgets are checked against this text, so the chunker, the contextualizer and the vector stores must all
build it here.
"""

from __future__ import annotations

from app.schemas.document import Chunk


def index_text(chunk: Chunk, *, context: str | None = None) -> str:
    metadata = chunk.metadata
    extra = metadata.extra
    # A prefix the chunker had to cut replaces the title/section pair; the body is never cut here.
    prefix = extra.get("index_prefix")
    head = (prefix,) if prefix is not None else (metadata.title, metadata.section_title)
    lead = str(extra.get("retrieval_context", "")) if context is None else context
    return "\n".join(value for value in (*head, lead, chunk.text) if value)
