"""Opt-in extractive section context; original source chunks stay unchanged."""

import re
from typing import Protocol

from app.ingestion.index_text import index_text
from app.ingestion.section_text import merge_section_chunks
from app.schemas.document import Chunk, Document


class ContextProvider(Protocol):
    def enrich(self, document: Document, chunks: list[Chunk]) -> None: ...


class ExtractiveSectionContext:
    """First two section sentences, not an LLM summary or late chunking.

    With a token counter and `max_indexed_tokens`, the lead is cut at token offsets so the indexed text
    (title, section, lead, chunk) stays within the chunker's hard maximum.
    """

    def __init__(self, max_chars: int = 320, counter=None, max_indexed_tokens: int | None = None) -> None:
        self.max_chars = max_chars
        self.counter = counter
        self.max_indexed_tokens = max_indexed_tokens

    def enrich(self, document: Document, chunks: list[Chunk]) -> None:
        sections: dict[str, list[Chunk]] = {}
        for chunk in chunks:
            sections.setdefault(chunk.metadata.parent_id or chunk.chunk_id, []).append(chunk)
        for section in sections.values():
            text = merge_section_chunks(section)
            heading = section[0].metadata.section_title
            if heading and text.startswith(heading):
                text = text[len(heading) :].lstrip()
            sentences = re.split(r"(?<=[.!?])\s+", text.strip(), maxsplit=2)
            lead = " ".join(sentences[:2])[: self.max_chars].strip()
            for chunk in section:
                chunk.metadata.extra["retrieval_context"] = self._fit(chunk, lead)
                chunk.metadata.extra["context_provider"] = "extractive-section-v1"

    def _fit(self, chunk: Chunk, lead: str) -> str:
        if self.counter is None or self.max_indexed_tokens is None:
            return lead
        special = int(getattr(self.counter, "special_tokens", 0))

        def indexed(context: str) -> int:
            return self.counter.count(index_text(chunk, context=context)) + special

        fitted = lead
        if indexed(lead) > self.max_indexed_tokens:
            offsets = self.counter.offsets(lead)
            keep = max(0, self.max_indexed_tokens - indexed(""))
            fitted = lead[: offsets[keep - 1][1]].rstrip() if keep else ""
            while fitted and indexed(fitted) > self.max_indexed_tokens:
                keep -= 1
                fitted = lead[: offsets[keep - 1][1]].rstrip() if keep else ""
            chunk.metadata.extra["retrieval_context_truncated"] = True
        chunk.metadata.extra["indexed_token_count"] = indexed(fitted)
        return fitted
