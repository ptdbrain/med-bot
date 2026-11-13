from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from app.config import Settings
from app.ingestion.chunker import TextChunker
from app.ingestion.contextualizer import ExtractiveSectionContext
from app.ingestion.docx_loader import DocxLoader
from app.ingestion.html_loader import HtmlLoader
from app.ingestion.identity import identify_document
from app.ingestion.partial import assess_partial
from app.ingestion.pdf_loader import PdfLoader
from app.ingestion.text_loader import TextLoader
from app.ingestion.token_chunker import TokenChunker
from app.ingestion.tokenization import create_token_counter
from app.retrieval.index_manifest import index_fingerprint
from app.retrieval.metadata_store import SQLiteMetadataStore
from app.retrieval.publication import IndexPublisher, PublishHooks
from app.retrieval.vector_store import VectorStore
from app.schemas.document import Chunk, Document, ParentSection
from app.utils.file_utils import ALLOWED_DOCUMENT_EXTENSIONS, validate_extension, validate_size


@dataclass(frozen=True)
class IngestResult:
    doc_id: str
    title: str
    chunks_added: int
    source_path: str
    source_type: str
    extraction: dict | None = None
    chunking: dict | None = None
    # Versioning (additive): `doc_id` is the revision ID; `document_key` names the logical document.
    revision_id: str | None = None
    document_key: str | None = None
    status: str = "published"
    previous_revision_id: str | None = None
    epoch: int | None = None
    # Partial extraction (failed pages, fewer usable pages than the replaced revision); see app/ingestion/partial.py.
    issues: list[dict] | None = None

    def report(self) -> dict:
        """The additive `report` of the ingest API (same shape as an ingest job's report)."""
        return {
            "status": self.status,
            "revision_id": self.revision_id,
            "previous_revision_id": self.previous_revision_id,
            "document_key": self.document_key,
            "chunks": self.chunks_added,
            "extraction": self.extraction,
            "chunking": self.chunking,
            "issues": list(self.issues or []),
        }


@dataclass(frozen=True)
class PreparedRevision:
    """A loaded, identified and chunked document that has not touched the index yet."""

    document: Document
    chunks: list[Chunk]
    parents: list[ParentSection] | None
    raw: bytes | None


def create_chunker(settings: Settings) -> TokenChunker | TextChunker:
    counter = create_token_counter(
        settings.chunk_tokenizer, settings.chunk_token_encoding, model_name=settings.embedding_model
    )
    if settings.chunk_unit == "tokens":
        return TokenChunker(
            counter,
            target_tokens=settings.chunk_token_target,
            overlap_tokens=settings.chunk_token_overlap,
            min_tokens=settings.chunk_token_min,
            max_tokens=settings.chunk_token_max,
        )
    return TextChunker(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        min_chunk_size=settings.chunk_min_size,
        max_tokens=settings.chunk_max_tokens,
        token_counter=counter,
    )


class IngestionPipeline:
    def __init__(
        self,
        settings: Settings,
        vector_store: VectorStore,
        metadata_store: SQLiteMetadataStore,
        chunker: TokenChunker | TextChunker | None = None,
        pdf_loader: PdfLoader | None = None,
        publisher: IndexPublisher | None = None,
    ) -> None:
        self.settings = settings
        self.vector_store = vector_store
        self.metadata_store = metadata_store
        self.chunker = chunker or create_chunker(settings)
        self.pdf_loader = pdf_loader or PdfLoader()
        self.publisher = publisher or IndexPublisher(
            metadata_store,
            vector_store,
            raw_root=settings.data_dir / "raw" / ".revisions",
            retention=settings.index_revision_retention,
            batch_size=settings.dense_write_batch_size,
        )

    def ingest_file(self, filename: str, content: bytes) -> IngestResult:
        return self.publish(self.prepare_file(filename, content))

    def ingest_document(self, document: Document, raw_content: bytes | None = None) -> IngestResult:
        return self.publish(self.prepare_document(document, raw_content))

    def prepare_file(self, filename: str, content: bytes) -> PreparedRevision:
        return self.prepare_document(self.load_file(filename, content), content)

    def load_file(self, filename: str, content: bytes, progress=None) -> Document:
        """Extract a document upload; `progress(done, total)` reports PDF pages."""
        validate_size(content, self.settings.max_upload_bytes)
        extension = validate_extension(filename, ALLOWED_DOCUMENT_EXTENSIONS)
        path = self.settings.data_dir / "raw" / Path(filename).name
        return self._load_document(path, content, extension, progress)

    def prepare_document(self, document: Document, raw_content: bytes | None = None) -> PreparedRevision:
        """Identify and chunk outside the writer lock; the revision ID depends on the chunker settings."""
        if raw_content is not None:
            document.metadata["raw_sha256"] = hashlib.sha256(raw_content).hexdigest()
        identify_document(document, index_fingerprint(self.chunker, self.settings))
        chunks, parents = self._chunk(document)
        return PreparedRevision(document, chunks, parents, raw_content)

    def partial_issues(self, document: Document) -> list[dict]:
        """Failed pages, or fewer usable pages than the active revision of the same source."""
        from app.ingestion.identity import source_key

        key = document.metadata.get("source_key") or source_key(
            document.source_path, document.source_type, document.metadata
        )
        active = self.metadata_store.active_revision(key)
        previous = self.metadata_store.get_document(active) if active else None
        return assess_partial(_summary(document.metadata), _summary(previous["metadata"]) if previous else None)

    def publish(self, prepared: PreparedRevision, hooks: PublishHooks | None = None) -> IngestResult:
        document = prepared.document
        issues = self.partial_issues(document)
        result = self.publisher.ingest(
            document, prepared.chunks, prepared.parents, raw_content=prepared.raw, hooks=hooks
        )
        return IngestResult(
            doc_id=document.doc_id,
            title=document.title,
            chunks_added=result.chunk_count,
            source_path=document.source_path,
            source_type=document.source_type,
            extraction=(document.metadata.get("extraction") or {}).get("summary"),
            chunking=document.metadata.get("chunking"),
            revision_id=result.revision_id,
            document_key=result.document_key,
            status=result.status,
            previous_revision_id=result.previous_revision_id,
            epoch=result.epoch,
            issues=issues,
        )

    def _load_document(self, path: Path, content: bytes, extension: str, progress=None) -> Document:
        if extension in {".txt", ".md"}:
            return TextLoader().load(path, content)
        if extension in {".html", ".htm"}:
            return HtmlLoader().load(path, content)
        if extension == ".pdf":
            return self.pdf_loader.load(path, content, progress=progress)
        if extension == ".docx":
            return DocxLoader().load(path, content)
        raise ValueError(f"Unsupported extension: {extension}")

    def _chunk(self, document: Document) -> tuple[list[Chunk], list[ParentSection] | None]:
        if not isinstance(self.chunker, TokenChunker):
            chunks = self.chunker.chunk(document)
            if not chunks:
                raise ValueError("Document contains no indexable text; previous revision was preserved.")
            if self.settings.contextual_indexing:
                ExtractiveSectionContext().enrich(document, chunks)
            return chunks, None

        result = self.chunker.chunk_document(document)
        if not result.chunks:
            raise ValueError("Document contains no indexable text; previous revision was preserved.")
        report = result.report
        if self.settings.contextual_indexing:
            ExtractiveSectionContext(counter=self.chunker.counter, max_indexed_tokens=self.chunker.max_tokens).enrich(
                document, result.chunks
            )
            report = self.chunker.assess(result.chunks, empty_dropped=result.empty_dropped)
        # Stored with the document (not copied into chunks) and returned by the ingest API.
        document.metadata["chunking"] = report.to_dict()
        return result.chunks, result.parents


def _summary(metadata: dict) -> dict | None:
    extraction = metadata.get("extraction")
    return extraction.get("summary") if isinstance(extraction, dict) else None
