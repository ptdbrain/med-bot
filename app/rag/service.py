from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

from app.config import Settings, get_settings
from app.embeddings.base import EmbeddingProvider
from app.embeddings.factory import create_embedding_provider
from app.ingestion.audio_processor import (
    AudioProcessor,
    SpeechToTextProvider,
    TranscriptionResult,
    create_speech_to_text,
)
from app.ingestion.html_loader import HtmlLoader
from app.ingestion.image_processor import ImageProcessor, MockImageCaptioner
from app.ingestion.ocr.base import OCRProvider
from app.ingestion.ocr.cache import CachingOCRProvider
from app.ingestion.ocr.factory import create_ocr_provider, is_real_ocr
from app.ingestion.pdf_loader import PdfExtractionOptions, PdfLoader
from app.ingestion.pipeline import IngestionPipeline, IngestResult
from app.ingestion.tokenization import create_token_counter
from app.ingestion.uploads import raw_path, upload_extension
from app.ingestion.video_processor import VideoProcessor
from app.llm.base import LLMProvider
from app.llm.factory import create_llm
from app.observability import tracing
from app.rag.agentic_router import RuleBasedAgenticRouter
from app.rag.context_builder import GenerationContext, PackedContext, create_generation_counter
from app.rag.corrective_rag import CorrectiveRAG
from app.rag.hybrid_rag import HybridRAG
from app.rag.multi_query_rag import MultiQueryRAG
from app.rag.naive_rag import NaiveRAG, RagOutput
from app.rag.parent_child_rag import ParentChildRAG
from app.rag.rerank_rag import RerankRAG
from app.rag.support_verifier import create_support_verifier
from app.retrieval.active_store import ActiveBM25Store, ActiveVectorStore
from app.retrieval.factory import create_vector_store
from app.retrieval.index_manifest import build_manifest, generation_settings, require_compatible, store_embedding
from app.retrieval.metadata_store import SQLiteMetadataStore
from app.retrieval.publication import PublishResult
from app.retrieval.query_normalizer import normalize_query
from app.retrieval.query_transform import RuleBasedQueryTransformer
from app.retrieval.relevance import RelevancePolicy
from app.retrieval.reranker_factory import create_reranker
from app.retrieval.vector_store import VectorStore
from app.safety.medical_guardrails import MedicalGuardrails
from app.safety.pii_redaction import redact_pii
from app.schemas.document import Document, SearchResult
from app.utils.file_utils import (
    ALLOWED_AUDIO_EXTENSIONS,
    ALLOWED_IMAGE_EXTENSIONS,
    ALLOWED_VIDEO_EXTENSIONS,
    ensure_directory,
    validate_extension,
    validate_size,
)
from app.utils.hashing import short_hash

SUPPORTED_RAG_MODES = {
    "naive",
    "hybrid",
    "rerank",
    "parent_child",
    "multi_query",
    "corrective",
    "agentic",
}


@dataclass(frozen=True)
class ChatResult:
    answer: str
    sources: list[dict]
    retrieved_chunks: list[dict]
    mode_used: str
    safety_warning: str | None = None
    # Generator input: token count, budget, counter (exact or upper bound), omitted chunk IDs.
    context: dict | None = None
    # Answer gate: {status: valid|repaired|failed, errors, attempts, trace_id}.
    validation: dict | None = None
    # Stage timings, model calls, tokens and estimated cost (app/observability/tracing.py); no question text.
    trace: dict | None = None


def _score_answer(active: tracing.Trace, result: ChatResult) -> None:
    """What happened to this answer, for monitoring: numbers and status words only."""
    validation = result.validation or {}
    active.score("answered", bool(result.sources))
    active.score("safety_blocked", result.safety_warning is not None)
    if validation.get("status"):
        active.score("validation_status", str(validation["status"]))
    support = validation.get("support") or {}
    if support.get("total"):
        active.score("claim_support_rate", round(support["supported"] / support["total"], 4))


class RAGService:
    def __init__(
        self,
        settings: Settings | None = None,
        stt_provider: SpeechToTextProvider | None = None,
        llm: LLMProvider | None = None,
        embedding_provider: EmbeddingProvider | None = None,
        vector_store: VectorStore | None = None,
        ocr_provider: OCRProvider | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        # Called with every finished chat trace (metrics, a log line, an OpenTelemetry exporter); set by create_app.
        self.trace_listeners: list = []
        ensure_directory(self.settings.data_dir / "indexes")
        self.metadata_store = SQLiteMetadataStore(self.settings.metadata_db_path)
        self.embedding_provider = (
            embedding_provider if embedding_provider is not None else create_embedding_provider(self.settings)
        )
        # The index generation fixes the embedding; another model, even of the same dimension, cannot read it.
        requested = build_manifest(self.settings, store_embedding(self.settings, self.embedding_provider, vector_store))
        self.index_generation = self.metadata_store.ensure_generation(requested)
        require_compatible(self.index_generation.manifest, requested)
        if vector_store is None:
            vector_store = create_vector_store(
                generation_settings(self.settings, self.index_generation.number), self.embedding_provider
            )
        # With API keys, every read is limited to the request's documents (app/retrieval/access_scope.py).
        self.require_document_scope = self.settings.auth_mode == "api_key"
        self.vector_store = ActiveVectorStore(
            vector_store, self.metadata_store, self.index_generation.number, require_scope=self.require_document_scope
        )
        self.ocr_provider = ocr_provider if ocr_provider is not None else create_ocr_provider(self.settings)
        if is_real_ocr(self.ocr_provider) and self.settings.ocr_cache_enabled:
            self.ocr_provider = CachingOCRProvider(self.ocr_provider, self.settings.data_dir / "indexes" / "ocr_cache")
        pdf_loader = PdfLoader(
            # Mock OCR text must never stand in for the content of a scanned PDF page.
            self.ocr_provider if is_real_ocr(self.ocr_provider) else None,
            options=PdfExtractionOptions(
                dpi=self.settings.ocr_pdf_dpi,
                max_pages=self.settings.ocr_max_pages,
                max_pixels=self.settings.ocr_max_pixels,
                min_ocr_confidence=self.settings.ocr_min_confidence,
                layout=self.settings.pdf_layout,
            ),
        )
        self.pipeline = IngestionPipeline(self.settings, self.vector_store, self.metadata_store, pdf_loader=pdf_loader)
        self.recovery = self.pipeline.publisher.recover()
        self.guardrails = MedicalGuardrails()
        self.llm = llm if llm is not None else create_llm(self.settings)
        speech_provider = stt_provider or create_speech_to_text(self.settings)
        self.audio_processor = AudioProcessor(speech_provider)
        captioner = MockImageCaptioner() if self.settings.image_caption_provider == "mock" else None
        self.image_processor = ImageProcessor(self.ocr_provider, captioner)
        self.video_processor = VideoProcessor(speech_provider)
        self.bm25_store = ActiveBM25Store(self.metadata_store, require_scope=self.require_document_scope)
        # One relevance policy for every mode; thresholds per model from the calibration artifact (provisional).
        self.relevance_policy = RelevancePolicy.from_artifact(
            self.settings.relevance_calibration_path,
            reranker_model=self.settings.reranker_model if self.settings.reranker_provider != "lexical" else None,
            embedding=self.index_generation.manifest.embedding_fingerprint,
        )
        # The generator's own token budget (not the embedding tokenizer's); bounds every mode's context.
        self.generation_counter = create_generation_counter(self.settings.llm_token_counter, self.settings.llm_provider)
        self.generation_context = GenerationContext(
            self.generation_counter,
            context_window=self.settings.llm_context_window,
            output_reserve=self.settings.llm_output_reserve,
            safety_margin=self.settings.llm_context_safety_margin,
            verifier=create_support_verifier(self.settings, self.llm),
            support_policy=self.settings.answer_support_policy,
            sanitize_sources=self.settings.source_sanitizer,
        )
        self.naive_rag = NaiveRAG(
            self.vector_store,
            self.llm,
            self.guardrails,
            relevance=self.relevance_policy,
            context=self.generation_context,
        )
        self.hybrid_rag = HybridRAG(
            self.vector_store,
            self.bm25_store,
            self.llm,
            self.guardrails,
            dense_k=self.settings.hybrid_dense_k,
            sparse_k=self.settings.hybrid_sparse_k,
            rrf_k=self.settings.hybrid_rrf_k,
            dense_weight=self.settings.hybrid_dense_weight,
            sparse_weight=self.settings.hybrid_sparse_weight,
            relevance=self.relevance_policy,
            context=self.generation_context,
        )
        self.query_transformer = RuleBasedQueryTransformer()
        self.rerank_rag = RerankRAG(
            self.hybrid_rag,
            create_reranker(self.settings),
            self.llm,
            self.guardrails,
            candidate_k=self.settings.reranker_candidate_k,
            relevance=self.relevance_policy,
            diversity_lambda=self.settings.reranker_diversity_lambda,
            context=self.generation_context,
            candidate_policy=self.settings.reranker_candidate_policy,
        )
        self.parent_child_rag = ParentChildRAG(
            self.hybrid_rag,
            self.metadata_store,
            self.llm,
            self.guardrails,
            max_context_tokens=self.settings.parent_context_max_tokens,
            # Same unit as the chunk sizes (CHUNK_TOKEN_*); the generator budget is enforced later by the packer.
            token_counter=create_token_counter(
                self.settings.chunk_tokenizer,
                self.settings.chunk_token_encoding,
                model_name=self.settings.embedding_model,
            ),
            relevance=self.relevance_policy,
            context=self.generation_context,
        )
        self.multi_query_rag = MultiQueryRAG(
            self.hybrid_rag,
            self.query_transformer,
            self.llm,
            self.guardrails,
            relevance=self.relevance_policy,
            context=self.generation_context,
        )
        self.corrective_rag = CorrectiveRAG(
            self.hybrid_rag,
            self.query_transformer,
            self.llm,
            self.guardrails,
            relevance=self.relevance_policy,
            context=self.generation_context,
        )
        self.agentic_router = RuleBasedAgenticRouter()

    @property
    def indexed_chunk_count(self) -> int:
        return self.metadata_store.count_chunks()

    @property
    def vector_indexed_count(self) -> int | None:
        """Vectors in the active generation (retained revisions included); None when the store cannot say."""
        try:
            count = getattr(self.vector_store, "count", None)
        except (RuntimeError, OSError, ValueError):
            return None  # e.g. Qdrant unreachable: health must still answer
        return int(count) if count is not None else None

    def ingest_file(self, filename: str, content: bytes) -> IngestResult:
        return self.pipeline.ingest_file(filename, content)

    def ingest_image(self, filename: str, content: bytes) -> IngestResult:
        validate_size(content, self.settings.max_upload_bytes)
        validate_extension(filename, ALLOWED_IMAGE_EXTENSIONS)
        image_dir = ensure_directory(self.settings.data_dir / "raw" / "images")
        path = image_dir / Path(filename).name
        document = self.image_processor.load(path, content)
        return self.pipeline.ingest_document(document, content)

    def ingest_video(
        self,
        filename: str,
        content: bytes,
    ) -> tuple[IngestResult, TranscriptionResult]:
        validate_size(content, self.settings.max_upload_bytes)
        safe_name = Path(filename).name
        validate_extension(safe_name, ALLOWED_VIDEO_EXTENSIONS)
        video_dir = ensure_directory(self.settings.data_dir / "raw" / "video")
        path = video_dir / safe_name
        processed = self.video_processor.process(path, content)
        result = self.pipeline.ingest_document(processed.document, content)
        return result, processed.transcription

    def ingest_url(self, url: str, content: bytes) -> IngestResult:
        validate_size(content, self.settings.max_upload_bytes)
        filename = f"url-{short_hash(url)}.html"
        path = self.settings.data_dir / "raw" / "urls" / filename
        document = HtmlLoader().load(path, content)
        document.metadata["url"] = url
        return self.pipeline.ingest_document(document, content)

    def load_upload(self, kind: str, filename: str, content: bytes, progress=None) -> tuple[Document, dict | None]:
        """Extract an upload of `kind` (document, image, audio, video) without indexing it.

        Returns the document and, for audio/video, the transcription summary. Used by ingest jobs.
        """
        validate_size(content, self.settings.max_upload_bytes)
        upload_extension(kind, filename)
        path = raw_path(self.settings.data_dir, kind, filename)
        ensure_directory(path.parent)
        if kind == "document":
            return self.pipeline.load_file(filename, content, progress), None
        if kind == "image":
            return self.image_processor.load(path, content), None
        processor = self.audio_processor if kind == "audio" else self.video_processor
        processed = processor.process(path, content)
        transcription = processed.transcription
        return processed.document, {
            "text": transcription.text,
            "provider": transcription.provider,
            "language": transcription.language,
            "duration_seconds": transcription.duration_seconds,
        }

    def raw_source_path(self, document: dict) -> Path | None:
        """The active raw file of a document row, only when it lies inside `data/raw` (never an arbitrary path)."""
        root = (self.settings.data_dir / "raw").resolve()
        candidate = Path(document["source_path"])
        candidate = (candidate if candidate.is_absolute() else Path.cwd() / candidate).resolve()
        if candidate.is_relative_to(root) and ".revisions" not in candidate.relative_to(root).parts:
            return candidate if candidate.is_file() else None
        return None

    def list_documents(self) -> list[dict]:
        """Active documents the current request may read (all of them for an administrator)."""
        from app.retrieval import access_scope

        documents = self.metadata_store.list_documents()
        visible = access_scope.visible_revisions(self.metadata_store, required=self.require_document_scope)
        return documents if visible is None else [doc for doc in documents if doc["doc_id"] in visible]

    def delete_document(self, doc_id: str) -> bool:
        """Delete the document whose active revision is `doc_id` (tombstone, then garbage collection)."""
        with self.metadata_store.write_lock:
            document = self.metadata_store.get_document(doc_id)
            if document is None:
                return False
            deleted = self.pipeline.publisher.delete(doc_id)
            if deleted:
                self._delete_raw_source(document["source_path"])
            return deleted

    def rollback_document(self, target: str, to_revision: str | None = None) -> PublishResult:
        """Re-activate a retained revision of a document (`target`: its active doc_id or document_key)."""
        return self.pipeline.publisher.rollback(target, to_revision)

    def transcribe_audio(self, filename: str, content: bytes) -> TranscriptionResult:
        safe_name = self._validate_audio(filename, content)
        return self.audio_processor.transcribe(safe_name, content)

    def voice_chat(
        self,
        filename: str,
        content: bytes,
        rag_mode: str = "naive",
        top_k: int = 5,
    ) -> tuple[TranscriptionResult, ChatResult]:
        transcription = self.transcribe_audio(filename, content)
        chat_result = self.chat(transcription.text, rag_mode=rag_mode, top_k=top_k)
        return transcription, chat_result

    def ingest_audio(
        self,
        filename: str,
        content: bytes,
    ) -> tuple[IngestResult, TranscriptionResult]:
        safe_name = self._validate_audio(filename, content)
        audio_dir = ensure_directory(self.settings.data_dir / "raw" / "audio")
        path = audio_dir / safe_name
        processed = self.audio_processor.process(path, content)
        result = self.pipeline.ingest_document(processed.document, content)
        return result, processed.transcription

    def chat(self, question: str, rag_mode: str = "naive", top_k: int = 5, on_event=None) -> ChatResult:
        """`on_event` receives live progress (stage names and counts only) for a streaming response."""
        mode = rag_mode.strip().lower() or "naive"
        with (
            tracing.trace(
                "chat",
                listeners=self.trace_listeners,
                on_event=on_event,
                price_input_per_mtok=self.settings.llm_price_input_per_mtok,
                price_output_per_mtok=self.settings.llm_price_output_per_mtok,
                mode=mode if mode in SUPPORTED_RAG_MODES else "unsupported",
                top_k=top_k,
            ) as active,
            self.metadata_store.reader(),
        ):
            # One snapshot per request: dense, BM25 and parent expansion read the same revisions.
            result = self._chat(question, rag_mode, top_k)
            _score_answer(active, result)
        return replace(result, trace=active.summary())

    def _chat(self, question: str, rag_mode: str, top_k: int) -> ChatResult:
        # Precomposed Unicode for every mode: decomposed Vietnamese tokenizes differently in the embedding model.
        clean_question = normalize_query(redact_pii(question)).dense_text
        mode = rag_mode.strip().lower() or "naive"
        with tracing.span("guardrails"):
            safety = self.guardrails.check(clean_question)
        if not safety.allowed:
            return self._format_output(
                RagOutput(
                    safety.message or "",
                    [],
                    safety.safety_warning,
                ),
                mode,
            )
        if mode not in SUPPORTED_RAG_MODES:
            message = (
                f"RAG mode '{mode}' chưa được triển khai. "
                f"Hiện hệ thống hỗ trợ: {', '.join(sorted(SUPPORTED_RAG_MODES))}."
            )
            return ChatResult(
                answer=self.guardrails.with_disclaimer(message), sources=[], retrieved_chunks=[], mode_used=mode
            )
        selected_mode = self.agentic_router.choose_mode(clean_question) if mode == "agentic" else mode
        output = self._rag_for_mode(selected_mode).answer(
            clean_question,
            top_k=top_k,
        )
        return self._format_output(output, mode)

    def retrieve(self, query: str, top_k: int = 5, rag_mode: str = "naive") -> list[SearchResult]:
        with self.metadata_store.reader():
            return self._retrieve(query, top_k, rag_mode)

    def query_info(self, query: str, top_k: int = 5, rag_mode: str = "naive") -> dict:
        """How a query is searched: its dense and sparse forms, language, entities and candidate budget."""
        mode = rag_mode.strip().lower() or "naive"
        info = {**normalize_query(redact_pii(query)).to_dict(), "mode": mode}
        if mode != "naive":
            info.update(self.hybrid_rag.candidate_budget(top_k))
        if mode == "rerank":
            info["rerank_candidates"] = self.rerank_rag.rerank_budget(top_k)
        return info

    def retrieve_explained(self, query: str, top_k: int = 5, rag_mode: str = "naive") -> tuple[list, list]:
        """Results plus a relevance decision for every candidate considered (diagnostics for /retrieve)."""
        with self.metadata_store.reader():
            clean_query = normalize_query(redact_pii(query)).dense_text
            mode = rag_mode.strip().lower() or "naive"
            if mode == "rerank":
                return self.rerank_rag.retrieve_with_decisions(clean_query, top_k=top_k)
            results = self._retrieve(query, top_k, rag_mode)
            return results, self.relevance_policy.decisions(clean_query, results)

    def _retrieve(self, query: str, top_k: int, rag_mode: str) -> list[SearchResult]:
        clean_query = normalize_query(redact_pii(query)).dense_text
        mode = rag_mode.strip().lower() or "naive"
        if mode not in SUPPORTED_RAG_MODES:
            raise ValueError(
                f"RAG mode '{mode}' chưa được triển khai. "
                f"Hiện hệ thống hỗ trợ: {', '.join(sorted(SUPPORTED_RAG_MODES))}."
            )
        if mode == "agentic":
            mode = self.agentic_router.choose_mode(clean_query)
        if mode == "naive":
            return self.vector_store.search(clean_query, top_k=top_k)
        return self._rag_for_mode(mode).retrieve(clean_query, top_k=top_k)

    def _validate_audio(self, filename: str, content: bytes) -> str:
        validate_size(content, self.settings.max_upload_bytes)
        safe_name = Path(filename).name
        validate_extension(safe_name, ALLOWED_AUDIO_EXTENSIONS)
        return safe_name

    def _delete_raw_source(self, source_path: str) -> None:
        raw_root = (self.settings.data_dir / "raw").resolve()
        candidate = Path(source_path)
        if not candidate.is_absolute():
            candidate = (Path.cwd() / candidate).resolve()
        else:
            candidate = candidate.resolve()
        referenced = any(
            Path(document["source_path"]).resolve() == candidate for document in self.metadata_store.list_documents()
        )
        if not referenced and candidate.is_relative_to(raw_root) and candidate.is_file():
            candidate.unlink()

    @property
    def support_verifier(self):
        """The claim-support verifier every mode's answers go through (None = not verified)."""
        return self.generation_context.verifier

    @support_verifier.setter
    def support_verifier(self, verifier) -> None:
        self.generation_context.verifier = verifier

    def _format_output(self, output: RagOutput, mode: str) -> ChatResult:
        """`sources` = the cited sources under their packed IDs; `retrieved_chunks` = the whole packed context."""
        packed: PackedContext | None = getattr(output, "context", None)
        ids = output.source_ids or list(range(1, len(output.results) + 1))
        retrieved = output.retrieved if output.retrieved is not None else output.results
        return ChatResult(
            answer=output.answer,
            sources=[
                self._source_dict(result, index, packed) for result, index in zip(output.results, ids, strict=True)
            ],
            retrieved_chunks=[result.to_dict() for result in retrieved],
            mode_used=mode,
            safety_warning=output.safety_warning,
            context=packed.to_dict() if packed is not None else None,
            validation=output.validation,
        )

    def _source_dict(self, result: SearchResult, index: int = 0, packed: PackedContext | None = None) -> dict:
        """`source_id` is the citation number the generator saw ([1], [2], ...) — fixed after packing."""
        metadata = result.chunk.metadata
        entry = packed.source_map.get(str(index), {}) if packed is not None else {}
        return {
            "source_id": index,
            "revision_id": metadata.doc_id,
            "quote": entry.get("quote") or " ".join(result.chunk.text.split())[:300],
            "chunk_id": result.chunk.chunk_id,
            "title": metadata.title,
            "source_path": metadata.source_path,
            "source_type": metadata.source_type,
            "score": result.score,
            "page_number": metadata.page_number,
            "page_label": metadata.extra.get("page_label"),
            "section_title": metadata.section_title,
            "doc_id": metadata.doc_id,
        }

    def _rag_for_mode(self, mode: str):
        pipelines = {
            "naive": self.naive_rag,
            "hybrid": self.hybrid_rag,
            "rerank": self.rerank_rag,
            "parent_child": self.parent_child_rag,
            "multi_query": self.multi_query_rag,
            "corrective": self.corrective_rag,
        }
        return pipelines[mode]
