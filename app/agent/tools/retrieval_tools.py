from __future__ import annotations

from app.agent.content import redact_value, unsafe_source_text
from app.agent.schemas import EvidenceMetadata, EvidenceSource, ToolResult
from app.agent.tools.base import AgentTool
from app.retrieval.relevance import filter_relevant_results


def source_from_result(result, limit: int) -> EvidenceSource | None:
    chunk = result.chunk
    metadata = chunk.metadata
    values = metadata.to_dict() if hasattr(metadata, "to_dict") else vars(metadata)
    values = {key: values.get(key) for key in EvidenceMetadata.model_fields if values.get(key) is not None}
    values = {key: str(value)[:256] if isinstance(value, str) else value for key, value in values.items()}
    text = redact_value(chunk.text).strip()
    if not text or unsafe_source_text(text):
        return None
    return EvidenceSource(
        chunk_id=chunk.chunk_id,
        text=text[:limit],
        score=result.score,
        metadata=EvidenceMetadata(**redact_value(values)),
        truncated=len(text) > limit,
    )


class RetrieveTool(AgentTool):
    name = "retrieve"

    def __init__(self, rag_service, max_results: int = 8):
        self.service = rag_service
        self.max_results = max_results

    def run(self, arguments, context):
        results = self.service.retrieve(
            arguments["query"], rag_mode=arguments["mode"], top_k=min(arguments["top_k"], self.max_results)
        )
        results = filter_relevant_results(arguments["query"], results, getattr(self.service, "relevance_policy", None))
        remaining = context.max_result_chars - 4000
        sources = []
        for result in results[: self.max_results]:
            if remaining <= 0:
                break
            source = source_from_result(result, min(remaining, 2000))
            if source is not None:
                sources.append(source)
                remaining -= len(source.text)
        return ToolResult(
            step_id=context.step_id,
            tool_name=self.name,
            ok=True,
            observation={"results": [source.model_dump() for source in sources]},
            source_ids=[source.chunk_id for source in sources],
        )


class SearchDocumentsTool(AgentTool):
    name = "search_documents"

    def __init__(self, rag_service):
        self.service = rag_service

    def run(self, arguments, context):
        query = arguments["query"].casefold()
        requested = set(arguments["doc_ids"])
        docs = [
            doc
            for doc in self.service.list_documents()
            if (not requested or doc["doc_id"] in requested)
            and (not query or query in str(doc.get("title", "")).casefold())
        ][:16]
        selected = {doc["doc_id"] for doc in docs}
        metadata_store = getattr(self.service, "metadata_store", None)
        chunks = metadata_store.list_chunks() if metadata_store is not None else []
        ids = [chunk.chunk_id for chunk in chunks if chunk.metadata.doc_id in selected][:32]
        rows = [
            {key: str(doc.get(key, ""))[:256] for key in ("doc_id", "title", "source_path", "source_type")}
            for doc in docs
        ]
        return ToolResult(
            step_id=context.step_id,
            tool_name=self.name,
            ok=True,
            observation=redact_value({"documents": rows, "chunk_ids": ids}),
            source_ids=[],
        )
