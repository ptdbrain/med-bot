from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from app.llm.base import LLMUnavailable
from app.rag.support_verifier import VerifierUnavailable
from app.retrieval.reranker import RerankerUnavailable
from app.schemas.chat import ChatRequest, ChatResponse
from app.schemas.retrieval import RetrievalResponse, RetrievedChunk

router = APIRouter(tags=["chat"])


@router.post("/chat", response_model=ChatResponse)
def chat(payload: ChatRequest, request: Request) -> ChatResponse:
    try:
        result = request.app.state.rag_service.chat(
            question=payload.question,
            rag_mode=payload.rag_mode,
            top_k=payload.top_k,
        )
    except (RerankerUnavailable, LLMUnavailable, VerifierUnavailable) as exc:
        # Never answer as if reranking or generation had succeeded, and never as "not in the documents".
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return ChatResponse(**result.__dict__)


@router.get("/retrieve", response_model=RetrievalResponse)
def retrieve(query: str, request: Request, top_k: int = 5, rag_mode: str = "naive") -> RetrievalResponse:
    service = request.app.state.rag_service
    try:
        results, decisions = service.retrieve_explained(query, top_k=top_k, rag_mode=rag_mode)
    except RerankerUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    by_id = {decision.chunk_id: decision for decision in decisions}
    returned = {result.chunk.chunk_id for result in results}
    return RetrievalResponse(
        query=query,
        mode=rag_mode,
        results=[
            RetrievedChunk(
                chunk_id=result.chunk.chunk_id,
                text=result.chunk.text,
                score=result.score,
                metadata=result.chunk.metadata.to_dict(),
                signals=result.signals,
                relevance=by_id[result.chunk.chunk_id].to_dict() if result.chunk.chunk_id in by_id else None,
            )
            for result in results
        ],
        query_info=service.query_info(query, top_k=top_k, rag_mode=rag_mode),
        relevance={
            **service.relevance_policy.describe(),
            "rejected": [
                {"chunk_id": decision.chunk_id, **decision.to_dict()}
                for decision in decisions
                if not decision.accepted and decision.chunk_id not in returned
            ],
        },
    )
