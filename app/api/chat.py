from __future__ import annotations

import asyncio
import json
import logging

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from starlette.concurrency import run_in_threadpool

from app.api.scope import request_scope, scoped_call
from app.llm.base import LLMUnavailable
from app.rag.support_verifier import VerifierUnavailable
from app.retrieval.reranker import RerankerUnavailable
from app.schemas.chat import ChatRequest, ChatResponse
from app.schemas.retrieval import RetrievalResponse, RetrievedChunk
from app.security.access import USER_CHAT

router = APIRouter(tags=["chat"])
logger = logging.getLogger(__name__)

# A comment line keeps proxies and browsers from closing an idle stream while the model is slow.
KEEPALIVE_SECONDS = 15


def chat_outcome(result) -> str:
    """A bounded label for the metrics: what happened to the question, never what it said."""
    if result.safety_warning:
        return "safety"
    if (result.validation or {}).get("status") == "failed":
        return "failed"
    return "answered" if result.sources else "refused"


@router.post("/chat", response_model=ChatResponse, dependencies=[USER_CHAT])
def chat(payload: ChatRequest, request: Request) -> ChatResponse:
    try:
        result = scoped_call(
            request_scope(request),
            request.app.state.rag_service.chat,
            question=payload.question,
            rag_mode=payload.rag_mode,
            top_k=payload.top_k,
        )
    except (RerankerUnavailable, LLMUnavailable, VerifierUnavailable) as exc:
        # Never answer as if reranking or generation had succeeded, and never as "not in the documents".
        request.app.state.metrics.chat_outcome("unavailable")
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    request.app.state.metrics.chat_outcome(chat_outcome(result))
    return ChatResponse(**result.__dict__)


def _sse(kind: str, data: dict) -> str:
    return f"event: {kind}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@router.post("/chat/stream", dependencies=[USER_CHAT])
async def chat_stream(payload: ChatRequest, request: Request) -> StreamingResponse:
    """Server-sent events: `stage` (stage name, phase, counts) while answering, then exactly one `result` (the same
    body as /chat, after validation) or one `error` ({status, detail}). Answer text is never streamed unchecked."""
    service = request.app.state.rag_service
    metrics = request.app.state.metrics
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()
    scope = request_scope(request)

    def put(item) -> None:
        loop.call_soon_threadsafe(queue.put_nowait, item)

    def answer() -> None:
        try:
            result = scoped_call(
                scope,
                service.chat,
                question=payload.question,
                rag_mode=payload.rag_mode,
                top_k=payload.top_k,
                on_event=lambda event: put(("stage", event)),
            )
            metrics.chat_outcome(chat_outcome(result))
            put(("result", ChatResponse(**result.__dict__).model_dump(mode="json")))
        except (RerankerUnavailable, LLMUnavailable, VerifierUnavailable) as exc:
            metrics.chat_outcome("unavailable")
            put(("error", {"status": 503, "detail": str(exc)}))
        except Exception:
            logger.exception("streamed chat failed")
            put(("error", {"status": 500, "detail": "Lỗi máy chủ khi trả lời câu hỏi."}))
        finally:
            put(None)

    async def events():
        worker = asyncio.ensure_future(run_in_threadpool(answer))
        try:
            yield ": stream open\n\n"
            while True:
                try:
                    item = await asyncio.wait_for(queue.get(), timeout=KEEPALIVE_SECONDS)
                except TimeoutError:
                    yield ": keep-alive\n\n"
                    continue
                if item is None:
                    break
                yield _sse(*item)
        finally:
            await worker

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/retrieve", response_model=RetrievalResponse, dependencies=[USER_CHAT])
def retrieve(query: str, request: Request, top_k: int = 5, rag_mode: str = "naive") -> RetrievalResponse:
    service = request.app.state.rag_service
    try:
        results, decisions = scoped_call(
            request_scope(request), service.retrieve_explained, query, top_k=top_k, rag_mode=rag_mode
        )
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
