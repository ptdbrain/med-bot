from __future__ import annotations

from fastapi import APIRouter, Request, Response

from app.runtime.doctor import check_runtime, is_ready
from app.security.access import identify

router = APIRouter(tags=["health"])


def _is_admin(request: Request) -> bool:
    principal = identify(request)
    return principal is not None and principal.role == "admin"


@router.get("/health")
def health(request: Request) -> dict:
    """Liveness for everyone; index and provider details only for an administrator (or with auth off)."""
    if not _is_admin(request):
        return {"status": "ok"}
    service = request.app.state.rag_service
    return {
        "status": "ok",
        "service": "medtutor-rag-copilot",
        "chunks_indexed": service.indexed_chunk_count,
        # Includes vectors of revisions kept for rollback, so it can exceed chunks_indexed.
        "vectors_indexed": service.vector_indexed_count,
        "index_generation": service.index_generation.number,
        "index_embedding": service.index_generation.manifest.embedding_fingerprint,
        "llm_provider": service.settings.llm_provider,
        "embedding_provider": service.settings.embedding_provider,
        "vector_store_provider": service.settings.vector_store_provider,
        "reranker_provider": service.settings.reranker_provider,
    }


@router.get("/ready")
def readiness(request: Request, response: Response) -> dict:
    service = request.app.state.rag_service
    # Includes the active index generation (read-only): another process may activate an incompatible one.
    checks = check_runtime(service.settings, include_index=True)
    ready = is_ready(checks)
    response.status_code = 200 if ready else 503
    status = {"status": "ready" if ready else "not_ready"}
    if not _is_admin(request):  # check messages name providers, paths and models
        return status
    return {**status, "checks": [{"name": c.name, "status": c.status, "message": c.message} for c in checks]}
