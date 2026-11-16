from __future__ import annotations

import mimetypes

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse

from app.security.access import ADMIN, RAW_DOWNLOAD, USER

router = APIRouter(prefix="/documents", tags=["documents"])


@router.get("", dependencies=[USER])
def list_documents(request: Request) -> dict:
    documents = request.app.state.rag_service.list_documents()
    return {"documents": documents, "total": len(documents)}


@router.delete("/{doc_id}", dependencies=[ADMIN])
def delete_document(doc_id: str, request: Request) -> dict:
    deleted = request.app.state.rag_service.delete_document(doc_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Không tìm thấy tài liệu.")
    return {"doc_id": doc_id, "deleted": True}


@router.get("/{doc_id}/raw", dependencies=[RAW_DOWNLOAD])
def raw_document(doc_id: str, request: Request) -> FileResponse:
    """The active revision's original file, looked up by document ID (never by a client-supplied path)."""
    service = request.app.state.rag_service
    document = service.metadata_store.get_document(doc_id)
    path = service.raw_source_path(document) if document else None
    if path is None:
        raise HTTPException(status_code=404, detail="Không có tệp gốc cho tài liệu này.")
    media_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    # Inline so a cited PDF opens at `#page=N` in the browser.
    return FileResponse(path, media_type=media_type, filename=path.name, content_disposition_type="inline")
