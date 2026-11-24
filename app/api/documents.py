from __future__ import annotations

import mimetypes

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator

from app.api.scope import request_scope, scoped_call
from app.retrieval.access_scope import normalize_groups
from app.security.access import ADMIN, RAW_DOWNLOAD, USER

router = APIRouter(prefix="/documents", tags=["documents"])


@router.get("", dependencies=[USER])
def list_documents(request: Request) -> dict:
    documents = scoped_call(request_scope(request), request.app.state.rag_service.list_documents)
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
    scope = request_scope(request)
    document = service.metadata_store.get_document(doc_id) if scope is None or doc_id in scope else None
    path = service.raw_source_path(document) if document else None
    if path is None:
        raise HTTPException(status_code=404, detail="Không có tệp gốc cho tài liệu này.")
    media_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    # Inline so a cited PDF opens at `#page=N` in the browser.
    return FileResponse(path, media_type=media_type, filename=path.name, content_disposition_type="inline")


class AccessRequest(BaseModel):
    groups: list[str] = Field(default_factory=list, max_length=32)

    @field_validator("groups")
    @classmethod
    def valid_names(cls, value: list[str]) -> list[str]:
        return normalize_groups(value)


@router.put("/{doc_id}/access", dependencies=[ADMIN])
def set_access(doc_id: str, payload: AccessRequest, request: Request) -> dict:
    """Restrict a document to groups of keys (empty list: public). Applies to the document's later revisions too."""
    store = request.app.state.rag_service.metadata_store
    document = store.get_document(doc_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Không tìm thấy tài liệu.")
    store.set_document_groups(document["document_key"], payload.groups)
    return store.get_document(doc_id)
