"""The documents one request may read, from the principal the access dependency stored on the request."""

from __future__ import annotations

from app.retrieval.access_scope import document_scope


def request_scope(request) -> frozenset[str] | None:
    """None (every document) for an administrator or a service without keys; otherwise the visible revisions."""
    service = request.app.state.rag_service
    principal = getattr(request.state, "principal", None)
    if principal is not None and principal.role == "admin":
        return None
    if principal is None and not service.require_document_scope:
        return None
    groups = principal.groups if principal is not None else frozenset()
    return service.metadata_store.visible_revisions(groups)


def scoped_call(scope: frozenset[str] | None, function, *args, **kwargs):
    """Run `function` under `scope`; used inside worker threads, which do not inherit the request's context."""
    with document_scope(scope):
        return function(*args, **kwargs)
