"""Which documents the current request may read: a context variable set by the API for each request.

`None` means every document (an administrator, or a service without authentication). A frozenset holds the active
revision IDs the caller may read. When the service enforces authentication and no scope was set (a code path that
lost its context, such as a thread started without copying it), only public documents are visible: fail closed.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar

GROUP_NAME = re.compile(r"^[a-z0-9][a-z0-9._-]{0,47}$")

_UNSET = object()
_scope: ContextVar = ContextVar("medtutor_document_scope", default=_UNSET)


def normalize_groups(groups: Iterable[str]) -> list[str]:
    """Sorted unique group names; raises ValueError for a name outside [a-z0-9._-] (max 48 characters)."""
    names = sorted({str(name).strip().lower() for name in groups if str(name).strip()})
    invalid = [name for name in names if not GROUP_NAME.match(name)]
    if invalid:
        raise ValueError(f"invalid group name(s): {', '.join(invalid)} (use a-z, 0-9, '.', '_' or '-')")
    return names


@contextmanager
def document_scope(visible: frozenset[str] | None) -> Iterator[None]:
    token = _scope.set(visible)
    try:
        yield
    finally:
        _scope.reset(token)


def visible_revisions(metadata, *, required: bool) -> frozenset[str] | None:
    """The revision IDs the current request may read, or None for all of them."""
    value = _scope.get()
    if value is _UNSET:
        return metadata.visible_revisions(frozenset()) if required else None
    return value
