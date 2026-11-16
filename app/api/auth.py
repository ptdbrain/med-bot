from __future__ import annotations

from fastapi import APIRouter, Request

from app.security.access import USER

router = APIRouter(prefix="/auth", tags=["auth"])


@router.get("/me", dependencies=[USER])
def me(request: Request) -> dict:
    """Who the key belongs to and what the web app may offer: used to hide admin pages and original-file links."""
    settings = request.app.state.settings
    principal = request.state.principal
    return {
        "key_id": principal.key_id,
        "role": principal.role,
        "auth": settings.auth_mode,
        "can_download_original": principal.role == "admin" or settings.raw_download_role == "user",
    }
