from __future__ import annotations

from fastapi import APIRouter, Request, Response

from app.security.access import ADMIN

router = APIRouter(tags=["operations"])


@router.get("/metrics", dependencies=[ADMIN], include_in_schema=False)
def metrics(request: Request) -> Response:
    """Prometheus text format. The reverse proxy does not route this path; scrape it from inside the network."""
    body, content_type = request.app.state.metrics.exposition()
    return Response(body, media_type=content_type)
