from __future__ import annotations

from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool

from app.ingestion.errors import OCRUnavailableError
from app.security.access import ADMIN_INGEST

router = APIRouter(prefix="/image", tags=["image"])


@router.post("/ingest", dependencies=[ADMIN_INGEST])
async def ingest_image(request: Request, file: UploadFile = File(...)) -> dict:
    content = await file.read()
    try:
        result = await run_in_threadpool(
            request.app.state.rag_service.ingest_image, file.filename or "image.png", content
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except OCRUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return result.__dict__
