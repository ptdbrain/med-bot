from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.agent.service import AgentService
from app.agent.session_store import AgentSessionStore
from app.api import agent, chat, documents, eval, health, image, ingest, ingest_jobs, upload, video, voice
from app.config import Settings, get_settings
from app.jobs.ingest_jobs import IngestJobStore, IngestWorker
from app.rag.service import RAGService
from app.utils.logging import configure_logging


@asynccontextmanager
async def lifespan(application: FastAPI):
    worker = application.state.ingest_worker
    if application.state.rag_service.settings.ingest_worker_enabled:
        worker.start()  # one worker thread: the index has a single writer process
    try:
        yield
    finally:
        worker.stop()
        application.state.agent_service.close()


def create_app(settings: Settings | None = None, rag_service: RAGService | None = None) -> FastAPI:
    """`rag_service` lets tests inject a service built with fake providers (it must use the same settings)."""
    configure_logging()
    settings = settings or get_settings()
    application = FastAPI(
        title=settings.project_name,
        description="Medical education RAG copilot with citations and safety guardrails.",
        version="0.1.0",
        lifespan=lifespan,
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.frontend_origins),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    application.state.rag_service = rag_service or RAGService(settings)
    application.state.ingest_jobs = IngestJobStore(settings.data_dir / "indexes" / "ingest_jobs.db")
    application.state.ingest_worker = IngestWorker(
        application.state.rag_service,
        application.state.ingest_jobs,
        jobs_dir=settings.data_dir / "jobs",
        lease_seconds=settings.ingest_job_lease_seconds,
    )
    application.state.agent_service = AgentService(
        application.state.rag_service,
        session_store=AgentSessionStore(
            settings.data_dir / "indexes" / "agent_sessions.db",
            retention_seconds=settings.agent_session_retention_seconds,
        ),
        external_ingestion_enabled=settings.agent_external_ingestion_enabled,
    )
    application.include_router(health.router)
    application.include_router(ingest_jobs.router)
    application.include_router(ingest.router)
    application.include_router(upload.router)
    application.include_router(documents.router)
    application.include_router(chat.router)
    application.include_router(agent.router)
    application.include_router(voice.router)
    application.include_router(video.router)
    application.include_router(image.router)
    application.include_router(eval.router)
    return application


app = create_app()
