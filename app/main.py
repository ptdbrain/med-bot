from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware

from app.agent.service import AgentService
from app.agent.session_store import AgentSessionStore
from app.api import (
    agent,
    auth,
    chat,
    documents,
    eval,
    health,
    image,
    ingest,
    ingest_jobs,
    metrics,
    upload,
    video,
    voice,
)
from app.config import Settings, get_settings
from app.jobs.ingest_jobs import IngestJobStore, IngestWorker
from app.observability.metrics import Metrics
from app.observability.middleware import ObservabilityMiddleware
from app.rag.service import RAGService
from app.security.access import new_limiters
from app.security.api_keys import ApiKeyStore
from app.security.middleware import SecurityHeadersMiddleware
from app.security.production import assert_production_ready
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


def _register_trace_listeners(rag_service: RAGService, metrics: Metrics, settings: Settings) -> None:
    """Every finished trace (chat, agent) feeds this app's metrics, one JSON log line and, when configured,
    OpenTelemetry and Langfuse."""
    from app.observability.langfuse_export import create_langfuse_listener
    from app.observability.otel import create_otel_listener
    from app.observability.tracing import log_trace

    listeners = [metrics.observe_trace, log_trace]
    for exporter in (create_otel_listener(settings), create_langfuse_listener(settings)):
        if exporter is not None:
            listeners.append(exporter)
    rag_service.trace_listeners.extend(listeners)


def create_app(settings: Settings | None = None, rag_service: RAGService | None = None) -> FastAPI:
    """`rag_service` lets tests inject a service built with fake providers (it must use the same settings)."""
    settings = settings or get_settings()
    assert_production_ready(settings)  # before anything is opened: an unsafe production service never starts
    configure_logging(settings.log_format)
    production = settings.deploy_env == "production"
    application = FastAPI(
        title=settings.project_name,
        description="Medical education RAG copilot with citations and safety guardrails.",
        version="0.1.0",
        lifespan=lifespan,
        docs_url=None if production else "/docs",
        redoc_url=None if production else "/redoc",
        openapi_url=None if production else "/openapi.json",
    )
    if production:
        # Bearer tokens, not cookies: no credentialed cross-origin requests, and only what the web app sends.
        application.add_middleware(
            CORSMiddleware,
            allow_origins=list(settings.frontend_origins),
            allow_credentials=False,
            allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
            allow_headers=["Authorization", "Content-Type", "Idempotency-Key", "X-Request-ID"],
        )
    else:
        application.add_middleware(
            CORSMiddleware,
            allow_origins=list(settings.frontend_origins),
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )
    application.state.metrics = Metrics()
    application.add_middleware(ObservabilityMiddleware, metrics=application.state.metrics)
    application.add_middleware(SecurityHeadersMiddleware)
    if settings.allowed_hosts:
        application.add_middleware(TrustedHostMiddleware, allowed_hosts=list(settings.allowed_hosts))
    application.state.settings = settings
    application.state.api_keys = ApiKeyStore(settings.api_keys_file) if settings.api_keys_file else None
    application.state.limiter, application.state.failure_limiter = new_limiters()
    application.state.rag_service = rag_service or RAGService(settings)
    _register_trace_listeners(application.state.rag_service, application.state.metrics, settings)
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
    application.state.metrics.bind(application.state.ingest_jobs, application.state.rag_service)
    application.include_router(health.router)
    application.include_router(auth.router)
    application.include_router(metrics.router)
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
