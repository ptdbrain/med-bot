# Production backend image: runs as an unprivileged user and contains only what the service needs
# (no tests, docs, web sources or local data). Build from the repository root:
#   docker build -f deploy/backend.Dockerfile -t medtutor-backend .
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/home/app/.cache/huggingface

WORKDIR /app

ARG INSTALL_RAG=true
ARG INSTALL_OCR=true
ARG INSTALL_AUDIO=false
# OpenTelemetry export of request traces (OTEL_EXPORTER_OTLP_ENDPOINT); off by default.
ARG INSTALL_OTEL=false
ARG INSTALL_LANGGRAPH=false
ARG INSTALL_LANGFUSE=false

COPY requirements-backend.txt requirements-rag.txt requirements-ocr.txt requirements-audio.txt requirements-otel.txt requirements-langgraph.txt requirements-langfuse.txt ./
RUN pip install -r requirements-backend.txt
RUN if [ "$INSTALL_RAG" = "true" ]; then pip install -r requirements-rag.txt; fi
RUN if [ "$INSTALL_AUDIO" = "true" ]; then pip install -r requirements-audio.txt; fi
RUN if [ "$INSTALL_OTEL" = "true" ]; then pip install -r requirements-otel.txt; fi
RUN if [ "$INSTALL_LANGGRAPH" = "true" ]; then pip install -r requirements-langgraph.txt; fi
RUN if [ "$INSTALL_LANGFUSE" = "true" ]; then pip install -r requirements-langfuse.txt; fi
RUN if [ "$INSTALL_OCR" = "true" ]; then \
      apt-get update && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-vie tesseract-ocr-eng \
      && rm -rf /var/lib/apt/lists/* && pip install -r requirements-ocr.txt; fi

RUN useradd --create-home --uid 10001 --shell /usr/sbin/nologin app \
    && mkdir -p /app/data /app/secrets /home/app/.cache/huggingface \
    && chown -R app:app /app /home/app

COPY --chown=app:app app ./app
COPY --chown=app:app scripts ./scripts
COPY --chown=app:app services ./services
COPY --chown=app:app config ./config
COPY --chown=app:app configs ./configs
COPY --chown=app:app data/sample ./data/sample

USER app
EXPOSE 8000

# The health probe lives in docker-compose.prod.yml: it must send an allowed Host header (ALLOWED_HOSTS).

# One worker: the index has a single writer process. The proxy in front sets X-Forwarded-For.
# uvicorn's own access log is off: it prints query strings, and a question can sit in one. The application writes
# its own access log (route, status, duration, key ID) instead.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers", "--no-access-log"]
