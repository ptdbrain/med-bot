FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

ARG INSTALL_AUDIO=false
ARG INSTALL_RAG=false
ARG INSTALL_FRONTEND=false
ARG INSTALL_OCR=false
ARG INSTALL_OCR_PADDLE=false

COPY requirements-backend.txt requirements-audio.txt requirements-rag.txt requirements-ocr.txt requirements-ocr-paddle.txt ./
RUN pip install --no-cache-dir -r requirements-backend.txt
RUN if [ "$INSTALL_AUDIO" = "true" ]; then pip install --no-cache-dir -r requirements-audio.txt; fi
RUN if [ "$INSTALL_RAG" = "true" ]; then pip install --no-cache-dir -r requirements-rag.txt; fi
RUN if [ "$INSTALL_FRONTEND" = "true" ]; then pip install --no-cache-dir "streamlit>=1.34.0"; fi
RUN if [ "$INSTALL_OCR" = "true" ]; then \
      apt-get update && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-vie tesseract-ocr-eng \
      && rm -rf /var/lib/apt/lists/* && pip install --no-cache-dir -r requirements-ocr.txt; fi
RUN if [ "$INSTALL_OCR_PADDLE" = "true" ]; then \
      apt-get update && apt-get install -y --no-install-recommends libgomp1 libgl1 libglib2.0-0 \
      && rm -rf /var/lib/apt/lists/* && pip install --no-cache-dir -r requirements-ocr-paddle.txt; fi

COPY . .

EXPOSE 8000

# Liveness only; readiness (`/ready`) also checks providers and the active index generation.
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=4)"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
