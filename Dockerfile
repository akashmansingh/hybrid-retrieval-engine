# Production single-worker image for Hybrid Retrieval Engine (Clean Live Website + Full RAG)
FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8000 \
    HRE_DEMO_MODE=1 \
    HRE_EMBEDDER=hashing \
    HRE_RERANKER=lexical \
    HRE_REWRITER=rules \
    HRE_ANSWERER=extractive \
    HRE_MAX_CHUNKS_PER_TENANT=50000 \
    HRE_MAX_UPLOAD_BYTES=10485760

WORKDIR /app

RUN addgroup --system hre && adduser --system --ingroup hre hre

COPY requirements.txt ./
RUN pip install --upgrade pip && \
    pip install -r requirements.txt "python-multipart>=0.0.9"

# Uncomment the line below on Render (2 GB RAM plan) or Hugging Face Spaces (16 GB RAM free tier)
# and set HRE_EMBEDDER=sentence-transformers HRE_RERANKER=cross-encoder for full semantic RAG:
# RUN pip install "sentence-transformers>=3.0"

COPY --chown=hre:hre . .

USER hre
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.getenv(\"PORT\", \"8000\")}/health')" || exit 1

CMD ["sh", "-c", "uvicorn api.deploy_app:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1 --proxy-headers"]
