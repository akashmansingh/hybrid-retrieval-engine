# Production single-worker image for Hybrid Retrieval Engine (API + Console UI)
# Works out of the box on Render, Railway, Fly.io, and Hugging Face Spaces.

FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8000 \
    HRE_DEMO_MODE=1 \
    HRE_DEMO_SEED=1 \
    HRE_EMBEDDER=hashing \
    HRE_RERANKER=lexical \
    HRE_REWRITER=rules \
    HRE_ANSWERER=extractive \
    HRE_MAX_CHUNKS_PER_TENANT=50000 \
    HRE_MAX_UPLOAD_BYTES=5242880

WORKDIR /app

# Create non-root user for hardened production execution
RUN addgroup --system hre && adduser --system --ingroup hre hre

COPY requirements.txt ./
RUN pip install --upgrade pip && \
    pip install -r requirements.txt "python-multipart>=0.0.9"

# Optional: Uncomment the line below if deploying on >= 2 GB RAM (e.g. HF Spaces 16 GB free tier)
# and set HRE_EMBEDDER=sentence-transformers HRE_RERANKER=cross-encoder
# RUN pip install "sentence-transformers>=3.0"

COPY --chown=hre:hre . .

USER hre
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.getenv(\"PORT\", \"8000\")}/health')" || exit 1

# Single worker is mandatory while the store is in memory (AGENTS.md Invariant 9).
CMD ["sh", "-c", "uvicorn api.deploy_app:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1 --proxy-headers"]
