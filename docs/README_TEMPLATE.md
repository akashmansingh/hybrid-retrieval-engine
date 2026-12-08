# Hybrid Retrieval Engine

[![Live Demo](https://img.shields.io/badge/Live_Demo-Hybrid_Retrieval_Engine-f5c400?style=for-the-badge&logo=render&logoColor=141413)](REPLACE_WITH_YOUR_RENDER_URL)

A multi-tenant hybrid RAG engine (**Dense + BM25 RRF + Cross-Encoder Reranking + Cached Query Rewriting + Pre-Filtered JWT/ACL Isolation**) with a real-time document-upload web console and a reproducible BEIR ablation study.

## Architecture

| Step | Component Added | API `mode` |
| :--- | :--- | :--- |
| **A0** | Dense vector search (`BAAI/bge-base-en-v1.5`, L2-normalized float32 BLAS) | `vector` |
| **A1** | Vectorized pre-filtered inverted-index BM25 fused with RRF ($k=60$) | `hybrid` |
| **A2** | Cross-encoder reranker (`BAAI/bge-reranker-base`) over top fused pool | `hybrid_rerank` |
| **A3** | Cached query rewriting (rules or LLM, deterministic replay) | `hybrid_rerank_rewrite` |
| **A4** | Multi-tenant isolation & document ACLs (`acl_groups` + `acl_users`), pushed into retrieval | all modes, always on |

## Measured Benchmarks

> Populate the tables below directly from the generated files in `results/scifact/report.md`, `results/latency/latency_report.md`, and (once run) `results/nfcorpus/` & `results/fiqa/`. Never hand-edit or fabricate numbers.

### 1. BEIR SciFact Ablation (`results/scifact/`)
*(Paste latest GPU cross-encoder table from `results/scifact/report.md` here.)*

### 2. Latency & Tiered Cache Speedup (`results/latency/`)
*(Paste generated table from `results/latency/latency_report.md` here.)*

## Security & Reliability Guarantees

- **Pre-Parse JWT Auth:** `PreParseJWTAuthMiddleware` rejects unauthenticated calls before FastAPI parses JSON/multipart bodies; supports production OIDC/JWKS (`security/oidc.py`) and HS256 service tokens.
- **Pre-Filter, Never Post-Filter:** Dense and BM25 filters execute before scoring; BM25 IDF/`avgdl` statistics are computed strictly over authorized chunks. Empty ACL denies everyone.
- **Zero-Leakage Gate:** Verified across `acl_groups` and `acl_users` canary sweeps (exit code `3` on any leak).
- **Per-Tenant Audit Logs:** Isolated per-tenant JSONL sinks (`security/audit.py`) with automatic redaction of query/document content.
- **Demo Isolation:** `security/demo_guard.py` fails closed if `HRE_PRODUCTION=1` and `HRE_DEMO_MODE=1` are set simultaneously.
- **Resilience:** Circuit breakers degrade optional stages (reranker, rewriter, web search) cleanly while security/ACL errors always fail closed (`401`/`403`/`503`).

## Quick Start

```bash
pip install -r requirements.txt -r requirements-dev.txt
pytest tests/unit -q
mypy --strict retrieval/ security/
ruff check .
```

Run locally with Gemini (`gemini-3.6-flash`):

```powershell
$env:GEMINI_API_KEY = "your-google-ai-studio-key"
$env:HRE_ANSWERER = "llm"
$env:HRE_LLM_MODEL = "gemini-3.6-flash"
$env:HRE_DEMO_MODE = "1"
uvicorn api.deploy_app:app --host 127.0.0.1 --port 8000 --workers 1
```
