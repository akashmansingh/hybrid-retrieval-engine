# Hybrid Retrieval Engine — Final Completion Wiring & Micro-Commit Playbook (Tracks 1–4)

This bundle contains ONLY the genuinely remaining files across Tracks 1–4 (leaving your
already-built `fast_bm25.py`, `fast_dense.py`, `tiered_cache.py`, `resilience.py`,
`demo_guard.py`, `benchmark_latency_cache.py`, Qdrant/OpenSearch adapters, `IndexCoordinator`,
`WebSearchProvider`, `ConnectorSyncRunner`, and `ConversationMemory` intact).

---

## Paste this exact prompt into your CLI coding agent (Claude Code / Codex)

```text
I extracted `hre-final-completion-v6.zip` into the repo. Wire Tracks 1 through 4 step-by-step, making ONE verified micro-commit per goal/feature as listed below. Do NOT mix unrelated concerns in one commit, do NOT fabricate any benchmark numbers, and run the verification command before every commit.

### Track 1 — Live Deployment & OIDC Auth
- **Commit 1 (`feat(auth): add OIDC/JWKS verifier and /auth login routes`):**
  - Copy `security/oidc.py`, `tests/unit/test_track1_oidc.py`, `deploy/render.yaml` (sync root `render.yaml` too), and `scripts/verify_render_deploy.py`.
  - Mount `create_oidc_auth_router(OIDCVerifier(OIDCConfig.from_env(), hs256_secret=settings.jwt_secret))` in `api/main.py` (and `api/deploy_app.py` if needed).
  - Verify: `pytest tests/unit/test_track1_oidc.py -q && mypy --strict security/oidc.py`

### Track 2 — A2/A3 Quality & Latency Wiring + Multi-Dataset BEIR
- **Commit 2 (`perf(retrieval): wire FastPreFilteredBM25, FastPreFilteredDenseIndex, tiered caches, and circuit breakers`):**
  - Copy `retrieval/fast_store_adapter.py` and `tests/unit/test_track2_fast_adapter.py`.
  - Wire `FastTenantStore` into `retrieval/store.py` and `AcceleratedPipelineSupport` (L1/L2 versioned cache + `CircuitBreaker`) into `retrieval/pipeline.py`, preserving all pre-filtering, live ACL recheck, and read-your-writes invariants.
  - Verify: `pytest tests/unit -q && mypy --strict retrieval/ security/`
- **Commit 3 (`eval(latency): record before-vs-after latency and tiered cache results`):**
  - Run `python -m eval.benchmark_latency_cache --docs 5183 --queries 300 --out results/latency`.
  - Commit the generated `results/latency/latency_report.md` and `results/latency/latency_summary.json`.
- **Commit 4 (`eval(beir): add nfcorpus/fiqa suite runner and re-run SciFact A2/A3 with cross-encoder`):**
  - Copy `eval/run_beir_suite.py`, `configs/nfcorpus.yaml`, and `configs/fiqa.yaml`.
  - On GPU, run SciFact with `HRE_EMBEDDER=sentence-transformers HRE_RERANKER=cross-encoder` (`python -m eval.run_beir_suite --datasets scifact`), and optionally `--datasets nfcorpus fiqa --download`.
  - Commit the updated `results/scifact/` (and `results/nfcorpus/`, `results/fiqa/` if run).

### Track 3 — Storage & Platform Features (Web Search, SSE Streaming, Connectors, Memory, OpenSearch RRF)
- **Commit 5 (`feat(rag): add SSE token streaming for Gemini 3.6 Flash with extractive fallback`):**
  - Copy `retrieval/streaming_answer.py`.
  - Verify: `mypy --strict retrieval/streaming_answer.py`
- **Commit 6 (`feat(api): expose web search toggle, /answer/stream, connector sync, and memory search`):**
  - Copy `api/platform_router.py` and `tests/unit/test_track3_platform_and_rrf.py`.
  - Wire `create_platform_router(...)` into `api/main.py` connecting our existing `WebSearchProvider` (`include_web=True` on `/search` & `/search/web`), `ConnectorSyncRunner`, and `ConversationMemory.search_memory`.
  - Also proxy `include_web` and `/answer/stream` in `ui/workspace_api.py` for the live demo UI.
  - Verify: `pytest tests/unit/test_track3_platform_and_rrf.py -q`
- **Commit 7 (`feat(ui): wire Live Web Search toggle, SSE token streaming, and OIDC auth bar`):**
  - Copy `ui/static/v4-features.css` and `ui/static/v4-features.js`.
  - Hook them into `ui/static/index.html` and `ui/static/app.js` (keeping the clean full-width upload layout intact).
  - Verify: `pytest tests/unit -q`
- **Commit 8 (`eval(storage): add OpenSearch managed RRF vs pure-Python RRF benchmark`):**
  - Copy `eval/benchmark_opensearch_rrf.py`. If Docker Compose (`docker-compose.yml`) is running locally, run the comparison and save output under `results/benchmarks/`.
  - Verify: `pytest tests/unit/test_track3_platform_and_rrf.py -q`

### Track 4 — Deferred Security Hardening, Lint/Type Check & Final Docs
- **Commit 9 (`security(api): enforce pre-parse JWT verification, per-tenant JSONL audit sinks, and acl_users eval`):**
  - Copy `security/pre_auth_middleware.py`, `security/audit.py`, `eval/tenancy_acl_users.py`, and `tests/unit/test_track4_security_hardening.py`.
  - Attach `PreParseJWTAuthMiddleware` and `TenantAuditLogger` in `api/main.py`.
  - Wire `build_acl_users_benchmark` & `evaluate_acl_users_isolation` into `eval/tenancy.py` inside the A4 zero-leakage gate.
  - Verify: `pytest tests/unit/test_track4_security_hardening.py -q && mypy --strict retrieval/ security/`
- **Commit 10 (`docs(readme): add live Render link, final measured benchmark tables, and verify lint/types`):**
  - Update `README.md` (using `docs/README_TEMPLATE.md` as structure) with the live Render URL and real numbers from `results/scifact/` and `results/latency/`.
  - Run full gate: `pytest tests/unit -q && mypy --strict retrieval/ security/ && ruff check .`
  - Commit and confirm `git status -s` is clean.
```

---

## Render Dashboard Quick Check (Track 1)

Before pushing, confirm in Render Dashboard -> **Environment**:
- `HRE_ANSWERER` = `llm`
- `HRE_LLM_MODEL` = `gemini-3.6-flash`
- `HRE_GEMINI_MODEL` = `gemini-3.6-flash`
- `GEMINI_API_KEY` = `<your Google AI Studio key>`
- `HRE_DEMO_MODE` = `1` (set `HRE_PRODUCTION=1` and `HRE_DEMO_MODE=0` once you switch to OIDC multi-user production)

Then verify the live URL with:
```powershell
python scripts/verify_render_deploy.py https://<your-render-url>.onrender.com
```
