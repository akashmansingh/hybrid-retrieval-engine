# Implementation Stages

The six goals this engine is built around, and the reference architecture they map to.

| # | Goal | Where it lives |
|---|------|----------------|
| 1 | Intelligent retrieval: understand the question, return the most relevant information | `retrieval/` dense + BM25 + RRF, reranker, context selection |
| 2 | Adaptive query processing: modify, expand or rewrite queries before retrieval | `retrieval/rewrite.py`, orchestrator plan |
| 3 | Multi-source knowledge ingestion: PDFs, websites, databases, APIs | `ingest/loaders.py` (text, PDF, HTML, URL now; database and API connectors later) |
| 4 | Conversational memory: remember earlier turns, keep continuity | `core/memory.py`, used by rewriting and answers |
| 5 | Performance: caching, parallel execution, optimized retrieval | `core/cache.py`, parallel sources in `retrieval/pipeline.py` |
| 6 | Reliability: failed searches, empty results, API errors, malformed responses | `core/reliability.py`, fallbacks in pipeline and answer path |

Diagram box to module: Query Understanding and Rewriting = `retrieval/rewrite.py`. Retrieval Orchestrator =
`make_plan` in `retrieval/pipeline.py`. Vector and Keyword search = `dense.py`, `bm25.py`. Reranking and
Context Selection = `rerank.py`, `context.py`. LLM Generation = `retrieval/answer.py`. Conversation Memory =
`core/memory.py`. Web Retrieval is a planned source (stage 13).

Every stage follows the repo rules: test first, verify, then one small commit per concern.

## Stages

| Stage | What to do | Goals | Done when |
|-------|-----------|-------|-----------|
| 0 | Settings from env, package skeleton, runtime requirements | all | `Settings.from_env` fails closed without a JWT secret |
| 1 | JWT identity, ACL check (empty ACL means nobody), pre-filter helper | 6 | unit tests for expired, forged, tenant-less tokens and every ACL case |
| 2 | Chunker with overlap; loaders for text, PDF, HTML and URL with an injectable fetcher | 3 | loaders tested on real files and a fake fetcher; bad input raises `LoaderError` |
| 3 | Embedder interface (hashing offline, sentence-transformers optional), tenant-partitioned store, dense search, BM25, RRF | 1 | RRF values checked by hand; BM25 stats computed only over visible chunks |
| 4 | Reranker interface (lexical fallback, cross-encoder optional), context selection with de-duplication | 1 | reranker reorders only; near-duplicates removed |
| 5 | Rule-based rewriter (contextual, keyword variant, never drops the original), intent detection, optional LLM rewriter | 2, 4 | follow-up questions pick up context from history |
| 6 | TTL cache keyed by tenant and ACL scope and store version; sources run in parallel | 5 | no cross-scope cache hits; cache invalidated on writes |
| 7 | Stage guards with timeouts, retries with backoff, degraded traces, empty-result fallback | 6 | every stage has a tested fallback; failures never return unfiltered data |
| 8 | Assemble the pipeline for modes `vector`, `hybrid`, `hybrid_rerank`, `hybrid_rerank_rewrite` | 1, 2, 5, 6 | trace stages match the e2e contract |
| 9 | Grounded answers with citations: extractive default, optional LLM, fallback on bad output | 1, 6 | no context means no citations and no LLM call |
| 10 | Conversation memory per tenant, user and session; older turns summarised | 4 | memory never crosses tenants or users |
| 11 | FastAPI app and the endpoints in the e2e contract | all | the e2e suite passes against the real app |
| 12 | Metrics, bootstrap CIs, paired test, ablation runner, configs `a0` to `a4` | 1 | `test_09` passes; same seed gives identical metrics |
| 12b | Security review fixes: live ACL recheck, hardened LLM path, quotas, body limit, docs off, stricter A4 gate | 6 | `docs/security-review.md`: every finding fixed, accepted or listed as deferred |

Stages 0 to 12b are built and tested offline. "Done" means the unit suite and the e2e suite against a live
server pass; it does not mean any retrieval quality number exists. No real-model run has been made (stage 15).

## Later stages (not built yet)

| Stage | What | Why it waits |
|-------|------|--------------|
| 13 | Web retrieval as a source, behind the orchestrator, with SSRF protection | needs a search API key and an egress policy |
| 14 | Qdrant and OpenSearch backends plus `docker-compose.yml` | needed for realistic filter pushdown and scale |
| 15 | Real embedder and cross-encoder runs on a BEIR set; publish the ablation table | needs model downloads and compute |
| 16 | Database and API connectors for ingestion; persistent conversation memory | depends on the target data sources |

### Stage 13 — Web retrieval (Source integration)
- Implement a separate web search adapter behind the orchestrator:
  - `WebSearchProvider` interface and a Search API provider implementation.
  - URL fetching and content extraction service.
  - Source provenance and freshness metadata.
  - Strict request timeouts and response-size limits.
- **Security**: Restrict schemes to HTTP/HTTPS, validate resolved IPv4 and IPv6 destinations, prevent connections to private/internal addresses, and revalidate redirects or disable them. Enforce outbound network restrictions as a second layer (domain allowlisting alone does not prevent DNS rebinding).
- Keep live web results distinguishable from indexed documents; do not automatically persist every search result into the tenant's permanent collection.

### Stage 14 — Qdrant + OpenSearch (Storage architecture)
- Two independently configurable adapters:
  - **Qdrant**: dense vector storage and filtered similarity search (with payload indexes).
  - **OpenSearch**: lexical indexing and BM25 retrieval (using bulk API for indexing).
  - **Application**: candidate fusion through `retrieval/rrf.py`.
- Introduce an **index coordinator** that handles dual writes, retries, version tracking, and verification. Treat dual indexing as a consistency problem: keep failed jobs retryable, do not declare a document searchable until both indexes are verified, and fail closed on permission revocations while updates propagate.
- Keep the pure Python RRF implementation as the experimental baseline (switching to backend-managed fusion in OpenSearch should be a separate measured experiment).
- Add `docker-compose.yml` only for reproducible local infrastructure, with persistent volumes and health checks.

### Stage 15 — Real models + BEIR (Quality validation)
- Make the real models configurable: `bge-base-en-v1.5` (embedder) and `bge-reranker-base` (reranker), while keeping the existing lightweight backends for offline tests.
- Run a controlled benchmark with fixed chunking, embedder, seeds, dataset versions, and candidate limits across A0–A4. Separately compare different embedding models so their impact isn't confused with hybrid search or reranking.
- Use BEIR for heterogeneous retrieval evaluation, plus a small domain-specific set with manually judged relevant passages.
- Publish results with confidence intervals, latency, throughput, and the ablation metrics specified in `AGENTS.md`.

### Stage 16 — Connectors + memory (Data integration)
- Keep ingestion connectors independent of the retrieval engine; define adapters for databases, REST APIs, and other supported sources, each producing the same canonical document format.
- Add incremental synchronization and change tracking, source-specific permission mapping, deletion propagation and tombstones, and persistent ingestion job state.
- Separate user/tenant-scoped conversation memory from the document knowledge base with its own identity, permissions, retention policy, and retrieval strategy.

## Honest limits of the current build

- The default embedder is a hashing embedder so everything runs offline and tests are deterministic. It is
  not semantic. Paraphrase quality needs `HRE_EMBEDDER=sentence-transformers`.
- The default reranker is lexical and the default answerer is extractive. The cross-encoder and LLM
  backends exist behind the same interfaces and are not exercised by the offline tests.
- The store is in memory. State is lost on restart until stage 14, and the app must run with one worker.
- Smoke runs (`--smoke`) use synthetic data and stand-in components to prove the plumbing. Their numbers are not
  results and are never committed (`results/smoke/` is ignored).
- `results/` holds no ablation table yet. It appears only after `python -m eval.run_ablation --all` runs on a
  real dataset with the real models.
- Known security gaps (chunked-upload limits, rate limiting, shared log stream) are listed in
  `docs/security-review.md`.
