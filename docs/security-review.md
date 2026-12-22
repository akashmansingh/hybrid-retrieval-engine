# Security review

Two independent reviews were run by the read-only `security-auditor` agent, which was given the diffs and the
invariants in `AGENTS.md` but not my conclusions. Every finding below was reproduced or reasoned through
before it was fixed, and each fix was made test first.

This is a review of a reference implementation with an in-memory store. It is not a penetration test and not a
claim that the system is safe to expose to the internet as it stands. The deployment notes at the end list what
a real deployment must add.

## Fixed

| Finding | What was wrong | Fix |
|---------|----------------|-----|
| M1 | ACLs were rechecked against a snapshot, so a revocation or delete that happened mid-request was still honoured too late (TOCTOU). | `ChunkStore.readable_now` reads live state under the lock. Used after fusion, after rerank, on cache hits and immediately before the answerer. `e049f50` |
| M3, M4 | The LLM answer path had no timeout, passages could carry injected instructions, and model output could contain links and images. | Stage timeout, per-request secret key, passages HTML-escaped inside fenced tags, output sanitised (images, links, HTML, URLs stripped). `5c82496` |
| L1 | One tenant could evict another tenant's conversation history. | Memory is capped per tenant and across tenants, with per-tenant LRU. `8c85c08` |
| L2 | Weak JWT secrets and unpinned algorithms; the secret could appear in a repr. | 32-character minimum, HMAC allowlist, `repr=False`. `941de13` |
| L3 | Odd ids in tokens (blank, padded, control characters, huge) reached cache keys and logs. | Rejected at token decode. `b423675` |
| L4 | `/docs`, `/redoc` and `/openapi.json` were served without authentication, and request bodies were unbounded. | Docs off unless `HRE_ENABLE_DOCS=1`; Content-Length limit answers 413. `1082e21` |
| M2 | Unbounded per-tenant storage and unbounded BM25 query terms. | Per-tenant chunk quota (413) `23eb4a7`, quota check O(1) `c0dda9c`; query terms capped `03873f3` |
| L5 | Notes and logs could reveal how many unreadable chunks existed. | Notes are generic; counts go only to the server-side `hre.security` log. Fixed with M1. |
| L8 | The eval leakage gate only tried cross-tenant intruders, so ignoring groups inside a tenant could slip past. | Same-tenant, no-group outsider added to A4. Breaking `can_read` to ignore groups now makes the A4 smoke run exit 3. `ce153c0` |

Second-round findings, also fixed:

| Finding | What was wrong | Fix |
|---------|----------------|-----|
| Medium | An adversary query that errored returned nothing, which looks like correct filtering, so the gate could print PASS vacuously. | Errored adversary queries are counted, shown, and fail the gate (exit 3) through one shared rule, `leak_gate_passes`. `b52f112` |
| Low | A Content-Length such as the superscript two passed `str.isdigit()` and crashed `int()`, giving a 500. | ASCII check before parsing. `6ecf302` |
| Low | The new storage quota would have applied silently to ablation runs. | Eval settings default to effectively unlimited, recorded in each run log. `45d3654` |
| Low | The quota check summed every document twice per upsert (quadratic over a large ingest). | Running per-tenant count under the store lock. `c0dda9c` |

The audit specifically checked and found clean: the quota under 8 concurrent upserts with a slow embedder
(exactly one accepted, store held the limit), net-of-replacement counting, delete freeing space, no cross-tenant
information in the 413 body or audit line, and 404 for `/docs`, `/redoc`, `/openapi.json` including trailing
slashes and case variants. No finding in either round was a violation of the invariants in `AGENTS.md`.

## Accepted by design

- **Concurrent writes to one document are last-writer-wins** (L7). Each write is atomic and stays within quota.
  There is no document-level optimistic locking.
- **Empty ACL means nobody can read.** A document with no users and no groups is invisible, including to admins,
  until an ACL is set. Admin role gates writes, not reads.

## Known gaps, deferred

These are real and not fixed here. None is hidden by the tests.

| Gap | Why it matters | Where to address it |
|-----|----------------|---------------------|
| Chunked uploads are not size-limited | The limit reads Content-Length. A chunked POST is buffered before authentication runs. | Reverse proxy body limit (see below). |
| Syntactically invalid JSON gets 422 before the token is checked | Checked on `/search`, `/answer` and `/ingest`. Field-validation errors correctly get 401 first, so this only affects unparseable bodies, and it reveals nothing about tenants. | Check the token in middleware so it runs before body parsing. |
| No rate limiting or per-tenant concurrency limit | One tenant can saturate CPU with valid queries. | Gateway or middleware, stage 14. |
| Audit and security logs share one process stream; `doc_id` appears in URLs | Invariant 6 holds per record (each names one tenant), but a shared stream is not per-tenant storage. URLs end up in proxy logs. | Per-tenant sinks at deployment; document ids that carry no meaning. |
| BM25 scans every visible chunk | Latency grows with tenant size; the term cap bounds the per-chunk work only. | Inverted index, stage 14. |
| No memory cap across the whole process | 200000 chunks of a 768-dimension vector is on the order of a gigabyte per tenant at the default quota. | Size the quota to the host, or move vectors to Qdrant. |
| `acl_users` is never exercised by the eval world | The synthetic world assigns groups only. User-level ACLs are covered by unit and e2e tests, not by the A4 harness. | Extend `eval/tenancy.py`. |
| The store is in memory | Restarts lose data. Multiple uvicorn workers each hold their own store, which breaks read-your-writes (invariant 4). | Run exactly one worker until stage 14 moves state to Qdrant and OpenSearch. |
| Web retrieval, database and API connectors are not built | They need an SSRF policy before they exist. | Stage 13 and 16. |

## Deployment notes

- Run **one** worker: `uvicorn api.main:create_app --factory --workers 1`.
- Set `HRE_JWT_SECRET` to at least 32 random characters. The app refuses to start without it.
- Put a reverse proxy in front that caps request bodies (including chunked), rate-limits per client and
  terminates TLS. Do not rely on the application's Content-Length check alone.
- Leave `HRE_ENABLE_DOCS` unset in production.
- Tokens are verified, not issued, by this service. Issue them from your identity provider and keep lifetimes short.
- Treat `hre.audit` and `hre.security` as sensitive: they name tenants and users, but never query or
  document text.

## How the checks were verified

Security-critical lines were mutation-tested: each was deliberately broken and the suite had to fail. Examples:
dropping the quota decrement on delete, not netting a replaced document, removing the BM25 cap, capping the tail
instead of the head, ignoring group ACLs, and dropping the adversary-failure term from the gate. The e2e suite was
also run against deliberately broken servers (ACL ignored, tenant isolation removed) and failed 18 tests each, so
it is not vacuous. Re-run both with `pytest tests/unit` and `make e2e` against `make serve`.


## Full Audit Remediation (`fix/full-audit-remediation`)

Five additional read-only `security-auditor` passes were completed across Batches 1–5 and remediated test-first:

- **Auth & OIDC (`security/oidc.py`, `security/auth.py`, `security/pre_auth_middleware.py`, `api/main.py`):** Unified `current_identity` on `OIDCVerifier` + `hre_session` cookie with PKCE (`S256`), cookie-bound `state`, `nonce`, JWK `alg` pinning, hardened `_HardenedPyJWKClient` (`trust_env=False`, 256 KiB cap, cooldown), RFC 6265 cookie key validation, duplicate `Authorization` / `Origin` / `Host` / `Referer` rejection, and `PyJWT[crypto]`.
- **Streaming & Sanitization (`retrieval/streaming_answer.py`, `retrieval/answer.py`, `retrieval/llm.py`, `api/platform_router.py`):** Enforced live `readable_now` re-checks before `/answer/stream` and fallback, depth-tracking markdown/HTML/URL sanitization across chunked tokens, forced `source_type="document"` on tenant chunks, `trust_env=False` / pinned base URL on `AnthropicClient`, and `RetrievalError` -> `503`.
- **SSRF, Uploads & Edge Middleware (`security/ssrf.py`, `ingest/url_fetcher.py`, `ingest/upload_parser.py`, `api/prod_middleware.py`, `api/upload_router.py`):** Consolidated URL fetching onto `security/ssrf.py` (NAT64/Teredo blocking, `Accept-Encoding: identity`, raw-stream size caps, dedicated DNS timeout pool), pure ASGI size/rate/header middleware with trusted-proxy CIDR allowlists and LRU bucket bounds, and HTML/PDF parser hardening.
- **Caches, Dual-Index Consistency & Audit Sinks (`core/tiered_cache.py`, `core/resilience.py`, `retrieval/coordinator.py`, `security/audit.py`, `ingest/connectors.py`):** JSON-serialized cache keys, `SecurityFailClosedError` propagation across `retry` and `Pipeline`, per-doc refcounted locks and atomic `coord_docs`/`coord_pending` transactions in `IndexCoordinator`, OpenSearch `timed_out`/`_shards.failed`/`_mapping` checks, disjoint `tenant_sink_key` without shared logger propagation, strict audit metadata allowlists, and per-tenant partitioned connector cursors.
- **Demo Workspace & Console (`ui/workspace_api.py`, `ui/server.py`, `ui/static/app.js`, `ui/static/v4-features.js`, `Dockerfile`):** Removed orphaned `ui/upload_proxy.py` and `ui/static/upload-panel.*`, HMAC-signed `hre_sid`, collision-free URL `doc_id` derivation, in-flight doc reservation, `X-HRE-Request` + `validate_cookie_csrf` CSRF protection, duplicate-header rejection in `ui/server.py`, and `HRE_DEMO_MODE=0` default in `Dockerfile`.
