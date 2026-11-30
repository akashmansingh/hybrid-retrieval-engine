# Hybrid Retrieval Engine (TenantRAG)

A multi-tenant hybrid RAG engine and the ablation study that measures it one component at a time:

| Step | Adds | API `mode` |
|------|------|-----------|
| A0 | dense vector search (baseline) | `vector` |
| A1 | BM25, fused with Reciprocal Rank Fusion (k=60) | `hybrid` |
| A2 | cross-encoder reranker over the fused pool | `hybrid_rerank` |
| A3 | query rewriting (rules by default, LLM optional, cached for reproducibility) | `hybrid_rerank_rewrite` |
| A4 | tenant isolation and document ACLs, pushed into retrieval | all modes, always on |

Every step is scored with Recall@5/10/20/50, MRR@10, nDCG@10 and p95 latency, with bootstrap confidence
intervals and a paired significance test. A4 also reports a **leakage rate that must be exactly 0**, recall
relative to an unfiltered oracle, and the filtering overhead.

## Status

Built and tested offline: the retrieval pipeline, the permission layer, the API, conversational memory,
degradation on failure, and the ablation harness. **No ablation numbers have been produced yet.** A real run needs
a BEIR dataset and the real models (`bge-base-en-v1.5`, `bge-reranker-base`), which stage 15 covers, and the
`results/` folder stays empty until then. Anything the harness prints with `--smoke` is synthetic plumbing output,
not a result. Qdrant, OpenSearch, web retrieval and database connectors are planned, not built
(`docs/implementation-stages.md`).

## Quick start (offline, no models or keys)

```bash
pip install -r requirements.txt -r requirements-dev.txt
pytest tests/unit -q

export TENANTRAG_JWT_SECRET="$(python -c 'import secrets; print(secrets.token_urlsafe(48))')"
make serve        # one worker; the store is in memory
```

In another shell, mint a token (identity comes only from the signed token, never from the request body) and call it:

```bash
TOKEN=$(python - <<'EOF'
import os, time, jwt
claims = {"sub": "admin", "tenant_id": "acme", "groups": ["staff"], "roles": ["admin"], "exp": int(time.time()) + 3600}
print(jwt.encode(claims, os.environ["TENANTRAG_JWT_SECRET"], algorithm="HS256"))
EOF
)
curl -s localhost:8000/ingest -H "Authorization: Bearer $TOKEN" -H 'content-type: application/json' \
  -d '{"doc_id":"refunds","text":"Refunds are accepted within thirty days of purchase.","acl_groups":["staff"]}'
curl -s localhost:8000/search -H "Authorization: Bearer $TOKEN" -H 'content-type: application/json' \
  -d '{"query":"how long do I have to get a refund","mode":"hybrid","k":3}'
curl -s localhost:8000/answer -H "Authorization: Bearer $TOKEN" -H 'content-type: application/json' \
  -d '{"query":"How many days for a refund?"}'
```

The default embedder is a hashing embedder so everything runs deterministically offline. It is not semantic; use
`TENANTRAG_EMBEDDER=sentence-transformers` for real paraphrase quality.

## API

| Endpoint | Who | What |
|----------|-----|------|
| `GET /health` | anyone | liveness |
| `POST /ingest` | admin | add or replace a document with `acl_users` and `acl_groups`; returns once it is searchable |
| `PUT /docs/{id}/acl` | admin | change who can read a document; effective immediately |
| `DELETE /docs/{id}` | admin | remove a document |
| `POST /search` | user | ranked chunks plus a trace of each stage |
| `POST /answer` | user | grounded answer with citations; says so when nothing relevant was found |

Responses never include another tenant's data. `503` means retrieval failed outright, never "here are
unfiltered results". `413` means a body or a tenant's storage quota was too large.

## Security model

- Tenant, user and groups come only from the verified JWT. Request bodies reject unknown fields.
- Filters run before scoring in both dense and BM25 retrieval, and BM25 statistics are computed only over
  chunks the caller may read. ACLs are rechecked on the live store after fusion, after rerank, on cache hits and
  before any text reaches the answer model. An empty ACL means nobody can read the document.
- Caches are keyed by tenant, user, groups and the tenant's store version. Audit logs record who did what, never
  query or document text.
- Two independent audits, with every finding fixed, accepted or listed as deferred: `docs/security-review.md`.
  That document also lists what a real deployment still needs (a proxy with body and rate limits, one worker).

## Running the study

```bash
python -m eval.run_ablation --all --smoke    # plumbing check on synthetic data; do not quote these numbers
python -m eval.run_ablation --all            # the real run (needs the dataset and models)
```

Exit code `3` means the leakage gate failed: a leaked result, no results at all, or an adversary query that
errored. How to read the output, and what each step can and cannot show: `docs/running-the-ablation.md`.

## Tests

```bash
pytest tests/unit -q                 # seconds, no network
make serve                           # then, in another shell:
make e2e-fast                        # black-box suite against the live server (skips LLM-only tests)
```

The e2e suite plants canary strings in several tenants and sweeps adversarial queries across all four modes. Its
leakage assertions were checked against deliberately broken servers (ACL ignored, tenant isolation removed) to
confirm they fail when they should. See `docs/e2e-test-plan.md`.

## Repository

`AGENTS.md` is the source of truth for layout, configuration, invariants and working rules; `CLAUDE.md` imports it.
