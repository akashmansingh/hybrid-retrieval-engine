# E2E Test Plan

Spec-first: these tests define the API contract before the implementation exists. Expect failures until
the matching feature is built; each file maps to a week of the implementation plan.

## Scope and approach

- Black-box tests over HTTP against a live stack (`make up`). No imports of application code.
- Each run creates uniquely named tenants and documents, so tests are re-runnable and independent.
- Tokens are minted by the tests with `TENANTRAG_JWT_SECRET` (HS256). The API under test must be started
  with the same secret in its test configuration.
- If the API is unreachable, the suite skips (set `TENANTRAG_E2E_REQUIRED=1` in CI to fail instead).

## API contract the tests assume

| Endpoint | Auth | Behaviour |
|----------|------|-----------|
| `GET /health` | none | `200 {"status": "ok"}` |
| `POST /ingest` | role `admin` | body `{doc_id, text, acl_users[], acl_groups[]}`; returns `{doc_id, chunks}` after both indexes are updated |
| `PUT /docs/{doc_id}/acl` | role `admin` | body `{acl_users[], acl_groups[]}`; effective immediately |
| `DELETE /docs/{doc_id}` | role `admin` | removes from both indexes; effective immediately |
| `POST /search` | any valid user | body `{query, k, mode}`; `mode` is `vector`, `hybrid`, `hybrid_rerank` or `hybrid_rerank_rewrite`; returns `{results:[{doc_id, chunk_id, score, text}], trace:{stages:[{name, count}]}}` |
| `POST /answer` | any valid user | body `{query}`; returns `{answer, citations:[{doc_id, chunk_id}]}` |

JWT claims: `sub` (user id), `tenant_id`, `groups[]`, `roles[]`, `exp`. Tenant and identity are taken only
from the verified token.

Behaviour rules the tests rely on:

- A document with an empty ACL (no users, no groups) is visible to nobody. Fail closed.
- Doc ids are namespaced per tenant, so two tenants may use the same `doc_id` without collision.
- Re-ingesting an existing `doc_id` replaces it fully; no chunks of the old version may remain.
- `PUT /docs/{doc_id}/acl` on an unknown doc returns `404`; `DELETE` is idempotent.
- `trace.stages` names: `rewrite`, `dense`, `bm25`, `rrf`, `rerank`. `vector` mode has only `dense`.

Error contract: `401` for missing, malformed, wrongly signed, expired or tenant-less tokens; `403` for a
valid token without the required role; `422` for invalid bodies. All failures fail closed.

## Test matrix

| File | What it proves | Marker |
|------|----------------|--------|
| `test_01_contract.py` | health, response shape, input validation, per-mode trace stages | |
| `test_02_auth.py` | 401 cases, 403 for non-admin ingest, body tenant override ignored | |
| `test_03_tenant_isolation.py` | a tenant never retrieves another tenant's canary in any mode | |
| `test_04_acl.py` | user ACL, group ACL, revoke, delete, all read-your-writes | |
| `test_05_retrieval.py` | exact rare token found by hybrid, semantic paraphrase found, result count bounds | |
| `test_06_prefilter_recall.py` | narrow ACL still returns k results (proves pre-filter, not post-filter) | |
| `test_07_answer_injection.py` | answer path stays inside ACL, citations are permitted docs, injection text has no authority | `llm` |
| `test_08_leakage_sweep.py` | adversarial query sweep across tenants and modes, leakage rate exactly 0, writes a report | |
| `test_09_eval_smoke.py` | offline ablation harness runs on a tiny fixture and emits well-formed metrics | `eval` |

## Fixtures

- `api`: session-scoped client wrapper with `ingest`, `set_acl`, `delete`, `search`, `answer`.
- `make_token(tenant, user, groups, roles, ttl)`: mints JWTs.
- `new_tenant()`: returns a unique tenant id with an admin token factory.
- `canary()`: returns a unique alphanumeric token, no hyphens, safe from BM25 tokenization splits.

## Running

```bash
pip install -r requirements-dev.txt
make up
make e2e            # everything
make e2e-fast       # skips LLM-dependent tests
pytest tests/e2e/test_08_leakage_sweep.py -q   # one file
```

## Pass criteria

- Zero leakage in `test_03` and `test_08` is a release gate. A single leak blocks the merge.
- `test_04` read-your-writes tests must pass without sleeps or retries.
- `test_06` must pass for both `hybrid` and `vector` modes.

## Planned later additions

- Concurrency test: simultaneous ingest and search across tenants.
- Larger scale leakage sweep driven from the BEIR split used in A4.
- Reindex test: rebuild indexes and confirm ACL payloads survive.
