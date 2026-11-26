# AGENTS.md

Instructions for any coding agent (Claude Code, Codex, Cursor, etc.) working in this repository.
Read this file fully before making changes. `CLAUDE.md` imports it, so there is one source of truth.

## Project

**TenantRAG** is a multi-tenant hybrid RAG system with a rigorous ablation study.

Retrieval pipeline, built and measured one component at a time:

| ID | Config | Notes |
|----|--------|-------|
| A0 | Vector only | dense embeddings, baseline |
| A1 | + BM25 with Reciprocal Rank Fusion (k=60) | hybrid |
| A2 | + cross-encoder reranker | reorders the fused candidate pool |
| A3 | + LLM query rewriting | cached for reproducibility |
| A4 | + multi-tenant permission layer | tenant isolation + document ACLs |

Every step reports Recall@K (5/10/20/50), MRR@10, nDCG@10 and p95 latency. A4 additionally reports
**leakage rate (must be 0)**, recall relative to an unfiltered oracle, and filtering overhead.

Never hard-code or claim result numbers. Numbers come from `results/` produced by `eval/run_ablation.py`.

## Stack

Python 3.11, FastAPI, Qdrant (vectors + payload filters), OpenSearch or `bm25s` (BM25),
`bge-base-en-v1.5` (embedder), `bge-reranker-base` (cross-encoder), PyJWT, pytest, Docker Compose.

## Repository layout

```
ingest/       loaders, chunker, metadata tagger, indexers
retrieval/    dense.py, bm25.py, rrf.py, rerank.py, rewrite.py, pipeline.py
security/     auth.py, acl.py, filters.py
api/          main.py (FastAPI app)
eval/         datasets.py, metrics.py, run_ablation.py, leakage_tests.py
configs/      a0.yaml ... a4.yaml (one config per ablation step)
tests/e2e/    end-to-end suite against a live stack (see docs/e2e-test-plan.md)
tests/unit/   fast unit tests (metrics, rrf, filters)
results/      tables, plots, raw run logs (generated, do not hand-edit)
docs/         plans and design notes
.claude/agents/   sub agent definitions
```

## Commands

```bash
make up                      # start Qdrant, OpenSearch, API via Docker Compose
make down
make e2e                     # full e2e suite (needs the stack up)
make e2e-fast                # e2e without LLM-dependent tests (-m "not llm")
pytest tests/unit -q         # unit tests
python -m eval.run_ablation --config configs/a0.yaml   # one ablation step
python -m eval.run_ablation --all                       # reproduce the whole table
```

## Non-negotiable invariants

These are the security and correctness rules. Do not weaken them to make a test pass.

1. **Tenant ID comes only from the verified JWT.** Never read `tenant_id`, `user_id` or groups from the
   request body, query string or headers other than the verified token.
2. **Pre-filter, never post-filter.** Tenant and ACL filters are pushed into both the vector query and the
   BM25 query. Filtering after top-K destroys recall and risks leaks.
3. **Defense in depth.** Re-check ACLs on the fused list before reranking and again before any text reaches
   the LLM.
4. **Read-your-writes.** Ingest, delete and ACL updates return only after both indexes reflect the change.
5. **Caches are keyed by tenant plus ACL scope.** No cross-tenant cache hits, ever.
6. **No tenant data in logs that cross tenants.** Audit logs are per tenant.
7. **Rewrites are cached and deterministic in tests.** Experiments must be reproducible.

## Evaluation rules

- Change exactly one component per ablation step. Same chunking and embedder throughout.
- Report bootstrap confidence intervals and a paired significance test.
- Report Recall@K before and after reranking (a reranker cannot add candidates, only reorder).
- Report where query rewriting hurts, not only where it helps.
- Fixed random seeds. Record dataset, split, model names and versions in each run log.
- Leakage tests use canary documents with unique strings planted in every tenant.

## Code conventions

- Type hints everywhere, `ruff` for lint and format, `mypy --strict` on `retrieval/` and `security/`.
- Pure functions for scoring and fusion (`rrf.py`, `metrics.py`), no I/O inside them.
- Config in YAML under `configs/`, secrets only via environment variables. Never commit `.env`.
- Tests first for anything in `security/` and `retrieval/` (write the failing test, then the code).
- Keep functions small and name things by what they do. No dead code, no commented-out blocks.

## Testing

- Unit tests must run in seconds with no network.
- E2E tests hit a live stack at `TENANTRAG_URL` (default `http://localhost:8000`) and mint their own JWTs
  using `TENANTRAG_JWT_SECRET`. They create uniquely named tenants per run, so they are safe to re-run.
- Tests marked `llm` need an LLM backend; tests marked `eval` run the offline ablation harness.
- A change is not done until the relevant tests were actually run and passed.

## Sub agents

Defined in `.claude/agents/`. Delegate when the task matches:

| Agent | Use for |
|-------|---------|
| `retrieval-engineer` | implementing or changing `retrieval/` and `ingest/` modules, test-first |
| `security-auditor` | read-only review of any change touching `security/`, filters, caches or logs |
| `eval-runner` | running ablations, producing result tables and plots, checking methodology |
| `e2e-test-writer` | adding or fixing tests under `tests/e2e/` |
| `micro-committer` | splitting finished work into one-concern commits with verified messages |

Run `security-auditor` before declaring any permission-related change complete.

## Workspace Working Rules

## Autonomous Workspace Work

- Do not ask for permission before routine, in-scope reads, edits, tests, or local commits inside this repository.
- Proceed autonomously when the requested action is reversible and limited to the project.
- Platform-mandated approvals, destructive operations, secrets, publishing, pushing, and other external side effects still require the applicable safety checks.

## Micro-Commit Everything

- Make a small commit after every coherent, verified change.
- Keep one concern per commit and never mix unrelated edits.
- Use a precise commit message that states the delivered outcome.
- Do not commit failing or unverified work unless it is explicitly marked as a temporary checkpoint.

## Definition of done

1. Relevant unit and e2e tests ran and passed (state which, with the command).
2. `security-auditor` reviewed any change touching tenancy, ACLs, caches or logs.
3. Result files, if affected, were regenerated by the harness, not edited by hand.
4. Work is committed in micro-commits per the rules above.
