# Running the ablation

The ablation has five steps, one config file each (`configs/a0.yaml` to `configs/a4.yaml`). Consecutive
steps differ by exactly one component, and `eval.configs.validate_ablation_configs` refuses to run
otherwise.

| Step | Mode | Adds |
|------|------|------|
| A0 | `vector` | dense retrieval baseline |
| A1 | `hybrid` | BM25 and reciprocal rank fusion |
| A2 | `hybrid_rerank` | cross-encoder reranking of the fused candidate pool |
| A3 | `hybrid_rerank_rewrite` | query rewriting |
| A4 | `hybrid_rerank_rewrite` + tenancy | the multi-tenant permission layer |

## 1. Check the harness works (offline, seconds)

```bash
python -m eval.run_ablation --all --smoke
```

This uses a synthetic corpus, a hashing embedder and a lexical reranker. It proves the plumbing runs end to
end and writes to `results/smoke/` (git-ignored). **Smoke numbers are not results.** The synthetic data
and the offline stand-ins are not representative: for example the lexical reranker has no IDF weighting
and can score worse than plain fusion on it.

## 2. Get a real dataset

Download a BEIR dataset (SciFact is small and a good first choice; FiQA and NFCorpus also work) from the
BEIR project and unpack it so these files exist:

```
data/scifact/corpus.jsonl
data/scifact/queries.jsonl
data/scifact/qrels/test.tsv
```

`data/` is not committed. To use another dataset or a query subset, edit the `dataset:` block, and keep it
identical across all five files.

## 3. Install the real models

```bash
pip install sentence-transformers
```

The configs use `BAAI/bge-base-en-v1.5` for embeddings and `BAAI/bge-reranker-base` as the cross-encoder
(downloaded on first use). Embedding the corpus runs once per step on CPU, so allow time for larger datasets.

## 4. Run

```bash
python -m eval.run_ablation --all          # all five steps, writes results/ablation/
python -m eval.run_ablation --config configs/a2.yaml   # one step
```

Outputs, per step in `results/ablation/<step>/`: `metrics.json` (summary, confidence intervals, config,
model names, seed, git commit) and `per_query.json` (per-query scores for paired tests). In
`results/ablation/`: `ablation_table.md` and `ablation.json`.

The table has Recall@5/10/20/50, MRR@10, nDCG@10, p95 latency, 95% bootstrap confidence intervals, a paired
comparison of each step against the previous one (bootstrap CI and a sign-flip permutation test), and for A4
the leakage gate, Recall@10 relative to an unfiltered oracle, and the latency delta.

Exit codes: `0` ok, `2` bad config or dataset, `3` the leakage gate failed.

## 5. Query rewriting with an LLM (A3 and A4)

Configs ship with `rewriter: rules` (deterministic and offline). To run the LLM rewriting experiment,
change `rewriter: llm` in **all five** files (they must stay identical) and set `ANTHROPIC_API_KEY`.
Rewrites are cached in `results/rewrite_cache.json` so reruns are cheap and reproducible. Steps that do not
use rewriting never load the LLM client.

## How to read the results honestly

- **Reranking only reorders its pool.** Compare Recall@50 between A1 and A2: it should not rise. Gains show up
  at Recall@5 and Recall@10, and in MRR and nDCG. Pool size is `rerank_n` (50).
- **Query rewriting can hurt.** Look at the A3 row of the paired table, not only the average. Rewrites help
  conversational or ambiguous queries and can dilute exact keyword queries.
- **A4 is a different scenario, not a retrieval change.** It splits the corpus into tenants with group ACLs,
  so its baseline is its own unfiltered oracle (same queries, same judgments), not A3.
- **The permission leak count must be exactly 0.** Leakage is judged against the synthetic world's own ground
  truth, independent of the pipeline's metadata, and includes results returned to intruders from other tenants and to same-tenant users who hold no group
  (outsiders), so both tenant isolation and document ACLs are exercised.
- **Check the Degraded queries column.** A reranker that timed out silently turns A2 into A1.
- Never put a number in a README or resume bullet that is not in a file under `results/` from a real run.
