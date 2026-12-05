# Ablation results

Dataset: `scifact` (5183 documents, 300 queries). Seed: 13. Embedder: `sentence-transformers:BAAI/bge-base-en-v1.5`. Reranker: `lexical`. Rewriter: `RuleBasedRewriter`. Commit: `417e4b2e3df942958fbf4bec98c6106386d2f55a`.

## Retrieval quality

| Step | Mode | Recall@5 | Recall@10 | Recall@20 | Recall@50 | MRR@10 | nDCG@10 | p95 latency (ms) | QPS | Degraded queries |
|---|---|---|---|---|---|---|---|---|---|---|
| A0 | vector | 0.820 | 0.860 | 0.908 | 0.945 | 0.715 | 0.746 | 110.2 | 11.9 | 0 |
| A1 | hybrid | 0.802 | 0.855 | 0.912 | 0.950 | 0.704 | 0.735 | 314.4 | 4.0 | 0 |
| A2 | hybrid_rerank | 0.746 | 0.850 | 0.911 | 0.948 | 0.631 | 0.678 | 765.2 | 1.6 | 0 |
| A3 | hybrid_rerank_rewrite | 0.753 | 0.850 | 0.913 | 0.943 | 0.626 | 0.674 | 1009.3 | 1.3 | 0 |
| A4 + permissions | hybrid_rerank_rewrite | 0.836 | 0.922 | 0.966 | 0.980 | 0.715 | 0.764 | 661.5 | 1.7 | 0 |

Recall@K at the larger K values shows what the reranker can reach: it only reorders its candidate pool, so it can change Recall@5 and Recall@10 but never add candidates.

## 95% bootstrap confidence intervals

| Step | Recall@10 | MRR@10 | nDCG@10 |
|---|---|---|---|
| A0 | 0.860 [0.822, 0.897] | 0.715 [0.667, 0.756] | 0.746 [0.702, 0.783] |
| A1 | 0.855 [0.816, 0.891] | 0.704 [0.660, 0.746] | 0.735 [0.694, 0.774] |
| A2 | 0.850 [0.808, 0.887] | 0.631 [0.584, 0.675] | 0.678 [0.635, 0.715] |
| A3 | 0.850 [0.809, 0.887] | 0.626 [0.578, 0.669] | 0.674 [0.631, 0.712] |
| A4 | 0.922 [0.893, 0.952] | 0.715 [0.670, 0.756] | 0.764 [0.726, 0.801] |

## Paired comparison with the previous step

Difference = this step minus the baseline, on the same queries. The interval is a bootstrap 95% CI of the mean difference; p is a two-sided paired sign-flip permutation test.

| Step | Baseline | Metric | Queries | Difference | 95% CI | p |
|---|---|---|---|---|---|---|
| A1 | A0 | Recall@10 | 300 | -0.005 | [-0.039, +0.026] | 0.7780 |
| A1 | A0 | MRR@10 | 300 | -0.011 | [-0.042, +0.021] | 0.4970 |
| A1 | A0 | nDCG@10 | 300 | -0.011 | [-0.039, +0.017] | 0.4298 |
| A2 | A1 | Recall@10 | 300 | -0.005 | [-0.044, +0.032] | 0.7981 |
| A2 | A1 | MRR@10 | 300 | -0.073 | [-0.111, -0.034] | 0.0003 |
| A2 | A1 | nDCG@10 | 300 | -0.057 | [-0.092, -0.025] | 0.0008 |
| A3 | A2 | Recall@10 | 300 | +0.000 | [-0.010, +0.010] | 1.0000 |
| A3 | A2 | MRR@10 | 300 | -0.005 | [-0.014, +0.001] | 0.2346 |
| A3 | A2 | nDCG@10 | 300 | -0.004 | [-0.012, +0.002] | 0.4019 |
| A4 | unfiltered oracle (same queries and judgments) | Recall@10 | 300 | +0.073 | [+0.046, +0.105] | 0.0001 |
| A4 | unfiltered oracle (same queries and judgments) | MRR@10 | 300 | +0.108 | [+0.081, +0.138] | 0.0001 |
| A4 | unfiltered oracle (same queries and judgments) | nDCG@10 | 300 | +0.101 | [+0.078, +0.126] | 0.0001 |

## Permission layer

- **Leakage gate: PASS.** 0 leaked results out of 21527 returned (rate 0.000000), across 3 tenants and 300 intruder queries (10919 results returned to intruders, 0 leaked) and 300 outsider queries (same tenant, no group: 0 results returned, 0 leaked). Must be exactly 0.
- Recall@10 relative to the unfiltered oracle: 1.086; MRR@10 relative to the oracle: 1.178.
- p50 latency, filtered minus oracle: -182.65 ms.
- Oracle = same pipeline over all documents in one tenant with a reader of every document. The filtered index is smaller, so latency delta mixes filter cost with corpus size; compare it with that in mind. Leakage counts returned documents the asking identity may not read, including results returned to intruders from other tenants and to same-tenant users who hold no group. It must be exactly 0.

## Query rewriting impact (nDCG@10)

- Helped: 9/300, Hurt: 8/300, Unchanged: 283/300.
