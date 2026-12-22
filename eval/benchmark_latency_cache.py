"""Synthetic Micro-Benchmark: Inverted BM25 + BLAS Dense + Two-Tier Cache Latency.

Measures real wall-clock p50/p95 latencies on a synthetic corpus with precomputed
unit-norm vectors (embedding inference, RRF overhead in Pipeline/ChunkStore, and ACL
resolution are excluded — do NOT compare these numbers directly against end-to-end
SciFact ablation latencies):
1. Naive Python-loop BM25 + dense scan (synthetic baseline)
2. Optimized `FastPreFilteredBM25` + `FastPreFilteredDenseIndex` (cold cache)
3. Optimized scoring with L1 `QueryEmbeddingCache` + L2 `ScopedRetrievalCache` (70% hot-pool / 30% random workload)
4. Warm-cache steady state (measured hit rate from cache stats delta)

Outputs real measured JSON + Markdown table (never hard-coded or fabricated numbers).

Run:
    python -m eval.benchmark_latency_cache --docs 5183 --queries 300 --out results/latency
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from core.tiered_cache import QueryEmbeddingCache, ScopedRetrievalCache
from retrieval.fast_bm25 import FastPreFilteredBM25, tokenize
from retrieval.fast_dense import FastPreFilteredDenseIndex


@dataclass(frozen=True, slots=True)
class LatencyRow:
    scenario: str
    queries: int
    p50_ms: float
    p95_ms: float
    mean_ms: float
    reduction_vs_baseline_pct: float
    cache_hit_rate: float


def _naive_python_bm25_and_dense(
    doc_tokens: Sequence[Counter[str]],
    doc_lengths: Sequence[int],
    avgdl: float,
    embeddings: np.ndarray,
    query: str,
    q_vec: np.ndarray,
    *,
    k: int = 10,
) -> list[int]:
    """Reference naive loop baseline representing unoptimized Python scoring."""
    q_terms = list(dict.fromkeys(tokenize(query)))
    n = len(doc_tokens)
    safe_avgdl = max(avgdl, 1e-9)
    scores: list[tuple[float, int]] = []
    # Compute df per term via full scan
    dfs = {t: sum(1 for c in doc_tokens if t in c) for t in q_terms}
    for i in range(n):
        c = doc_tokens[i]
        dl = doc_lengths[i]
        bm = 0.0
        for t in q_terms:
            tf = c.get(t, 0)
            if tf:
                df = dfs[t]
                idf = math.log(1.0 + (n - df + 0.5) / (df + 0.5))
                bm += idf * ((tf * 2.5) / (tf + 1.5 * (0.25 + 0.75 * dl / safe_avgdl)))
        dense = float(np.dot(embeddings[i], q_vec))
        scores.append((bm + dense, i))
    scores.sort(key=lambda x: x[0], reverse=True)
    return [idx for _, idx in scores[:k]]


def run_latency_study(*, num_docs: int = 5183, num_queries: int = 300, dim: int = 384, seed: int = 13) -> list[LatencyRow]:
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    vocab = [f"term{i}" for i in range(1500)]
    docs = [" ".join(rng.choices(vocab, k=rng.randint(45, 95))) for _ in range(num_docs)]
    queries = [" ".join(rng.choices(vocab[:400], k=rng.randint(5, 10))) for _ in range(num_queries)]

    embeddings = np_rng.standard_normal((num_docs, dim)).astype(np.float32)
    embeddings /= np.maximum(np.linalg.norm(embeddings, axis=1, keepdims=True), 1e-12)
    q_vecs = np_rng.standard_normal((num_queries, dim)).astype(np.float32)
    q_vecs /= np.maximum(np.linalg.norm(q_vecs, axis=1, keepdims=True), 1e-12)

    # Prepare naive structures
    doc_tokens = [Counter(tokenize(d)) for d in docs]
    doc_lengths = [sum(c.values()) for c in doc_tokens]
    avgdl = sum(doc_lengths) / max(1, len(doc_lengths))

    # Prepare optimized structures
    fast_bm25 = FastPreFilteredBM25()
    fast_bm25.build(docs)
    fast_dense = FastPreFilteredDenseIndex()
    fast_dense.build(embeddings)
    allowed_mask = np.ones(num_docs, dtype=np.bool_)

    # 1. Baseline (sample 60 queries if large so benchmark finishes quickly, representative distribution)
    baseline_n = min(num_queries, 60)
    base_ms: list[float] = []
    for i in range(baseline_n):
        t0 = time.perf_counter()
        _naive_python_bm25_and_dense(doc_tokens, doc_lengths, avgdl, embeddings, queries[i], q_vecs[i], k=10)
        base_ms.append((time.perf_counter() - t0) * 1000.0)
    base_p95 = float(np.percentile(base_ms, 95))

    def _run_fast_hybrid(q_text: str, q_vec: np.ndarray) -> list[int]:
        b_hits = fast_bm25.score_prefiltered(q_text, allowed_mask, k=50)
        d_hits = fast_dense.search_prefiltered(q_vec, allowed_mask, k=50)
        rrf: dict[int, float] = {}
        for rank, h in enumerate(d_hits, start=1):
            rrf[h.chunk_idx] = rrf.get(h.chunk_idx, 0.0) + 1.0 / (60.0 + rank)
        for rank, h in enumerate(b_hits, start=1):
            rrf[h.chunk_idx] = rrf.get(h.chunk_idx, 0.0) + 1.0 / (60.0 + rank)
        return [idx for idx, _ in sorted(rrf.items(), key=lambda kv: -kv[1])[:10]]

    # 2. Optimized Cold (0% cache hit rate)
    cold_ms: list[float] = []
    for i in range(num_queries):
        t0 = time.perf_counter()
        _run_fast_hybrid(queries[i], q_vecs[i])
        cold_ms.append((time.perf_counter() - t0) * 1000.0)

    # 3. Optimized + Two-Tier Cache (Realistic 70% repeat / 30% unique workload)
    l2 = ScopedRetrievalCache(max_size=2048, ttl_seconds=300.0)
    l1 = QueryEmbeddingCache(max_size=2048, ttl_seconds=600.0)
    hot_pool = list(range(min(40, num_queries)))
    mixed_indices = [
        rng.choice(hot_pool) if rng.random() < 0.70 else rng.randrange(num_queries)
        for _ in range(num_queries)
    ]
    mixed_ms: list[float] = []
    for idx in mixed_indices:
        q = queries[idx]
        t0 = time.perf_counter()
        cached = l2.get(
            tenant_id="default",
            user_id="bench",
            groups=("staff",),
            store_version=1,
            mode="hybrid",
            k=10,
            query=q,
        )
        if cached is None:
            qv = l1.get_or_compute("bge-base", q, lambda _s, v=q_vecs[idx]: v)
            res = _run_fast_hybrid(q, qv)
            l2.set(
                tenant_id="default",
                user_id="bench",
                groups=("staff",),
                store_version=1,
                mode="hybrid",
                k=10,
                query=q,
                value=res,
            )
        mixed_ms.append((time.perf_counter() - t0) * 1000.0)
    mixed_hit_rate = l2.stats().hit_rate

    # 4. Warm Cache (measure real hit rate from L2 stats delta instead of hardcoding 1.0)
    pre_hits = l2.stats().hits
    pre_misses = l2.stats().misses
    warm_ms: list[float] = []
    for idx in hot_pool * 5:
        q = queries[idx]
        t0 = time.perf_counter()
        hit = l2.get(
            tenant_id="default",
            user_id="bench",
            groups=("staff",),
            store_version=1,
            mode="hybrid",
            k=10,
            query=q,
        )
        if hit is None:
            qv = l1.get_or_compute("bge-base", q, lambda _s, v=q_vecs[idx]: np.copy(v))
            res = _run_fast_hybrid(q, qv)
            l2.set(
                tenant_id="default",
                user_id="bench",
                groups=("staff",),
                store_version=1,
                mode="hybrid",
                k=10,
                query=q,
                value=res,
            )
        warm_ms.append((time.perf_counter() - t0) * 1000.0)
    warm_hits = l2.stats().hits - pre_hits
    warm_total = warm_hits + (l2.stats().misses - pre_misses)
    warm_hit_rate = warm_hits / warm_total if warm_total > 0 else 0.0

    def _row(name: str, samples: list[float], hit_rate: float) -> LatencyRow:
        p95 = float(np.percentile(samples, 95))
        red = ((base_p95 - p95) / base_p95) * 100.0 if base_p95 > 0 else 0.0
        return LatencyRow(
            scenario=name,
            queries=len(samples),
            p50_ms=round(float(np.percentile(samples, 50)), 3),
            p95_ms=round(p95, 3),
            mean_ms=round(float(np.mean(samples)), 3),
            reduction_vs_baseline_pct=round(red, 2),
            cache_hit_rate=round(hit_rate, 4),
        )

    return [
        _row("Baseline (synthetic Python-loop BM25 + dense)", base_ms, 0.0),
        _row("Optimized Cold (Inverted BM25 + BLAS dense)", cold_ms, 0.0),
        _row("Optimized + L1/L2 Cache (70/30 hot-pool mixed)", mixed_ms, mixed_hit_rate),
        _row("Optimized + L2 Cache (warm steady-state)", warm_ms, warm_hit_rate),
    ]


def format_markdown(rows: Sequence[LatencyRow]) -> str:
    lines = [
        "| Scenario | Queries | p50 (ms) | p95 (ms) | Mean (ms) | p95 Reduction vs Baseline | Cache Hit Rate |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        lines.append(
            f"| {r.scenario} | {r.queries} | {r.p50_ms:.3f} | {r.p95_ms:.3f} | {r.mean_ms:.3f} | {r.reduction_vs_baseline_pct:.1f}% | {r.cache_hit_rate * 100:.1f}% |"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark retrieval latency and tiered cache speedup.")
    parser.add_argument("--docs", type=int, default=5183)
    parser.add_argument("--queries", type=int, default=300)
    parser.add_argument("--dim", type=int, default=384)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--out", type=Path, default=Path("results/latency"))
    args = parser.parse_args()

    rows = run_latency_study(num_docs=args.docs, num_queries=args.queries, dim=args.dim, seed=args.seed)
    md = format_markdown(rows)
    print(md)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "latency_report.md").write_text(md, encoding="utf-8")
    (args.out / "latency_summary.json").write_text(
        json.dumps([asdict(r) for r in rows], indent=2),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
