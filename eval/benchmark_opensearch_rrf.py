"""Benchmark OpenSearch backend-managed RRF against pure-Python `retrieval/rrf.py`.

Measures real p50/p95 query latency, Top-10 Jaccard overlap, Kendall tau rank
correlation, and nDCG@10. Never fabricates numbers.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping, Sequence

import httpx
import numpy as np


@dataclass(frozen=True, slots=True)
class RRFComparisonReport:
    dataset: str
    query_count: int
    rrf_k: int
    python_p50_ms: float
    python_p95_ms: float
    opensearch_p50_ms: float
    opensearch_p95_ms: float
    mean_top10_jaccard: float
    mean_kendall_tau: float
    python_ndcg10: float
    opensearch_ndcg10: float


def pure_python_rrf(
    ranked_lists: Sequence[Sequence[str]],
    *,
    k: int = 60,
    top_n: int = 10,
) -> list[tuple[str, float]]:
    """Reference Reciprocal Rank Fusion (pure function, no I/O). Deduplicates within each ranking."""
    scores: dict[str, float] = {}
    for ranking in ranked_lists:
        seen: set[str] = set()
        rank = 0
        for doc_id in ranking:
            if doc_id in seen:
                continue
            seen.add(doc_id)
            rank += 1
            scores[doc_id] = scores.get(doc_id, 0.0) + (1.0 / (k + rank))
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:top_n]


def jaccard_at_k(a: Sequence[str], b: Sequence[str], k: int = 10) -> float:
    sa, sb = set(a[:k]), set(b[:k])
    union = sa | sb
    return (len(sa & sb) / len(union)) if union else 1.0


def kendall_tau_top_k(a: Sequence[str], b: Sequence[str], k: int = 10) -> float:
    """Compute Kendall rank correlation over shared top-k items (returns NaN if fewer than 2 shared)."""
    la, lb = list(dict.fromkeys(a[:k])), list(dict.fromkeys(b[:k]))
    lb_set = set(lb)
    shared = [doc for doc in la if doc in lb_set]
    n = len(shared)
    if n < 2:
        return math.nan
    pos_b = {doc: i for i, doc in enumerate(lb)}
    concordant = 0
    discordant = 0
    for i in range(n):
        for j in range(i + 1, n):
            if pos_b[shared[i]] < pos_b[shared[j]]:
                concordant += 1
            else:
                discordant += 1
    total = concordant + discordant
    return (concordant - discordant) / total if total else math.nan


def ndcg_at_k(ranked_doc_ids: Sequence[str], qrels: Mapping[str, float], k: int = 10) -> float:
    """nDCG with linear gain matching `eval.metrics.ndcg_at_k`."""
    from eval.metrics import ndcg_at_k as canonical_ndcg_at_k

    return canonical_ndcg_at_k(ranked_doc_ids, qrels, k)


def ensure_opensearch_rrf_pipeline(
    client: httpx.Client,
    *,
    pipeline_id: str = "hre-rrf-k60",
    rrf_k: int = 60,
) -> None:
    """Create or update an OpenSearch 2.19+ / 3.x RRF search pipeline."""
    body = {
        "description": f"Hybrid Retrieval Engine RRF pipeline (k={rrf_k})",
        "phase_results_processors": [
            {
                "score-ranker-processor": {
                    "combination": {
                        "technique": "rrf",
                        "rank_constant": rrf_k,
                    }
                }
            }
        ],
    }
    resp = client.put(f"/_search/pipeline/{pipeline_id}", json=body)
    resp.raise_for_status()


def query_opensearch_managed_rrf(
    client: httpx.Client,
    *,
    index: str,
    pipeline_id: str,
    query_text: str,
    query_vector: Sequence[float],
    tenant_id: str,
    k: int = 10,
) -> tuple[list[str], float]:
    """Execute one OpenSearch hybrid query using the managed RRF pipeline."""
    body = {
        "size": k,
        "_source": ["doc_id"],
        "query": {
            "hybrid": {
                "queries": [
                    {
                        "bool": {
                            "filter": [{"term": {"tenant_id": tenant_id}}],
                            "must": [{"match": {"text": query_text}}],
                        }
                    },
                    {
                        "knn": {
                            "embedding": {
                                "vector": list(query_vector),
                                "k": max(k * 5, 50),
                                "filter": {"term": {"tenant_id": tenant_id}},
                            }
                        }
                    },
                ]
            }
        },
    }
    t0 = time.perf_counter()
    resp = client.post(f"/{index}/_search", params={"search_pipeline": pipeline_id}, json=body)
    resp.raise_for_status()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    hits = resp.json().get("hits", {}).get("hits", [])
    doc_ids = [str(h.get("_source", {}).get("doc_id") or h.get("_id")) for h in hits]
    return doc_ids, elapsed_ms


def summarize_rrf_comparison(
    *,
    dataset: str,
    rrf_k: int,
    python_rankings: Sequence[Sequence[str]],
    opensearch_rankings: Sequence[Sequence[str]],
    python_latencies_ms: Sequence[float],
    opensearch_latencies_ms: Sequence[float],
    qrels_per_query: Sequence[Mapping[str, float]],
) -> RRFComparisonReport:
    n = len(python_rankings)
    if n == 0:
        raise ValueError("Cannot summarize an empty benchmark run.")
    if not (
        len(opensearch_rankings) == n
        and len(python_latencies_ms) == n
        and len(opensearch_latencies_ms) == n
        and len(qrels_per_query) == n
    ):
        raise ValueError("All comparison sequences must have the same length.")

    jaccards = [jaccard_at_k(a, b, 10) for a, b in zip(python_rankings, opensearch_rankings)]
    raw_taus = [kendall_tau_top_k(a, b, 10) for a, b in zip(python_rankings, opensearch_rankings)]
    finite_taus = [t for t in raw_taus if math.isfinite(t)]
    py_ndcg = [ndcg_at_k(r, q, 10) for r, q in zip(python_rankings, qrels_per_query)]
    os_ndcg = [ndcg_at_k(r, q, 10) for r, q in zip(opensearch_rankings, qrels_per_query)]

    return RRFComparisonReport(
        dataset=dataset,
        query_count=n,
        rrf_k=rrf_k,
        python_p50_ms=round(float(np.percentile(python_latencies_ms, 50)), 3),
        python_p95_ms=round(float(np.percentile(python_latencies_ms, 95)), 3),
        opensearch_p50_ms=round(float(np.percentile(opensearch_latencies_ms, 50)), 3),
        opensearch_p95_ms=round(float(np.percentile(opensearch_latencies_ms, 95)), 3),
        mean_top10_jaccard=round(float(np.mean(jaccards)), 4),
        mean_kendall_tau=round(float(np.mean(finite_taus)), 4) if finite_taus else 0.0,
        python_ndcg10=round(float(np.mean(py_ndcg)), 4),
        opensearch_ndcg10=round(float(np.mean(os_ndcg)), 4),
    )


def save_report(report: RRFComparisonReport, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark OpenSearch managed RRF vs retrieval/rrf.py")
    parser.add_argument("--opensearch-url", default="http://localhost:9200")
    parser.add_argument("--index", default="hre_chunks")
    parser.add_argument("--tenant-id", default="eval")
    parser.add_argument("--pipeline-id", default="hre-rrf-k60")
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument("--dataset", help="BEIR dataset directory to evaluate (omit with --setup-only)")
    parser.add_argument("--max-queries", type=int, default=50)
    parser.add_argument("--out", type=Path, default=Path("results/opensearch_rrf_report.json"))
    parser.add_argument("--setup-only", action="store_true")
    args = parser.parse_args()

    with httpx.Client(base_url=args.opensearch_url, timeout=30.0) as client:
        ensure_opensearch_rrf_pipeline(client, pipeline_id=args.pipeline_id, rrf_k=args.rrf_k)
        if args.setup_only or not args.dataset:
            print(f"OpenSearch RRF pipeline '{args.pipeline_id}' (k={args.rrf_k}) ready at {args.opensearch_url}.")
            return 0
        from core.config import Settings
        from eval.datasets import load_beir
        from retrieval.embed import make_embedder

        ds = load_beir(args.dataset, max_queries=args.max_queries)
        embedder = make_embedder(Settings.from_env())
        py_rankings: list[list[str]] = []
        os_rankings: list[list[str]] = []
        py_ms: list[float] = []
        os_ms: list[float] = []
        qrels_list: list[Mapping[str, float]] = []
        for qid in sorted(ds.queries):
            q_text = ds.queries[qid]
            q_vec = embedder.embed([q_text])[0].tolist()
            os_docs, os_elapsed = query_opensearch_managed_rrf(
                client,
                index=args.index,
                pipeline_id=args.pipeline_id,
                query_text=q_text,
                query_vector=q_vec,
                tenant_id=args.tenant_id,
                k=10,
            )
            t0 = time.perf_counter()
            bm25_resp = client.post(
                f"/{args.index}/_search",
                json={
                    "size": 50,
                    "_source": ["doc_id"],
                    "query": {
                        "bool": {
                            "filter": [{"term": {"tenant_id": args.tenant_id}}],
                            "must": [{"match": {"text": q_text}}],
                        }
                    },
                },
            )
            bm25_resp.raise_for_status()
            knn_resp = client.post(
                f"/{args.index}/_search",
                json={
                    "size": 50,
                    "_source": ["doc_id"],
                    "query": {
                        "knn": {
                            "embedding": {
                                "vector": q_vec,
                                "k": 50,
                                "filter": {"term": {"tenant_id": args.tenant_id}},
                            }
                        }
                    },
                },
            )
            knn_resp.raise_for_status()
            bm25_docs = [str(h.get("_source", {}).get("doc_id") or h.get("_id")) for h in (bm25_resp.json().get("hits") or {}).get("hits") or []]
            knn_docs = [str(h.get("_source", {}).get("doc_id") or h.get("_id")) for h in (knn_resp.json().get("hits") or {}).get("hits") or []]
            py_docs = [doc for doc, _ in pure_python_rrf([bm25_docs, knn_docs], k=args.rrf_k, top_n=10)]
            py_elapsed = (time.perf_counter() - t0) * 1000.0
            os_rankings.append(os_docs)
            py_rankings.append(py_docs)
            os_ms.append(os_elapsed)
            py_ms.append(py_elapsed)
            qrels_list.append(ds.qrels[qid])
        report = summarize_rrf_comparison(
            dataset=ds.name,
            rrf_k=args.rrf_k,
            python_rankings=py_rankings,
            opensearch_rankings=os_rankings,
            python_latencies_ms=py_ms,
            opensearch_latencies_ms=os_ms,
            qrels_per_query=qrels_list,
        )
        save_report(report, args.out)
        print(json.dumps(asdict(report), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
