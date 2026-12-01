from pathlib import Path

from eval.compare_embedders import EmbedderSpec, compare_embedders
from eval.datasets import load_domain_dataset, make_smoke_dataset
from eval.report import render_markdown, rewrite_impact
from eval.runner import evaluate_queries, index_documents, summarize, EVAL_IDENTITY
from core.config import Settings
from retrieval.pipeline import build_pipeline


def test_domain_eval_dataset_loads_in_beir_format() -> None:
    ds = load_domain_dataset()
    assert ds.name == "domain_eval"
    assert len(ds.docs) >= 8
    assert len(ds.queries) >= 4
    assert all(ds.qrels[qid] for qid in ds.queries)


def test_summarize_includes_throughput_qps() -> None:
    ds = make_smoke_dataset(seed=7, n_docs=30, n_queries=5)
    p = build_pipeline(Settings(jwt_secret="x" * 32, cache_ttl_s=1e-6))
    index_documents(p, ds.docs, lambda d: "eval", lambda d: ["all"])
    run = evaluate_queries(p, "hybrid", ds.queries, ds.qrels, lambda q: EVAL_IDENTITY)
    summary = summarize(run, n_boot=50, seed=7)
    assert summary["throughput_qps"] > 0


def test_compare_embedders_runs_controlled_comparison() -> None:
    ds = make_smoke_dataset(seed=11, n_docs=40, n_queries=8)
    rows = compare_embedders(
        ds,
        specs=[
            EmbedderSpec(label="hashing-default", embedder="hashing", embedder_model="hashing"),
        ],
        mode="vector",
        seed=11,
        bootstrap_n=50,
    )
    assert len(rows) == 1
    assert rows[0]["label"] == "hashing-default"
    assert "recall_at" in rows[0]
    assert rows[0]["throughput_qps"] > 0


def test_rewrite_impact_reports_helped_and_hurt() -> None:
    from eval.runner import RunResult

    configs = [
        {"name": "a2", "mode": "hybrid_rerank", "tenancy": {"enabled": False}},
        {"name": "a3", "mode": "hybrid_rerank_rewrite", "tenancy": {"enabled": False}},
    ]
    r2 = RunResult(metrics={}, per_query={"ndcg@10": {"q1": 0.5, "q2": 0.8, "q3": 0.4}})
    r3 = RunResult(metrics={}, per_query={"ndcg@10": {"q1": 0.9, "q2": 0.3, "q3": 0.4}})
    impact = rewrite_impact(configs, [r2, r3])
    assert impact == {"helped": 1, "hurt": 1, "unchanged": 1, "total": 3}
