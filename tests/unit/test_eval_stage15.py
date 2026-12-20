from eval.compare_embedders import EmbedderSpec, compare_embedders
from eval.datasets import load_domain_dataset, make_smoke_dataset
from eval.report import render_markdown, rewrite_impact, summary_json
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


def test_report_uses_active_components_and_includes_rewrite_impact_and_pool_caveat() -> None:
    from eval.runner import RunResult

    configs = [
        {"name": "a0", "mode": "vector", "tenancy": {"enabled": False}},
        {"name": "a2", "mode": "hybrid_rerank", "tenancy": {"enabled": False}},
        {"name": "a3", "mode": "hybrid_rerank_rewrite", "tenancy": {"enabled": False}},
        {"name": "a4", "mode": "hybrid_rerank_rewrite", "tenancy": {"enabled": True}},
    ]
    base_ci = {"recall_at_10": [0.0, 1.0], "mrr_at_10": [0.0, 1.0], "ndcg_at_10": [0.0, 1.0]}
    base_cfg = {"dataset": {"name": "d", "n_docs": 10, "n_queries": 2}, "seed": 13}
    base_env = {"git_commit": "abc"}

    def mk(name, mode, reranker, rewriter, perm=None):
        m = {
            "name": name, "mode": mode, "recall_at": {"5": 0.5, "10": 0.5, "20": 0.5, "50": 0.5},
            "mrr_at_10": 0.5, "ndcg_at_10": 0.5, "p95_latency_ms": 1.0, "throughput_qps": 10.0,
            "degraded_queries": 0, "failed_queries": 0, "ci": base_ci, "config": base_cfg,
            "components": {"embedder": "emb", "reranker": reranker, "rewriter": rewriter},
            "environment": base_env,
        }
        if perm:
            m["permission"] = perm
        return RunResult(metrics=m, per_query={"ndcg@10": {"q1": 0.5, "q2": 0.5}})

    perm = {
        "n_tenants": 3, "leaked_results": 0, "total_results": 10, "leakage_rate": 0.0,
        "intruder_queries": 2, "intruder_results": 0, "intruder_leaked_results": 0,
        "outsider_queries": 2, "outsider_results": 0, "outsider_leaked_results": 0,
        "adversary_failed_queries": 0, "recall_at_10_vs_oracle": 1.0, "mrr_at_10_vs_oracle": 1.0,
        "p50_latency_delta_ms": -5.0, "notes": "note",
    }
    results = [
        mk("a0", "vector", "lexical", "RuleBasedRewriter"),
        mk("a2", "hybrid_rerank", "cross-encoder:BAAI/bge-reranker-base", "RuleBasedRewriter"),
        mk("a3", "hybrid_rerank_rewrite", "cross-encoder:BAAI/bge-reranker-base", "LLMRewriter"),
        mk("a4", "hybrid_rerank_rewrite", "cross-encoder:BAAI/bge-reranker-base", "LLMRewriter", perm=perm),
    ]
    md = render_markdown(configs, results, [], smoke=False)
    assert "cross-encoder:BAAI/bge-reranker-base" in md
    assert "LLMRewriter" in md
    assert "smaller" in md.lower() and "pool" in md.lower()
    sj = summary_json(configs, results, [])
    assert sj["rewrite_impact"] == {"helped": 0, "hurt": 0, "unchanged": 2, "total": 2}
