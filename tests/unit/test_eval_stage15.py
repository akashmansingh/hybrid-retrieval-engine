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
    assert rows[0]["provenance"]["dataset"]["n_docs"] == 40
    assert rows[0]["provenance"]["seed"] == 11
    assert "git_commit" in rows[0]["provenance"]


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


def test_all_yaml_configs_load_and_beir_zip_slip_and_rrf_helpers_are_hardened(tmp_path) -> None:
    import math
    import zipfile
    from pathlib import Path
    import pytest
    from eval.benchmark_latency_cache import run_latency_study
    from eval.benchmark_opensearch_rrf import kendall_tau_top_k, ndcg_at_k as rrf_ndcg, pure_python_rrf, summarize_rrf_comparison
    from eval.configs import load_config
    from eval.run_beir_suite import BEIR_URLS, ensure_beir_dataset

    cfg_root = Path(__file__).resolve().parents[2] / "configs"
    yaml_files = sorted(cfg_root.rglob("*.yaml"))
    assert len(yaml_files) >= 9
    for yf in yaml_files:
        assert load_config(yf)["name"]

    # Zip Slip protection in ensure_beir_dataset (mock httpx with pre-read bytes so zip_dest doesn't overwrite).
    evil_zip = tmp_path / "evil_src.zip"
    with zipfile.ZipFile(evil_zip, "w") as zf:
        zf.writestr("../escape.txt", "boom")
    evil_bytes = evil_zip.read_bytes()
    import eval.run_beir_suite as rbs

    class _FakeResp:
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False
        def raise_for_status(self):
            pass
        def iter_bytes(self, chunk_size=1024):
            yield evil_bytes

    class _FakeClient:
        def __init__(self, *a, **kw):
            pass
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False
        def stream(self, method, url):
            return _FakeResp()

    orig_client = rbs.httpx.Client
    rbs.httpx.Client = _FakeClient  # type: ignore[assignment]
    try:
        assert "scifact" in BEIR_URLS
        with pytest.raises(ValueError, match="Zip Slip"):
            ensure_beir_dataset("scifact", tmp_path)
    finally:
        rbs.httpx.Client = orig_client  # type: ignore[assignment]

    # RRF benchmark helpers: deduplicate, linear nDCG matching eval.metrics, NaN tau for <2, reject mismatched lengths.
    assert pure_python_rrf([["d1", "d1", "d2"]], k=60, top_n=2)[0][1] == pytest.approx(1.0 / 61.0)
    assert math.isnan(kendall_tau_top_k(["d1"], ["d1"], 10))
    from eval.metrics import ndcg_at_k as canon_ndcg

    assert rrf_ndcg(["d1", "d2"], {"d1": 3.0, "d2": 1.0}, 10) == pytest.approx(canon_ndcg(["d1", "d2"], {"d1": 3.0, "d2": 1.0}, 10))
    with pytest.raises(ValueError, match="same length"):
        summarize_rrf_comparison(
            dataset="x", rrf_k=60, python_rankings=[["d1"]], opensearch_rankings=[],
            python_latencies_ms=[1.0], opensearch_latencies_ms=[1.0], qrels_per_query=[{"d1": 1.0}],
        )

    # Small synthetic latency benchmark runs cleanly with zero-safe avgdl and real cache hit rate.
    rows = run_latency_study(num_docs=25, num_queries=15, dim=16, seed=1)
    assert len(rows) == 4 and 0.0 <= rows[3].cache_hit_rate <= 1.0
