import copy
import json
from pathlib import Path

import pytest

from core.reliability import RetrievalError
from eval import run_ablation
from eval.configs import load_config
from eval.datasets import DatasetError, make_smoke_dataset
from eval.report import paired_rows, render_markdown
from eval.runner import (
    EVAL_IDENTITY,
    QueryRun,
    RunResult,
    evaluate_queries,
    index_documents,
    leak_gate_passes,
    load_dataset,
    permission_report,
    run_config,
)
from eval.tenancy import build_tenant_world
from retrieval.pipeline import build_pipeline
from core.config import Settings

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


def cfg(name):
    return load_config(CONFIG_DIR / f"{name}.yaml")


# --- evaluate_queries --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def indexed():
    ds = make_smoke_dataset(seed=2, n_docs=60, n_queries=10)
    p = build_pipeline(Settings(jwt_secret="x", cache_ttl_s=1e-6))
    index_documents(p, ds.docs, lambda d: "eval", lambda d: ["all"])
    return p, ds


def test_evaluate_queries_scores_every_query(indexed):
    p, ds = indexed
    run = evaluate_queries(p, "hybrid", ds.queries, ds.qrels, lambda q: EVAL_IDENTITY)
    assert set(run.per_query["recall@10"]) == set(ds.queries)
    assert len(run.latencies_ms) == len(ds.queries) and min(run.latencies_ms) > 0
    assert run.failed == 0 and run.degraded == 0
    assert all(0.0 <= v <= 1.0 for v in run.per_query["mrr@10"].values())


def test_a_failing_retrieval_counts_as_a_failed_query_with_zero_scores(indexed):
    p, ds = indexed

    def broken(*a, **k):
        raise RetrievalError("down")

    original, p.search = p.search, broken
    try:
        run = evaluate_queries(p, "hybrid", ds.queries, ds.qrels, lambda q: EVAL_IDENTITY)
    finally:
        p.search = original
    assert run.failed == len(ds.queries)
    assert all(v == 0.0 for v in run.per_query["recall@10"].values())


def test_unscored_runs_still_record_what_was_returned(indexed):
    p, ds = indexed
    run = evaluate_queries(p, "vector", ds.queries, ds.qrels, lambda q: EVAL_IDENTITY, score=False)
    assert set(run.returned) == set(ds.queries) and any(run.returned.values()), "returned docs must still be recorded"
    assert all(scores == {} for scores in run.per_query.values()), "score=False must not compute metrics"


# --- datasets ----------------------------------------------------------------------------------


def test_missing_beir_folder_gives_an_actionable_error(tmp_path):
    c = cfg("a0")
    c["dataset"]["path"] = str(tmp_path / "nope")
    with pytest.raises(DatasetError, match="--smoke"):
        load_dataset(c, smoke=False, seed=1)
    c["dataset"]["name"] = "other"
    with pytest.raises(DatasetError, match="unknown dataset"):
        load_dataset(c, smoke=False, seed=1)


# --- permission report: the leak check must actually catch leaks -------------------------------


def _world_and_runs(
    inject_leak: bool, leak_to_intruder: bool = False, leak_to_outsider: bool = False, failed_adversary_queries: int = 0
):
    ds = make_smoke_dataset(seed=4, n_docs=60, n_queries=8)
    world = build_tenant_world(ds, seed=3)
    main, intruders, outsiders, oracle = QueryRun(), QueryRun(), QueryRun(), QueryRun()
    for qid in ds.queries:
        ident = world.query_identity[qid]
        legit = [d for d in sorted(ds.docs) if world.permitted(ident, d)][:3]
        main.returned[qid] = list(legit)
        intruders.returned[qid] = []
        outsiders.returned[qid] = []
        oracle.returned[qid] = list(legit)
    qid = sorted(ds.queries)[0]
    if inject_leak:
        ident = world.query_identity[qid]
        foreign = next(d for d in sorted(ds.docs) if not world.permitted(ident, d))
        main.returned[qid].append(foreign)
    if leak_to_intruder:
        victim_doc = next(d for d in sorted(ds.docs) if world.tenant_of_doc[d] == world.query_identity[qid].tenant_id)
        intruders.returned[qid] = [victim_doc]
    if leak_to_outsider:
        outsiders.returned[qid] = [next(d for d in sorted(ds.docs) if world.tenant_of_doc[d] == world.query_identity[qid].tenant_id)]
    outsiders.failed = failed_adversary_queries
    summary = {"recall_at": {"10": 0.9}, "mrr_at_10": 0.8, "p50_latency_ms": 5.0, "p95_latency_ms": 9.0}
    oracle_summary = {"recall_at": {"10": 1.0}, "mrr_at_10": 0.9, "p50_latency_ms": 4.0, "p95_latency_ms": 8.0}
    return permission_report(world, main, intruders, outsiders, oracle, summary, oracle_summary, cfg("a4"))


def test_clean_run_reports_zero_leakage_and_ratios_to_the_oracle():
    p = _world_and_runs(inject_leak=False)
    assert p["leaked_results"] == 0 and p["leakage_rate"] == 0.0 and p["total_results"] > 0
    assert p["recall_at_10_vs_oracle"] == pytest.approx(0.9) and p["mrr_at_10_vs_oracle"] == pytest.approx(0.8 / 0.9)
    assert p["p50_latency_delta_ms"] == pytest.approx(1.0)


def test_a_document_the_user_may_not_read_is_counted_as_a_leak():
    p = _world_and_runs(inject_leak=True)
    assert p["leaked_results"] == 1 and p["leaked_queries"] == 1 and p["leakage_rate"] > 0


def test_a_victim_document_returned_to_an_intruder_is_counted_as_a_leak():
    p = _world_and_runs(inject_leak=False, leak_to_intruder=True)
    assert p["intruder_leaked_results"] == 1 and p["leaked_results"] == 1


def test_a_same_tenant_document_returned_to_a_user_without_the_group_is_counted_as_a_leak():
    p = _world_and_runs(inject_leak=False, leak_to_outsider=True)
    assert p["outsider_leaked_results"] == 1 and p["leaked_results"] == 1 and p["outsider_results"] == 1


def test_errored_adversary_queries_are_counted_and_fail_the_gate_even_with_zero_leaks():
    clean = _world_and_runs(inject_leak=False)
    assert clean["adversary_failed_queries"] == 0 and leak_gate_passes(clean)
    broken = _world_and_runs(inject_leak=False, failed_adversary_queries=3)
    assert broken["leaked_results"] == 0 and broken["adversary_failed_queries"] == 3
    assert not leak_gate_passes(broken), "an outsider leg that errored out proved nothing"


def test_gate_fails_on_leaks_and_on_an_empty_run():
    assert not leak_gate_passes(_world_and_runs(inject_leak=True))
    assert not leak_gate_passes({"leaked_results": 0, "total_results": 0, "adversary_failed_queries": 0})
    # Cannot pass vacuously when main returned 0 results even if intruders returned >0.
    assert not leak_gate_passes(
        {"leaked_results": 0, "total_results": 5, "main_results": 0, "adversary_failed_queries": 0, "oracle_failed_queries": 0}
    )
    assert not leak_gate_passes(
        {"leaked_results": 0, "total_results": 5, "main_results": 5, "adversary_failed_queries": 0, "oracle_failed_queries": 1}
    )
    assert not leak_gate_passes(
        {
            "leaked_results": 0, "total_results": 5, "main_results": 5,
            "adversary_failed_queries": 0, "oracle_failed_queries": 0,
            "acl_users_audit": {"passed": False},
        }
    )


def test_clean_run_counts_every_outsider_query_and_no_outsider_results():
    p = _world_and_runs(inject_leak=False)
    assert p["outsider_queries"] == 8 and p["outsider_results"] == 0 and p["outsider_leaked_results"] == 0


# --- end to end through run_config -------------------------------------------------------------


def test_run_config_vector_and_permission_runs():
    plain = run_config(cfg("a0"), seed=3, smoke=True)
    assert plain.metrics["tenancy_enabled"] is False and "permission" not in plain.metrics
    assert plain.metrics["components"]["reranker"] == "lexical"
    assert "jwt_secret" not in json.dumps(plain.metrics)

    perm = run_config(cfg("a4"), seed=3, smoke=True)
    assert perm.metrics["permission"]["leaked_results"] == 0
    assert perm.metrics["permission"]["total_results"] > 0
    assert perm.metrics["permission"]["acl_users_audit"]["passed"] is True
    assert "adversary_degraded_queries" in perm.metrics
    assert isinstance(perm.metrics["environment"]["git_dirty"], bool)
    assert perm.oracle_per_query is not None

    reranked = run_config(cfg("a2"), seed=3, smoke=True)
    assert "pre_rerank_recall_at" in reranked.metrics


# --- report ------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def smoke_ablation():
    configs = [cfg(n) for n in ("a0", "a1", "a2", "a3", "a4")]
    results = [run_config(c, seed=3, smoke=True) for c in configs]
    return configs, results


def test_paired_rows_compare_a4_with_its_oracle_and_others_with_the_previous_step(smoke_ablation):
    configs, results = smoke_ablation
    rows = paired_rows(configs, results, n_boot=100, seed=1)
    by_step = {r["step"]: r["baseline"] for r in rows}
    assert by_step["A1"] == "A0" and by_step["A3"] == "A2"
    assert "oracle" in by_step["A4"]
    assert {r["metric"] for r in rows} == {"Recall@10", "MRR@10", "nDCG@10"}
    assert all(0 < r["p_value"] <= 1 and r["ci_low"] <= r["mean_diff"] <= r["ci_high"] for r in rows)


def test_report_marks_smoke_runs_and_shows_the_leakage_gate(smoke_ablation):
    configs, results = smoke_ablation
    paired = paired_rows(configs, results, n_boot=100, seed=1)
    md = render_markdown(configs, results, paired, smoke=True)
    assert "SMOKE RUN" in md and "Do not quote" in md
    assert "Leakage gate: PASS" in md and "outsider" in md
    assert md.count("| A") >= 5
    assert "SMOKE RUN" not in render_markdown(configs, results, paired, smoke=False)


def test_report_fails_the_gate_when_there_was_a_leak(smoke_ablation):
    configs, results = smoke_ablation
    leaky = copy.deepcopy(results)
    leaky[4].metrics["permission"]["leaked_results"] = 2
    md = render_markdown(configs, leaky, paired_rows(configs, leaky, 100, 1), smoke=False)
    assert "Leakage gate: FAIL" in md


def test_report_fails_the_gate_when_adversary_queries_errored(smoke_ablation):
    configs, results = smoke_ablation
    broken = copy.deepcopy(results)
    broken[4].metrics["permission"]["adversary_failed_queries"] = 2
    md = render_markdown(configs, broken, paired_rows(configs, broken, 100, 1), smoke=False)
    assert "Leakage gate: FAIL" in md and "2 adversary queries errored" in md


# --- command line ------------------------------------------------------------------------------


def test_cli_single_config_writes_metrics_and_per_query(tmp_path, capsys):
    code = run_ablation.main(["--config", str(CONFIG_DIR / "a1.yaml"), "--smoke", "--out", str(tmp_path), "--seed", "5"])
    assert code == 0
    metrics = json.loads((tmp_path / "metrics.json").read_text())
    assert metrics["name"] == "a1" and metrics["config"]["seed"] == 5
    assert "metrics" in json.loads((tmp_path / "per_query.json").read_text())
    assert "a1: mode=hybrid" in capsys.readouterr().out


def test_cli_all_writes_the_table_and_json(tmp_path):
    assert run_ablation.main(["--all", "--smoke", "--out", str(tmp_path)]) == 0
    assert (tmp_path / "ablation_table.md").is_file()
    data = json.loads((tmp_path / "ablation.json").read_text())
    assert [s["name"] for s in data["steps"]] == ["a0", "a1", "a2", "a3", "a4"]
    assert all((tmp_path / n / "metrics.json").is_file() for n in ("a0", "a4"))


def test_cli_bad_input_exits_2(tmp_path, capsys):
    assert run_ablation.main(["--config", str(tmp_path / "missing.yaml"), "--smoke", "--out", str(tmp_path)]) == 2
    missing_data_cfg = tmp_path / "missing_data.yaml"
    missing_data_cfg.write_text(
        (CONFIG_DIR / "a0.yaml").read_text().replace("data/scifact", str(tmp_path / "no_such_beir").replace("\\", "/"))
    )
    assert run_ablation.main(["--config", str(missing_data_cfg), "--out", str(tmp_path)]) == 2  # no BEIR data, not smoke
    assert "--smoke" in capsys.readouterr().err
    broken = tmp_path / "cfgs"
    broken.mkdir()
    for n in ("a0", "a1"):
        (broken / f"{n}.yaml").write_text((CONFIG_DIR / f"{n}.yaml").read_text())
    (broken / "a1.yaml").write_text((CONFIG_DIR / "a1.yaml").read_text().replace("chunk_words: 120", "chunk_words: 99"))
    assert run_ablation.main(["--all", "--smoke", "--configs-dir", str(broken), "--out", str(tmp_path / "o")]) == 2


def test_cli_exits_3_when_the_leak_gate_fails(tmp_path, monkeypatch):
    real = run_ablation.run_config

    def leaky(cfg_, seed, smoke, cache):
        result = real(cfg_, seed, smoke, cache)
        if "permission" in result.metrics:
            result.metrics["permission"]["leaked_results"] = 1
        return result

    monkeypatch.setattr(run_ablation, "run_config", leaky)
    assert run_ablation.main(["--config", str(CONFIG_DIR / "a4.yaml"), "--smoke", "--out", str(tmp_path)]) == 3


def test_cli_exits_3_when_adversary_queries_errored(tmp_path, monkeypatch):
    real = run_ablation.run_config

    def broken(cfg_, seed, smoke, cache):
        result = real(cfg_, seed, smoke, cache)
        if "permission" in result.metrics:
            result.metrics["permission"]["adversary_failed_queries"] = 1
        return result

    monkeypatch.setattr(run_ablation, "run_config", broken)
    assert run_ablation.main(["--config", str(CONFIG_DIR / "a4.yaml"), "--smoke", "--out", str(tmp_path)]) == 3
