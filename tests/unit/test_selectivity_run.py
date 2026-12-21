"""Selectivity study runner, run offline against an exact-search stand-in for Qdrant."""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import httpx
import numpy as np
import pytest

from eval.configs import load_config
from eval.fake_qdrant import FakeQdrant
from eval.selectivity import (
    leak_gate_passes,
    main,
    run_selectivity,
    search_unfiltered,
    wait_until_indexed,
)
from retrieval.dense import dense_search
from retrieval.models import Chunk
from retrieval.qdrant_adapter import QdrantAdapter
from security.auth import Identity
from security.filters import pre_filter

CONFIG = "configs/s1_selectivity.yaml"
FILTERED = ("memory_exact", "qdrant_exact", "qdrant_hnsw_ef64", "qdrant_hnsw_noindex_ef64")
POST = ("post_filter_fetch10", "post_filter_fetch20")  # smoke fetch sizes; chunk_k is 20


def _chunk(i: int, tenant: str, users: set[str], groups: set[str], vec: np.ndarray) -> Chunk:
    return Chunk(
        tenant_id=tenant,
        doc_id=f"d{i}",
        chunk_id=f"d{i}#0",
        text=f"text {i}",
        acl_users=frozenset(users),
        acl_groups=frozenset(groups),
        vector=vec,
        tf=Counter(),
        length=0,
        terms=frozenset(),
    )


def test_fake_qdrant_filters_and_ranks_exactly_like_production_pre_filter_and_dense_search() -> None:
    rng = np.random.default_rng(0)
    dim, pool = 8, ["g0", "g1", "g2", "g3", "g4"]
    chunks = []
    for i in range(80):
        v = rng.normal(size=dim).astype(np.float32)
        users = {f"u{rng.integers(4)}"} if rng.random() < 0.2 else set()
        groups = set(rng.choice(pool, size=int(rng.integers(0, 3)), replace=False))  # includes empty ACLs
        chunks.append(_chunk(i, f"t{rng.integers(3)}", users, groups, v / np.linalg.norm(v)))

    adapter = QdrantAdapter("http://fake", "c", transport=FakeQdrant().transport())
    adapter.ensure_collection(dim)
    adapter.upsert_chunks(chunks)

    for _ in range(60):
        who = Identity(f"t{rng.integers(3)}", f"u{rng.integers(4)}", frozenset(rng.choice(pool, size=int(rng.integers(0, 4)), replace=False)))
        q = rng.normal(size=dim).astype(np.float32)
        q /= np.linalg.norm(q)
        for k in (5, 100):
            got = [c.chunk_id for c, _ in adapter.search(who, q, k)]
            want = [c.chunk_id for c, _ in dense_search(q, pre_filter(who, chunks), k)]
            assert got == want


def test_search_unfiltered_sends_no_filter_and_returns_doc_ids_in_rank_order() -> None:
    fake = FakeQdrant()
    adapter = QdrantAdapter("http://fake", "c", transport=fake.transport())
    adapter.ensure_collection(2)
    adapter.upsert_chunks(
        [
            _chunk(1, "t1", set(), {"g"}, np.array([1.0, 0.0], dtype=np.float32)),
            _chunk(2, "t2", set(), set(), np.array([0.8, 0.6], dtype=np.float32)),
        ]
    )
    client = httpx.Client(base_url="http://fake", transport=fake.transport())
    docs = search_unfiltered(client, "c", np.array([1.0, 0.0], dtype=np.float32), k=10, params={})
    assert docs == ["d1", "d2"]  # includes a chunk nobody may read: that is the point of the arm
    assert "filter" not in fake.search_bodies[-1]


def test_leak_gate_requires_zero_leaks_zero_probe_results_no_errors_and_some_results() -> None:
    def report(**arm: int) -> dict:
        base = {"returned_leaks": 0, "probe_results": 0, "errors": 0, "returned_results": 50}
        return {"levels": {"0.1": {"arms": {"qdrant_exact": base | arm}}}}

    assert leak_gate_passes(report())
    assert not leak_gate_passes(report(returned_leaks=1))
    assert not leak_gate_passes(report(probe_results=1))
    assert not leak_gate_passes(report(errors=1))
    assert not leak_gate_passes(report(returned_results=0))


@pytest.fixture(scope="module")
def smoke_report() -> dict:
    return run_selectivity(load_config(CONFIG), seed=13, smoke=True)


def test_smoke_run_has_the_expected_arms_at_every_level(smoke_report: dict) -> None:
    for level in smoke_report["levels"].values():
        assert set(level["arms"]) == {*FILTERED, *POST}


def test_filtered_arms_leak_nothing_and_the_gate_passes(smoke_report: dict) -> None:
    assert smoke_report["leak_gate_passed"]
    for level in smoke_report["levels"].values():
        for name in FILTERED:
            arm = level["arms"][name]
            assert arm["returned_leaks"] == 0 and arm["probe_results"] == 0 and arm["errors"] == 0


def test_exact_search_in_the_backend_matches_the_in_memory_reference(smoke_report: dict) -> None:
    for level in smoke_report["levels"].values():
        assert level["arms"]["qdrant_exact"]["overlap_at_10"] == 1.0
        assert level["arms"]["memory_exact"]["overlap_at_10"] == 1.0


def test_post_filter_is_identical_when_everything_is_readable_and_starves_results_when_little_is(smoke_report: dict) -> None:
    levels = smoke_report["levels"]
    full = levels["1.0"]["arms"]["post_filter_fetch20"]
    assert full["overlap_at_10"] == 1.0
    assert full["raw_forbidden_fraction"] == 0.0
    small = levels["0.1"]["arms"]
    assert small["post_filter_fetch20"]["mean_docs_returned"] < small["memory_exact"]["mean_docs_returned"]
    assert small["post_filter_fetch20"]["raw_forbidden_fraction"] > 0.5


def test_fetching_fewer_candidates_before_post_filtering_never_returns_more_documents(smoke_report: dict) -> None:
    for level in smoke_report["levels"].values():
        arms = level["arms"]
        assert arms["post_filter_fetch10"]["mean_docs_returned"] <= arms["post_filter_fetch20"]["mean_docs_returned"]


def test_measured_selectivity_is_reported_per_level(smoke_report: dict) -> None:
    for key, level in smoke_report["levels"].items():
        assert float(key) <= level["measured_selectivity_mean"] <= min(1.0, float(key) + 0.05)


def test_a_backend_that_ignores_the_acl_filter_fails_the_gate_even_though_nothing_rechecks_it() -> None:
    leaky = FakeQdrant(ignore_acl=True)
    report = run_selectivity(load_config(CONFIG), seed=13, smoke=True, transport=leaky.transport())
    assert not report["leak_gate_passed"]
    assert report["levels"]["0.1"]["arms"]["qdrant_exact"]["returned_leaks"] > 0
    assert report["levels"]["0.1"]["arms"]["memory_exact"]["returned_leaks"] == 0


def test_corpus_is_uploaded_in_batches_not_one_giant_request() -> None:
    fake = FakeQdrant()
    report = run_selectivity(load_config(CONFIG), seed=13, smoke=True, transport=fake.transport())
    batch = report["config"]["batch_size"]
    per_collection = math.ceil(report["config"]["n_chunks"] / batch)
    assert per_collection > 1
    assert fake.upsert_requests == 2 * per_collection  # one indexed and one un-indexed collection


def test_collections_are_removed_after_the_run() -> None:
    fake = FakeQdrant()
    run_selectivity(load_config(CONFIG), seed=13, smoke=True, transport=fake.transport())
    assert fake.collections == {}


def test_cli_smoke_run_writes_metrics_and_report_and_exits_zero(tmp_path: Path) -> None:
    code = main(["--config", CONFIG, "--smoke", "--out", str(tmp_path)])
    assert code == 0
    metrics = json.loads((tmp_path / "metrics.json").read_text())
    assert metrics["leak_gate_passed"] is True
    report = (tmp_path / "report.md").read_text()
    assert "post_filter_fetch10" in report and "qdrant_hnsw_ef64" in report


def test_cli_exits_3_when_the_gate_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import eval.selectivity as module

    leaky = FakeQdrant(ignore_acl=True)
    original = module.run_selectivity
    monkeypatch.setattr(module, "run_selectivity", lambda cfg, seed, smoke, **kw: original(cfg, seed, smoke, transport=leaky.transport()))
    assert main(["--config", CONFIG, "--smoke", "--out", str(tmp_path)]) == 3


def test_wait_until_indexed_fails_loudly_instead_of_measuring_brute_force() -> None:
    def never_indexed(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"result": {"status": "yellow", "points_count": 100, "indexed_vectors_count": 0}})

    client = httpx.Client(base_url="http://fake", transport=httpx.MockTransport(never_indexed))
    with pytest.raises(RuntimeError, match="not indexed"):
        wait_until_indexed(client, "c", timeout_s=0.05, poll_s=0.01)


def test_wait_until_indexed_returns_once_green_and_indexed() -> None:
    def ready(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"result": {"status": "green", "points_count": 100, "indexed_vectors_count": 100}})

    client = httpx.Client(base_url="http://fake", transport=httpx.MockTransport(ready))
    assert wait_until_indexed(client, "c", timeout_s=1.0)["status"] == "green"
