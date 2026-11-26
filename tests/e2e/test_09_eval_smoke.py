"""Offline ablation harness smoke test. Needs no running stack.

Expects: python -m eval.run_ablation --config <yaml> --smoke --out <dir> --seed <int>
which writes <dir>/metrics.json.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.eval

ROOT = Path(__file__).resolve().parents[2]
RECALL_KS = ["5", "10", "20", "50"]


def run_harness(config: str, out: Path, seed: int = 7) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [sys.executable, "-m", "eval.run_ablation", "--config", config, "--smoke", "--out", str(out), "--seed", str(seed)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert proc.returncode == 0, f"harness failed:\n{proc.stdout}\n{proc.stderr}"
    return json.loads((out / "metrics.json").read_text())


@pytest.mark.parametrize("config", ["configs/a0.yaml", "configs/a1.yaml"])
def test_harness_emits_well_formed_metrics(tmp_path, config):
    m = run_harness(config, tmp_path)

    assert set(RECALL_KS) <= set(m["recall_at"])
    for k in RECALL_KS:
        assert 0.0 <= m["recall_at"][k] <= 1.0
    assert 0.0 <= m["mrr_at_10"] <= 1.0
    assert 0.0 <= m["ndcg_at_10"] <= 1.0
    assert m["p95_latency_ms"] > 0
    assert m["config"]["seed"] == 7


def test_recall_is_monotonic_in_k(tmp_path):
    m = run_harness("configs/a0.yaml", tmp_path)
    values = [m["recall_at"][k] for k in RECALL_KS]
    assert values == sorted(values)


def test_same_seed_gives_identical_metrics(tmp_path):
    first = run_harness("configs/a1.yaml", tmp_path / "run1")
    second = run_harness("configs/a1.yaml", tmp_path / "run2")
    for key in ("recall_at", "mrr_at_10", "ndcg_at_10"):
        assert first[key] == second[key], f"{key} is not reproducible"
