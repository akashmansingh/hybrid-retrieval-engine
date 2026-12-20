import math

import pytest

from eval.metrics import bootstrap_ci, ndcg_at_k, paired_comparison, percentile, recall_at_k, reciprocal_rank

GAINS = {"a": 1.0, "b": 1.0, "z": 0.0}


def test_recall_counts_only_relevant_docs_in_top_k():
    assert recall_at_k(["x", "a", "y", "b"], GAINS, 2) == 0.5
    assert recall_at_k(["x", "a", "y", "b"], GAINS, 4) == 1.0
    assert recall_at_k(["x", "y"], GAINS, 10) == 0.0


def test_recall_ignores_zero_gain_docs_and_handles_no_relevant():
    assert recall_at_k(["z"], {"z": 0.0}, 5) == 0.0
    assert recall_at_k([], GAINS, 5) == 0.0


def test_recall_is_monotonic_in_k():
    ranked = ["x", "a", "y", "b", "q"]
    values = [recall_at_k(ranked, GAINS, k) for k in (1, 2, 3, 4, 5)]
    assert values == sorted(values)


def test_reciprocal_rank():
    assert reciprocal_rank(["a", "x"], GAINS) == 1.0
    assert reciprocal_rank(["x", "y", "b"], GAINS) == pytest.approx(1 / 3)
    assert reciprocal_rank(["x", "y", "b"], GAINS, k=2) == 0.0
    assert reciprocal_rank([], GAINS) == 0.0


def test_ndcg_perfect_and_by_hand():
    assert ndcg_at_k(["a", "b"], GAINS) == pytest.approx(1.0)
    # relevant doc at rank 2 only: dcg = 1/log2(3); ideal for two relevant docs = 1 + 1/log2(3)
    expected = (1 / math.log2(3)) / (1 + 1 / math.log2(3))
    assert ndcg_at_k(["x", "a"], GAINS) == pytest.approx(expected)
    assert ndcg_at_k(["x", "y"], GAINS) == 0.0
    assert ndcg_at_k(["a"], {"z": 0.0}) == 0.0


def test_ndcg_uses_graded_gain():
    graded = {"hi": 3.0, "lo": 1.0}
    better = ndcg_at_k(["hi", "lo"], graded)
    worse = ndcg_at_k(["lo", "hi"], graded)
    assert better == pytest.approx(1.0) and worse < better
    # Duplicate doc IDs in ranked must only be credited once.
    assert ndcg_at_k(["a", "a", "b"], GAINS, k=3) < 1.0


def test_percentile():
    assert percentile([1, 2, 3, 4, 5], 50) == 3
    assert percentile([10], 95) == 10
    assert percentile(list(range(101)), 95) == pytest.approx(95)
    with pytest.raises(ValueError):
        percentile([], 50)


def test_bootstrap_ci_contains_mean_and_is_reproducible():
    values = [0.0, 1.0] * 50
    mean, lo, hi = bootstrap_ci(values, n_boot=500, seed=3)
    assert mean == pytest.approx(0.5) and lo < mean < hi
    assert (mean, lo, hi) == bootstrap_ci(values, n_boot=500, seed=3)
    assert bootstrap_ci([0.7] * 20, n_boot=100)[1:] == (pytest.approx(0.7), pytest.approx(0.7))
    with pytest.raises(ValueError):
        bootstrap_ci([])
    with pytest.raises(ValueError):
        bootstrap_ci([1.0], n_boot=0)
    with pytest.raises(ValueError):
        bootstrap_ci([1.0], alpha=0.0)


def test_paired_comparison_detects_a_consistent_improvement():
    a = [0.2, 0.4, 0.3, 0.5, 0.1, 0.4, 0.3, 0.2, 0.5, 0.4] * 3
    b = [x + 0.2 for x in a]
    r = paired_comparison(a, b, seed=1)
    assert r["mean_diff"] == pytest.approx(0.2)
    assert r["ci_low"] > 0 and r["p_value"] < 0.001


def test_paired_comparison_finds_no_effect_in_pure_noise():
    import random

    rng = random.Random(5)
    a = [rng.random() for _ in range(60)]
    b = [x + rng.choice([-0.1, 0.1]) for x in a]
    r = paired_comparison(a, b, seed=1)
    assert r["p_value"] > 0.05 and r["ci_low"] < 0 < r["ci_high"]


def test_paired_comparison_identical_systems_have_p_one_and_zero_diff():
    r = paired_comparison([0.3, 0.6, 0.1], [0.3, 0.6, 0.1])
    assert r["mean_diff"] == 0 and r["p_value"] == pytest.approx(1.0)


def test_paired_comparison_validates_input():
    with pytest.raises(ValueError):
        paired_comparison([1.0], [1.0, 2.0])
    with pytest.raises(ValueError):
        paired_comparison([], [])
