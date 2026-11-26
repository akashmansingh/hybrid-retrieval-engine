import pytest

from retrieval.rrf import rrf_fuse


def test_known_scores_by_hand():
    fused = dict(rrf_fuse([["a", "b"], ["b", "c"]], k=60))
    assert fused["a"] == pytest.approx(1 / 61)
    assert fused["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert fused["c"] == pytest.approx(1 / 62)


def test_item_in_both_lists_beats_item_in_one():
    order = [i for i, _ in rrf_fuse([["x", "a"], ["y", "a"]])]
    assert order[0] == "a"


def test_ties_break_deterministically_by_id():
    assert [i for i, _ in rrf_fuse([["b"], ["a"]])] == ["a", "b"]


def test_duplicates_inside_one_list_count_once():
    assert dict(rrf_fuse([["a", "a", "a"]], k=60))["a"] == pytest.approx(1 / 61)


def test_empty_inputs():
    assert rrf_fuse([]) == []
    assert rrf_fuse([[], []]) == []


def test_invalid_k():
    with pytest.raises(ValueError):
        rrf_fuse([["a"]], k=0)
