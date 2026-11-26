import numpy as np
import pytest

from core.config import Settings
from retrieval.embed import HashingEmbedder, make_embedder


def test_vectors_are_unit_length_and_deterministic():
    e = HashingEmbedder()
    a = e.embed(["refund policy thirty days", "shipping times"])
    b = e.embed(["refund policy thirty days", "shipping times"])
    assert np.allclose(np.linalg.norm(a, axis=1), 1.0, atol=1e-5)
    assert np.array_equal(a, b)
    assert a.shape == (2, e.dim)


def test_shared_words_are_more_similar_than_unrelated_text():
    e = HashingEmbedder()
    q, close, far = e.embed(["refund policy for orders", "our refund policy covers orders", "quarterly cloud server maintenance"])
    assert q @ close > q @ far


def test_rare_token_match_dominates():
    e = HashingEmbedder()
    q, with_token, without = e.embed(["zqx9f3a1b2c4d5e6", "memo zqx9f3a1b2c4d5e6 escalation", "memo escalation path"])
    assert q @ with_token > q @ without


def test_empty_text_gives_zero_vector_not_nan():
    v = HashingEmbedder().embed([""])[0]
    assert not np.isnan(v).any() and not v.any()


def test_factory():
    assert make_embedder(Settings(jwt_secret="x")).name == "hashing"
    with pytest.raises(ValueError):
        make_embedder(Settings(jwt_secret="x", embedder="nope"))
