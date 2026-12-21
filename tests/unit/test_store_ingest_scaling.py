"""Ingest must scale roughly linearly with the number of documents.

Regression guard: every upsert used to rebuild whole-tenant BM25 and dense indexes that nothing searched,
which made ingesting a corpus one document at a time quadratic.
"""

from __future__ import annotations

import random
import time

from retrieval.embed import HashingEmbedder
from retrieval.store import ChunkStore

SMALL, LARGE = 100, 400  # linear growth predicts a 4x time ratio, quadratic growth predicts about 16x
MAX_RATIO = 9.0  # geometric midpoint, wide enough to absorb timer noise


def _docs(n: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    vocab = [f"w{i}" for i in range(3000)]
    return [" ".join(rng.choices(vocab, k=200)) for _ in range(n)]


def _ingest_seconds(docs: list[str]) -> float:
    store = ChunkStore(HashingEmbedder())
    started = time.perf_counter()
    for i, text in enumerate(docs):
        store.upsert("eval", f"d{i}", text, acl_groups=["all"])
    return time.perf_counter() - started


def test_ingest_time_grows_roughly_linearly_with_corpus_size() -> None:
    small = min(_ingest_seconds(_docs(SMALL, seed=s)) for s in range(3))  # best of 3 damps scheduler noise
    large = _ingest_seconds(_docs(LARGE, seed=99))
    assert large / small < MAX_RATIO, (
        f"ingesting {LARGE} docs took {large:.2f}s vs {small:.2f}s for {SMALL} docs "
        f"(ratio {large / small:.1f}x, linear is about {LARGE / SMALL:.0f}x)"
    )
