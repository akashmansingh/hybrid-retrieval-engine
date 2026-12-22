"""Rerankers. A reranker only reorders the candidates it is given; it can never add new ones."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Protocol

from core.config import Settings
from retrieval.models import Chunk
from retrieval.text import content_tokens, tokenize


class Reranker(Protocol):
    name: str

    def score(self, query: str, texts: Sequence[str]) -> list[float]: ...


class LexicalReranker:
    """Offline fallback: query-term coverage plus query-bigram overlap. Not a learned model."""

    name = "lexical"

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        q = content_tokens(query)
        q_set, q_bi = set(q), set(zip(q, q[1:]))
        out: list[float] = []
        for text in texts:
            toks = tokenize(text)
            if not q_set or not toks:
                out.append(0.0)
                continue
            coverage = len(q_set & set(toks)) / len(q_set)
            bigram = len(q_bi & set(zip(toks, toks[1:]))) / len(q_bi) if q_bi else 0.0
            out.append(0.7 * coverage + 0.3 * bigram)
        return out


class CrossEncoderReranker:
    def __init__(self, model_name: str) -> None:
        from sentence_transformers import CrossEncoder  # type: ignore[import-not-found]

        self._model = CrossEncoder(model_name)
        self.name = f"cross-encoder:{model_name}"

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        return [float(s) for s in self._model.predict([(query, t) for t in texts])]


def make_reranker(settings: Settings) -> Reranker:
    if settings.reranker == "lexical":
        return LexicalReranker()
    if settings.reranker == "cross-encoder":
        return CrossEncoderReranker(settings.reranker_model)
    raise ValueError(f"unknown reranker: {settings.reranker}")


def rerank(
    reranker: Reranker,
    query: str,
    scored: Sequence[tuple[Chunk, float]],
    pool_size: int,
) -> list[tuple[Chunk, float]]:
    """Reorder the top `pool_size` candidates by reranker score and preserve the un-reranked tail below them.

    Raises ValueError on negative pool_size or malformed reranker output.
    """
    if pool_size < 0:
        raise ValueError("pool_size must be non-negative")
    if not scored or pool_size == 0:
        return list(scored)
    pool = list(scored[:pool_size])
    tail = list(scored[pool_size:])
    scores = reranker.score(query, [c.text for c, _ in pool])
    if len(scores) != len(pool) or not all(math.isfinite(s) for s in scores):
        raise ValueError("reranker returned malformed scores")
    ranked = sorted(zip(pool, scores), key=lambda item: -item[1])  # stable: ties keep fused order
    out = [(chunk, float(s)) for (chunk, _), s in ranked]
    if tail:
        floor = min(scores) - 1.0
        out.extend((chunk, float(floor - idx * 1e-6)) for idx, (chunk, _) in enumerate(tail))
    return out
