"""Embedders. The hashing embedder is deterministic and offline (tests, smoke runs) but not semantic.

Use `HRE_EMBEDDER=sentence-transformers` for real semantic embeddings.
"""

from __future__ import annotations

import zlib
from collections.abc import Sequence
from typing import Protocol

import numpy as np

from core.config import Settings
from retrieval.text import content_tokens


class Embedder(Protocol):
    name: str
    dim: int

    def embed(self, texts: Sequence[str]) -> np.ndarray: ...


class HashingEmbedder:
    """Signed feature hashing of words, word bigrams and character trigrams, L2-normalized."""

    name = "hashing"

    def __init__(self, dim: int = 2048) -> None:
        self.dim = dim

    @staticmethod
    def _features(text: str) -> list[tuple[str, float]]:
        tokens = content_tokens(text)
        feats = [(t, 1.0) for t in tokens]
        feats += [(f"{a}_{b}", 0.5) for a, b in zip(tokens, tokens[1:])]
        for t in tokens:
            padded = f"#{t}#"
            feats += [(f"c:{padded[i : i + 3]}", 0.3) for i in range(len(padded) - 2)]
        return feats

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for feat, weight in self._features(text):
                h = zlib.crc32(feat.encode())
                out[row, h % self.dim] += weight if (h >> 16) & 1 else -weight
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        np.divide(out, norms, out=out, where=norms > 0)
        return out


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str) -> None:
        from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]

        self._model = SentenceTransformer(model_name)
        self.name = f"sentence-transformers:{model_name}"
        self.dim = int(self._model.get_sentence_embedding_dimension())

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        vecs = self._model.encode(list(texts), normalize_embeddings=True)
        return np.asarray(vecs, dtype=np.float32)


def make_embedder(settings: Settings) -> Embedder:
    if settings.embedder == "hashing":
        return HashingEmbedder()
    if settings.embedder == "sentence-transformers":
        return SentenceTransformerEmbedder(settings.embedder_model)
    raise ValueError(f"unknown embedder: {settings.embedder}")
