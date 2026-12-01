"""Controlled embedding model comparison, kept separate from the A0-A4 pipeline ablation.

Runs the exact same dataset, chunking, seed, candidate_k, and retrieval mode across multiple embedder
configurations so embedding model changes are never confounded with hybrid search or reranking.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from core.config import Settings
from eval.configs import NO_QUOTA
from eval.datasets import Dataset
from eval.runner import EVAL_IDENTITY, evaluate_queries, index_documents, summarize
from retrieval.pipeline import build_pipeline


@dataclass(frozen=True)
class EmbedderSpec:
    label: str
    embedder: str
    embedder_model: str


def compare_embedders(
    dataset: Dataset,
    specs: Sequence[EmbedderSpec],
    mode: str = "vector",
    seed: int = 13,
    bootstrap_n: int = 1000,
    chunk_words: int = 120,
    chunk_overlap: int = 20,
    candidate_k: int = 100,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for spec in specs:
        settings = Settings(
            jwt_secret="eval-only-not-a-secret-eval-only",
            embedder=spec.embedder,
            embedder_model=spec.embedder_model,
            reranker="lexical",
            rewriter="rules",
            chunk_words=chunk_words,
            chunk_overlap=chunk_overlap,
            candidate_k=candidate_k,
            cache_ttl_s=1e-6,
            max_chunks_per_tenant=NO_QUOTA,
        )
        pipeline = build_pipeline(settings)
        index_documents(pipeline, dataset.docs, lambda d: "eval", lambda d: ["all"], f"embedder:{spec.label}")
        run = evaluate_queries(pipeline, mode, dataset.queries, dataset.qrels, lambda q: EVAL_IDENTITY)
        summary = summarize(run, n_boot=bootstrap_n, seed=seed)
        rows.append(
            {
                "label": spec.label,
                "embedder": pipeline.store.embedder.name,
                "mode": mode,
                **summary,
            }
        )
    return rows
