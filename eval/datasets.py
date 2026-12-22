"""Datasets for the ablation: BEIR-format loader and a deterministic synthetic smoke set.

The smoke set exists to prove the harness runs end to end offline. Numbers measured on it are NOT results.
Real runs use a BEIR dataset (SciFact, FiQA, NFCorpus) downloaded locally, see docs/running-the-ablation.md.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


class DatasetError(Exception):
    """A dataset directory is missing files or is malformed."""


@dataclass(frozen=True)
class Dataset:
    name: str
    docs: dict[str, str]
    queries: dict[str, str]
    qrels: dict[str, dict[str, float]]  # query id -> {doc id: gain}, only gain > 0

    def info(self) -> dict[str, object]:
        return {"name": self.name, "n_docs": len(self.docs), "n_queries": len(self.queries)}


def _read_jsonl(path: Path) -> list[dict]:
    try:
        with path.open(encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    except (OSError, json.JSONDecodeError) as exc:
        raise DatasetError(f"cannot read {path}: {exc}") from exc


def load_beir(path: str | Path, split: str = "test", max_queries: int | None = None) -> Dataset:
    """Load a BEIR-format directory: corpus.jsonl, queries.jsonl, qrels/<split>.tsv.

    Only queries that have at least one relevant document are kept. With max_queries, the first N query ids
    in sorted order are used, so subsets are reproducible.
    """
    if max_queries is not None and max_queries < 0:
        raise DatasetError("max_queries must be non-negative")
    root = Path(path)
    qrels_path = root / "qrels" / f"{split}.tsv"
    for needed in (root / "corpus.jsonl", root / "queries.jsonl", qrels_path):
        if not needed.is_file():
            raise DatasetError(f"missing {needed}")

    docs: dict[str, str] = {}
    for row in _read_jsonl(root / "corpus.jsonl"):
        if not isinstance(row, dict) or "_id" not in row:
            raise DatasetError(f"malformed row in {root / 'corpus.jsonl'}")
        title, text = str(row.get("title") or "").strip(), str(row.get("text") or "").strip()
        body = f"{title}. {text}" if title and text else (title or text)
        if body:
            docs[str(row["_id"])] = body

    qrels: dict[str, dict[str, float]] = {}
    try:
        with qrels_path.open(encoding="utf-8") as f:
            for row in csv.DictReader(f, delimiter="\t"):
                gain = float(row["score"])
                if gain > 0 and str(row["corpus-id"]) in docs:
                    qrels.setdefault(str(row["query-id"]), {})[str(row["corpus-id"])] = gain
    except (OSError, KeyError, ValueError, TypeError, csv.Error) as exc:
        raise DatasetError(f"malformed qrels file {qrels_path}: {exc}") from exc

    all_queries: dict[str, str] = {}
    for r in _read_jsonl(root / "queries.jsonl"):
        if not isinstance(r, dict) or "_id" not in r or "text" not in r:
            raise DatasetError(f"malformed row in {root / 'queries.jsonl'}")
        all_queries[str(r["_id"])] = str(r["text"])
    wanted = sorted(q for q in qrels if q in all_queries)
    if max_queries is not None:
        wanted = wanted[:max_queries]
    if not wanted:
        raise DatasetError(f"{root} has no queries with relevant documents for split {split!r}")
    return Dataset(
        name=root.name,
        docs=docs,
        queries={q: all_queries[q] for q in wanted},
        qrels={q: qrels[q] for q in wanted},
    )


def load_domain_dataset(
    path: str | Path | None = None,
    split: str = "test",
    max_queries: int | None = None,
) -> Dataset:
    """Load the curated domain-specific evaluation set with manually judged relevant passages."""
    root = Path(path) if path is not None else Path(__file__).resolve().parents[1] / "configs" / "domain_eval"
    return load_beir(root, split=split, max_queries=max_queries)


_SYLLABLES = ["ka", "lo", "mi", "ra", "ve", "su", "ti", "no", "pe", "da", "fu", "gi"]


def _words(n: int, rng: np.random.Generator) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    while len(out) < n:
        w = "".join(rng.choice(_SYLLABLES, size=3))
        if w not in seen:
            seen.add(w)
            out.append(w)
    return out


def make_smoke_dataset(seed: int = 13, n_docs: int = 200, n_queries: int = 40) -> Dataset:
    """Synthetic corpus. Each doc has 3 signature words plus common filler; each query uses 2 of one doc's
    signature words plus filler, and that doc is its only relevant document. Deterministic in `seed`."""
    rng = np.random.default_rng(seed)
    vocab = _words(500, rng)
    common, rare = vocab[:60], vocab[60:]

    signatures: dict[str, list[str]] = {}
    docs: dict[str, str] = {}
    for i in range(n_docs):
        doc_id = f"d{i:04d}"
        sig = [str(w) for w in rng.choice(rare, size=3, replace=False)]
        signatures[doc_id] = sig
        filler = [str(w) for w in rng.choice(common, size=30)]
        words = sig * 3 + filler
        rng.shuffle(words)
        docs[doc_id] = " ".join(words)

    queries: dict[str, str] = {}
    qrels: dict[str, dict[str, float]] = {}
    targets = rng.choice(sorted(docs), size=min(n_queries, n_docs), replace=False)
    for j, doc_id in enumerate(sorted(str(t) for t in targets)):
        qid = f"q{j:04d}"
        picked = [str(w) for w in rng.choice(signatures[doc_id], size=2, replace=False)]
        filler = [str(w) for w in rng.choice(common, size=3)]
        queries[qid] = " ".join(picked + filler)
        qrels[qid] = {doc_id: 1.0}
    return Dataset("smoke", docs, queries, qrels)
