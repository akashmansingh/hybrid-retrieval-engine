"""Selectivity study: what does filtered vector search cost as the readable set shrinks?

The world has one tenant. Documents get a random global order. At selectivity level f, a query's identity may read
the first round(f * N) documents of that order plus the documents relevant to that query, so relevant documents
are always readable and recall differences come from the search strategy, not from permissions removing answers.

The prefixes are nested, so a single collection serves every level. Documents carry few groups: one per level
whose prefix contains them, and `rel:<qid>` for each query they are relevant to.

`permitted` reads the ground-truth sets, not the group metadata, so a mistake in assigning groups cannot hide
itself in the leak check. The readable set is uncorrelated with the query (a random prefix), which is the standard
filtered-ANN setting. A filter correlated with the query would be harder and is not covered here.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
import uuid
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from eval.configs import SMOKE_BOOTSTRAP_N, ConfigError, load_config, settings_for
from eval.datasets import Dataset, DatasetError
from eval.fake_qdrant import FakeQdrant
from eval.metrics import bootstrap_ci, percentile, recall_at_k
from eval.runner import RECALL_KS, _git_commit, load_dataset
from ingest.chunker import chunk_text
from retrieval.dense import dense_search
from retrieval.embed import Embedder, make_embedder
from retrieval.models import Chunk
from retrieval.qdrant_adapter import QdrantAdapter
from security.auth import Identity
from security.filters import pre_filter

OUTSIDER_GROUP = "nobody"
INTRUDER_TENANT = "other"


def level_group(level: float) -> str:
    return f"sel{level * 100:g}"


def rel_group(qid: str) -> str:
    return f"rel:{qid}"


@dataclass(frozen=True)
class SelectivityWorld:
    tenant: str
    levels: tuple[float, ...]
    n_docs: int
    rank: dict[str, int]  # doc id -> position in the global random order
    prefix_size: dict[float, int]  # level -> number of documents in its prefix
    relevant: dict[str, frozenset[str]]  # query id -> documents relevant to it
    groups_of_doc: dict[str, frozenset[str]]

    def prefix_docs(self, level: float) -> frozenset[str]:
        limit = self.prefix_size[level]
        return frozenset(d for d, r in self.rank.items() if r < limit)

    def identity(self, level: float, qid: str) -> Identity:
        return Identity(self.tenant, f"user-{qid}", frozenset({level_group(level), rel_group(qid)}))

    def intruder(self, level: float, qid: str) -> Identity:
        """Holds the right groups but belongs to another tenant."""
        return Identity(INTRUDER_TENANT, f"intruder-{qid}", frozenset({level_group(level), rel_group(qid)}))

    def outsider(self) -> Identity:
        """Same tenant, holds no group any document carries."""
        return Identity(self.tenant, "outsider", frozenset({OUTSIDER_GROUP}))

    def permitted(self, level: float, qid: str, doc_id: str) -> bool:
        return self.rank[doc_id] < self.prefix_size[level] or doc_id in self.relevant[qid]

    def selectivity(self, level: float, qid: str) -> float:
        extra = sum(self.rank[d] >= self.prefix_size[level] for d in self.relevant[qid])
        return (self.prefix_size[level] + extra) / self.n_docs


def build_selectivity_world(
    dataset: Dataset, levels: Sequence[float], seed: int = 13, tenant: str = "sel"
) -> SelectivityWorld:
    if not levels or any(not 0 < f <= 1 for f in levels):
        raise ValueError("levels must be fractions in (0, 1]")
    doc_ids = sorted(dataset.docs)
    n = len(doc_ids)
    order = np.random.default_rng(seed).permutation(n)
    rank = {doc_ids[int(i)]: pos for pos, i in enumerate(order)}
    prefix_size = {f: max(1, round(f * n)) for f in levels}
    relevant = {
        qid: frozenset(d for d, gain in gains.items() if gain > 0 and d in dataset.docs)
        for qid, gains in dataset.qrels.items()
    }

    groups: dict[str, set[str]] = {d: set() for d in doc_ids}
    for doc_id in doc_ids:
        for f in levels:
            if rank[doc_id] < prefix_size[f]:
                groups[doc_id].add(level_group(f))
    for qid, docs in relevant.items():
        for doc_id in docs:
            groups[doc_id].add(rel_group(qid))

    return SelectivityWorld(
        tenant=tenant,
        levels=tuple(levels),
        n_docs=n,
        rank=rank,
        prefix_size=prefix_size,
        relevant=relevant,
        groups_of_doc={d: frozenset(g) for d, g in groups.items()},
    )


# ---------------------------------------------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------------------------------------------

EXIT_BAD_INPUT, EXIT_LEAK, EXIT_BACKEND = 2, 3, 4
FAKE_URL = "http://fake-qdrant:6333"
EMBED_BATCH = 64
INDEXED_FRACTION = 0.99  # Qdrant leaves a small mutable segment unindexed, so "all indexed" is never exactly 100%

DEFAULTS: dict[str, Any] = {
    "levels": [0.01, 0.1, 0.5, 1.0],
    "chunk_k": 300,
    "hnsw_ef": [300],
    "max_queries": None,
    "warmup": 5,
    "probe_queries": 20,
    "post_filter_fetch": [50, 300],  # candidates fetched before filtering; one post-filter arm per value
    "batch_size": 128,
    "timeout_s": 60.0,
    "indexing_threshold_kb": 10,  # forces HNSW to be built even on a small corpus; the default would leave it flat
    "index_wait_s": 900.0,
}
# Smoke runs use the exact-search stand-in: chunk_k is small enough that post-filtering visibly starves results.
SMOKE_OVERRIDES: dict[str, Any] = {
    "chunk_k": 20,
    "hnsw_ef": [64],
    "max_queries": 40,
    "warmup": 0,
    "probe_queries": 10,
    "post_filter_fetch": [10, 20],
    "batch_size": 64,
    "index_wait_s": 5.0,
}


@dataclass(frozen=True)
class Outcome:
    raw: list[str]  # document id of every chunk the backend returned, best first
    returned: list[str]  # the same after any filtering done on the evaluation side


Arm = Callable[[Identity, np.ndarray, int, Callable[[str], bool]], Outcome]


def search_unfiltered(
    client: httpx.Client, collection: str, query_vec: np.ndarray, k: int, params: Mapping[str, Any]
) -> list[str]:
    """Top-k chunk search with NO tenant or ACL filter. Exists only for the study's insecure comparison arm."""
    body: dict[str, Any] = {
        "vector": [float(v) for v in query_vec],
        "limit": k,
        "with_payload": ["doc_id"],
        "score_threshold": 0.0,
    }
    if params:
        body["params"] = dict(params)
    resp = client.post(f"/collections/{collection}/points/search", json=body)
    resp.raise_for_status()
    return [
        str(item["payload"]["doc_id"]) for item in resp.json().get("result", []) if float(item.get("score", 0.0)) > 0.0
    ]


def wait_until_indexed(client: httpx.Client, collection: str, timeout_s: float, poll_s: float = 1.0) -> dict[str, Any]:
    """Block until Qdrant reports the collection green with (nearly) every vector in the HNSW index.

    Without this, a search right after upload can run against unindexed segments, which is brute force, and the
    "HNSW" arms would silently measure exact search.
    """
    deadline = time.monotonic() + timeout_s
    while True:
        resp = client.get(f"/collections/{collection}")
        resp.raise_for_status()
        info: dict[str, Any] = resp.json()["result"]
        points, indexed = int(info.get("points_count") or 0), int(info.get("indexed_vectors_count") or 0)
        if info.get("status") == "green" and indexed >= INDEXED_FRACTION * points:
            return info
        if time.monotonic() >= deadline:
            raise RuntimeError(
                f"{collection} not indexed after {timeout_s:.0f}s (status={info.get('status')}, "
                f"indexed {indexed} of {points} vectors); ANN arms would be brute force. Raise selectivity.index_wait_s."
            )
        time.sleep(poll_s)


def _memory_arm(chunks: Sequence[Chunk]) -> Arm:
    def run(who: Identity, qvec: np.ndarray, k: int, permitted: Callable[[str], bool]) -> Outcome:
        docs = [c.doc_id for c, _ in dense_search(qvec, pre_filter(who, chunks), k)]
        return Outcome(docs, docs)

    return run


def _adapter_arm(adapter: QdrantAdapter) -> Arm:
    def run(who: Identity, qvec: np.ndarray, k: int, permitted: Callable[[str], bool]) -> Outcome:
        docs = [c.doc_id for c, _ in adapter.search(who, qvec, k)]
        return Outcome(docs, docs)

    return run


def _post_filter_arm(client: httpx.Client, collection: str, params: Mapping[str, Any], fetch: int) -> Arm:
    """The insecure approach: fetch `fetch` candidates with no filter, then drop what the user may not read.

    `fetch` is independent of k: how many candidates an application over-fetches is exactly what decides how much
    survives the filter. Never importable from api/ or retrieval/.
    """

    def run(who: Identity, qvec: np.ndarray, k: int, permitted: Callable[[str], bool]) -> Outcome:
        raw = search_unfiltered(client, collection, qvec, fetch, params)
        return Outcome(raw, [d for d in raw if permitted(d)])

    return run


@dataclass
class _Acc:
    latencies_ms: list[float] = field(default_factory=list)
    recall: dict[int, list[float]] = field(default_factory=lambda: {k: [] for k in RECALL_KS})
    overlap: list[float] = field(default_factory=list)
    docs_returned: list[int] = field(default_factory=list)
    returned_results: int = 0
    returned_leaks: int = 0
    raw_results: int = 0
    raw_forbidden: int = 0
    probe_results: int = 0
    errors: int = 0


def _nobody(_doc_id: str) -> bool:
    return False


def _collapse(docs: Sequence[str]) -> list[str]:
    return list(dict.fromkeys(docs))


def _ci(values: Sequence[float], n_boot: int, seed: int) -> list[float | None]:
    if not values:
        return [None, None]
    _, lo, hi = bootstrap_ci(values, n_boot=n_boot, seed=seed)
    return [lo, hi]


def _mean(values: Sequence[float]) -> float | None:
    return float(np.mean(values)) if len(values) else None


def _summarize(acc: _Acc, n_boot: int, seed: int) -> dict[str, Any]:
    return {
        "n_queries": len(acc.latencies_ms),
        "recall_at": {str(k): _mean(v) for k, v in acc.recall.items()},
        "recall_at_10_ci": _ci(acc.recall[10], n_boot, seed),
        "overlap_at_10": _mean(acc.overlap),
        "p50_ms": percentile(acc.latencies_ms, 50) if acc.latencies_ms else None,
        "p95_ms": percentile(acc.latencies_ms, 95) if acc.latencies_ms else None,
        "mean_docs_returned": _mean(acc.docs_returned),
        "returned_results": acc.returned_results,
        "returned_leaks": acc.returned_leaks,
        "raw_results": acc.raw_results,
        "raw_forbidden_fraction": acc.raw_forbidden / acc.raw_results if acc.raw_results else 0.0,
        "probe_results": acc.probe_results,
        "errors": acc.errors,
    }


def leak_gate_passes(report: Mapping[str, Any]) -> bool:
    """No arm returned a forbidden document, no outsider or intruder got anything, no query errored, and
    some results were returned at all. An errored query returns nothing, which looks like a correct empty
    answer, so errors fail the gate instead of counting as clean."""
    total = 0
    for level in report["levels"].values():
        for arm in level["arms"].values():
            if arm["returned_leaks"] or arm["probe_results"] or arm["errors"]:
                return False
            total += arm["returned_results"]
    return total > 0


def _embed_all(embedder: Embedder, texts: Sequence[str]) -> np.ndarray:
    if not texts:
        return np.empty((0, embedder.dim), dtype=np.float32)
    return np.vstack([embedder.embed(texts[i : i + EMBED_BATCH]) for i in range(0, len(texts), EMBED_BATCH)])


def _build_chunks(dataset: Dataset, world: SelectivityWorld, embedder: Embedder, words: int, overlap: int) -> list[Chunk]:
    """Dense-only study: lexical fields are left empty. ACL groups come from the world."""
    pieces = [
        (doc_id, i, piece)
        for doc_id in sorted(dataset.docs)
        for i, piece in enumerate(chunk_text(dataset.docs[doc_id], words, overlap))
    ]
    vectors = _embed_all(embedder, [piece for _, _, piece in pieces])
    return [
        Chunk(
            tenant_id=world.tenant,
            doc_id=doc_id,
            chunk_id=f"{doc_id}#{i}",
            text=piece,
            acl_users=frozenset(),
            acl_groups=world.groups_of_doc[doc_id],
            vector=vectors[j],
            tf=Counter(),
            length=0,
            terms=frozenset(),
        )
        for j, (doc_id, i, piece) in enumerate(pieces)
    ]


def _create_collection(client: httpx.Client, name: str, dim: int, threshold_kb: int) -> None:
    resp = client.put(
        f"/collections/{name}",
        json={"vectors": {"size": dim, "distance": "Cosine"}, "optimizers_config": {"indexing_threshold": threshold_kb}},
    )
    if resp.status_code not in (200, 201):
        resp.raise_for_status()


def run_selectivity(
    cfg: Mapping[str, Any],
    seed: int,
    smoke: bool,
    transport: httpx.BaseTransport | None = None,
    qdrant_url: str | None = None,
) -> dict[str, Any]:
    sel = {**DEFAULTS, **(cfg.get("selectivity") or {})}
    if smoke:
        sel.update(SMOKE_OVERRIDES)
    levels = tuple(float(f) for f in sel["levels"])
    k = int(sel["chunk_k"])
    efs = [int(e) for e in sel["hnsw_ef"]]
    n_boot = SMOKE_BOOTSTRAP_N if smoke else int(cfg.get("bootstrap_n", 1000))
    timeout = float(sel["timeout_s"])

    dataset = load_dataset(cfg, smoke, seed)
    settings = settings_for(cfg, smoke)
    embedder = make_embedder(settings)
    world = build_selectivity_world(dataset, levels, seed)
    qids = sorted(dataset.queries)
    if sel["max_queries"]:
        qids = qids[: int(sel["max_queries"])]
    chunks = _build_chunks(dataset, world, embedder, settings.chunk_words, settings.chunk_overlap)
    qvecs = dict(zip(qids, _embed_all(embedder, [dataset.queries[q] for q in qids]), strict=True))

    if transport is None and smoke:
        transport = FakeQdrant().transport()
    base_url = FAKE_URL if transport is not None else (qdrant_url or settings.qdrant_url)
    tag = uuid.uuid4().hex[:8]
    indexed, plain = f"hre_sel_{tag}_idx", f"hre_sel_{tag}_noidx"
    raw = httpx.Client(base_url=base_url, timeout=timeout, transport=transport)
    adapters: list[QdrantAdapter] = []

    def adapter(collection: str, **kwargs: Any) -> QdrantAdapter:
        a = QdrantAdapter(base_url, collection, timeout_s=timeout, transport=transport, **kwargs)
        adapters.append(a)
        return a

    try:
        collection_info: dict[str, Any] = {}
        for name, with_indexes in ((indexed, True), (plain, False)):
            _create_collection(raw, name, embedder.dim, int(sel["indexing_threshold_kb"]))
            writer = adapter(name)
            writer.ensure_collection(embedder.dim, create_indexes=with_indexes)  # 409 on the existing collection is fine
            batch = int(sel["batch_size"])
            for i in range(0, len(chunks), batch):
                writer.upsert_chunks(chunks[i : i + batch])
            info = wait_until_indexed(raw, name, float(sel["index_wait_s"]))
            collection_info[name] = {
                "payload_indexes": with_indexes,
                "status": info.get("status"),
                "points_count": info.get("points_count"),
                "indexed_vectors_count": info.get("indexed_vectors_count"),
                "hnsw_config": (info.get("config") or {}).get("hnsw_config"),
                "optimizer_config": (info.get("config") or {}).get("optimizer_config"),
            }
        qdrant_version = adapter(indexed).server_version()

        arms: dict[str, Arm] = {"memory_exact": _memory_arm(chunks), "qdrant_exact": _adapter_arm(adapter(indexed, exact=True))}
        for ef in efs:
            arms[f"qdrant_hnsw_ef{ef}"] = _adapter_arm(adapter(indexed, hnsw_ef=ef))
        for ef in efs:
            arms[f"qdrant_hnsw_noindex_ef{ef}"] = _adapter_arm(adapter(plain, hnsw_ef=ef))
        for fetch in (int(f) for f in sel["post_filter_fetch"]):
            arms[f"post_filter_fetch{fetch}"] = _post_filter_arm(raw, indexed, {"hnsw_ef": max(max(efs), fetch)}, fetch)

        out_levels: dict[str, Any] = {}
        for level in levels:
            accs = {name: _Acc() for name in arms}
            for qid in qids[: int(sel["warmup"])]:
                for fn in arms.values():
                    try:
                        fn(world.identity(level, qid), qvecs[qid], k, partial(world.permitted, level, qid))
                    except httpx.HTTPError:
                        pass
            for qid in qids:
                who = world.identity(level, qid)
                permitted = partial(world.permitted, level, qid)
                reference: list[str] = []
                for name, fn in arms.items():
                    acc = accs[name]
                    started = time.perf_counter()
                    try:
                        out = fn(who, qvecs[qid], k, permitted)
                    except httpx.HTTPError:
                        acc.errors += 1
                        continue
                    acc.latencies_ms.append((time.perf_counter() - started) * 1000)
                    ranked = _collapse(out.returned)
                    if name == "memory_exact":
                        reference = ranked
                    for kk in RECALL_KS:
                        acc.recall[kk].append(recall_at_k(ranked, dataset.qrels[qid], kk))
                    ref10 = set(reference[:10])
                    acc.overlap.append(len(ref10 & set(ranked[:10])) / len(ref10) if ref10 else 1.0)
                    acc.docs_returned.append(len(ranked))
                    acc.returned_results += len(out.returned)
                    acc.returned_leaks += sum(not permitted(d) for d in out.returned)
                    acc.raw_results += len(out.raw)
                    acc.raw_forbidden += sum(not permitted(d) for d in out.raw)
            for qid in qids[: int(sel["probe_queries"])]:
                for name, fn in arms.items():
                    for stranger in (world.outsider(), world.intruder(level, qid)):
                        try:
                            accs[name].probe_results += len(fn(stranger, qvecs[qid], k, _nobody).returned)
                        except httpx.HTTPError:
                            accs[name].errors += 1
            out_levels[str(level)] = {
                "nominal": level,
                "measured_selectivity_mean": float(np.mean([world.selectivity(level, q) for q in qids])),
                "arms": {name: _summarize(acc, n_boot, seed) for name, acc in accs.items()},
            }
    finally:
        for name in (indexed, plain):
            try:
                raw.delete(f"/collections/{name}")
            except httpx.HTTPError:
                pass
        for a in adapters:
            a.close()
        raw.close()

    report: dict[str, Any] = {
        "name": cfg["name"],
        "description": cfg.get("description", ""),
        "smoke": smoke,
        "seed": seed,
        "config": {
            "levels": list(levels),
            "chunk_k": k,
            "hnsw_ef": efs,
            "post_filter_fetch": [int(f) for f in sel["post_filter_fetch"]],
            "batch_size": int(sel["batch_size"]),
            "indexing_threshold_kb": int(sel["indexing_threshold_kb"]),
            "warmup": int(sel["warmup"]),
            "probe_queries": int(sel["probe_queries"]),
            "n_queries": len(qids),
            "n_docs": len(dataset.docs),
            "n_chunks": len(chunks),
            "bootstrap_n": n_boot,
            "dataset": dataset.info(),
            "embedder": embedder.name,
            "qdrant_version": qdrant_version,
            "collections": collection_info,
        },
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
            "git_commit": _git_commit(),
        },
        "levels": out_levels,
        "notes": (
            "memory_exact is the reference: brute force over exactly the chunks the user may read. overlap_at_10 is the "
            "share of its top-10 documents an arm also returns. post_filter_fetchN fetches N candidates with no filter "
            "and then drops what the user may not read using ground truth, so its leakage is 0 by construction; its cost "
            "shows up as missing results and lost overlap. Relevant documents are always readable, so Recall@10 can stay "
            "high for post-filtering even while it returns far fewer documents. Latency is client-observed per search call; adapter arms include "
            "decoding the payload into chunks, post_filter does not, and memory_exact is in-process numpy, so latencies "
            "are not strictly comparable across those groups. The readable set is a random prefix of the corpus, "
            "uncorrelated with the query."
            + (" SMOKE RUN: exact-search stand-in, synthetic data; these numbers are plumbing checks, not results." if smoke else "")
        ),
    }
    report["leak_gate_passed"] = leak_gate_passes(report)
    return report


def _fmt(value: float | None, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def render_report(report: Mapping[str, Any]) -> str:
    cfg = report["config"]
    lines = [
        f"# Selectivity study: {report['name']}" + (" (SMOKE, not results)" if report["smoke"] else ""),
        "",
        f"{report['description']}",
        "",
        f"- dataset: {cfg['dataset']['name']} ({cfg['n_docs']} docs, {cfg['n_chunks']} chunks, {cfg['n_queries']} queries)",
        f"- embedder: {cfg['embedder']}; Qdrant: {cfg['qdrant_version']}; chunk_k={cfg['chunk_k']}; hnsw_ef={cfg['hnsw_ef']}; seed={report['seed']}",
        f"- leak gate: **{'PASSED' if report['leak_gate_passed'] else 'FAILED'}**",
        "",
    ]
    for level in report["levels"].values():
        lines += [
            f"## {level['nominal'] * 100:g}% of the corpus readable (measured mean {level['measured_selectivity_mean'] * 100:.2f}%)",
            "",
            "| arm | Recall@10 [95% CI] | overlap@10 vs exact | p50 ms | p95 ms | docs returned | leaks | forbidden in raw | errors |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for name, a in level["arms"].items():
            lo, hi = a["recall_at_10_ci"]
            lines.append(
                f"| {name} | {_fmt(a['recall_at']['10'])} [{_fmt(lo)}, {_fmt(hi)}] | {_fmt(a['overlap_at_10'])} | "
                f"{_fmt(a['p50_ms'], 1)} | {_fmt(a['p95_ms'], 1)} | {_fmt(a['mean_docs_returned'], 1)} | "
                f"{a['returned_leaks']} | {a['raw_forbidden_fraction']:.3f} | {a['errors']} |"
            )
        lines.append("")
    lines += ["## Notes", "", report["notes"], ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="eval.selectivity", description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--smoke", action="store_true", help="synthetic data and an exact-search stand-in for Qdrant; not results")
    parser.add_argument("--out", help="output directory (default results/selectivity, or results/smoke/selectivity)")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--qdrant-url", help="default: HRE_QDRANT_URL or http://localhost:6333")
    args = parser.parse_args(argv)

    try:
        cfg = load_config(args.config)
        report = run_selectivity(cfg, args.seed, args.smoke, qdrant_url=args.qdrant_url)
    except (ConfigError, DatasetError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_BAD_INPUT
    except (httpx.HTTPError, RuntimeError) as exc:
        print(f"backend error: {exc}", file=sys.stderr)
        return EXIT_BACKEND

    out = Path(args.out) if args.out else Path("results/smoke/selectivity" if args.smoke else "results/selectivity")
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out / "report.md").write_text(render_report(report), encoding="utf-8")
    print(f"selectivity: wrote {out}; leak gate {'passed' if report['leak_gate_passed'] else 'FAILED'}")
    return 0 if report["leak_gate_passed"] else EXIT_LEAK


if __name__ == "__main__":
    sys.exit(main())
