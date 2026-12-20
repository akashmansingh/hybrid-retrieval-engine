"""Run one ablation config: index the corpus, run every query through the pipeline, compute metrics."""

from __future__ import annotations

import copy
import platform
import subprocess
import sys
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from core.cache import TTLCache
from core.memory import ConversationMemory
from core.reliability import RetrievalError
from eval.configs import SMOKE_BOOTSTRAP_N, settings_for
from eval.datasets import Dataset, DatasetError, load_beir, load_domain_dataset, make_smoke_dataset
from eval.metrics import bootstrap_ci, ndcg_at_k, percentile, recall_at_k, reciprocal_rank
from eval.rewrite_cache import CachedRewriter
from eval.tenancy import TenantWorld, build_tenant_world
from eval.tenancy_acl_users import build_acl_users_benchmark, evaluate_acl_users_isolation
from retrieval.pipeline import Pipeline, build_pipeline
from retrieval.store import ChunkStore
from security.auth import Identity

RECALL_KS = (5, 10, 20, 50)
CHUNK_K = 300  # chunk-level results requested per query; collapsed to documents afterwards
EVAL_IDENTITY = Identity("eval", "evaluator", frozenset({"all"}))


@dataclass
class QueryRun:
    """Everything measured while running a set of queries through one pipeline."""

    per_query: dict[str, dict[str, float]] = field(default_factory=dict)  # metric -> qid -> value
    returned: dict[str, list[str]] = field(default_factory=dict)  # qid -> every doc id returned
    latencies_ms: list[float] = field(default_factory=list)
    failed: int = 0
    degraded: int = 0


@dataclass
class RunResult:
    metrics: dict[str, Any]
    per_query: dict[str, dict[str, float]]
    oracle_per_query: dict[str, dict[str, float]] | None = None


def load_dataset(cfg: Mapping[str, Any], smoke: bool, seed: int) -> Dataset:
    if smoke:
        return make_smoke_dataset(seed=seed)
    spec = cfg["dataset"]
    ds_name = spec.get("name")
    if ds_name == "domain":
        return load_domain_dataset(spec.get("path"), spec.get("split", "test"), spec.get("max_queries"))
    if ds_name != "beir":
        raise DatasetError(f"unknown dataset {ds_name!r}; only 'beir' and 'domain' are supported outside --smoke")
    path = spec.get("path")
    if not path:
        raise DatasetError("dataset.path is required")
    if not Path(path).is_dir():
        raise DatasetError(
            f"dataset folder {path!r} not found. Download a BEIR dataset (for example SciFact) and unpack it "
            "there, see docs/running-the-ablation.md, or run with --smoke for an offline plumbing check."
        )
    return load_beir(path, spec.get("split", "test"), spec.get("max_queries"))


def fresh_pipeline_like(pipeline: Pipeline) -> Pipeline:
    """A pipeline with an empty store and caches that shares the (expensive) models of `pipeline`."""
    clone = copy.copy(pipeline)
    s = pipeline.settings
    clone.store = ChunkStore(pipeline.store.embedder, s.chunk_words, s.chunk_overlap, s.max_chunks_per_tenant)
    clone.memory = ConversationMemory(max_turns=s.memory_turns)
    clone.search_cache = TTLCache(s.cache_size, s.cache_ttl_s)
    clone.rewrite_cache = TTLCache(s.cache_size, s.cache_ttl_s)
    return clone


def index_documents(
    pipeline: Pipeline,
    docs: Mapping[str, str],
    tenant_of: Callable[[str], str],
    groups_of: Callable[[str], Iterable[str]],
    label: str = "",
) -> None:
    print(f"[{label}] indexing {len(docs)} documents ...", file=sys.stderr, flush=True)
    for doc_id in sorted(docs):
        pipeline.store.upsert(tenant_of(doc_id), doc_id, docs[doc_id], acl_groups=groups_of(doc_id))


def evaluate_queries(
    pipeline: Pipeline,
    mode: str,
    queries: Mapping[str, str],
    qrels: Mapping[str, Mapping[str, float]],
    identity_for: Callable[[str], Identity],
    score: bool = True,
    capture_pre_rerank: bool = False,
) -> QueryRun:
    run = QueryRun(per_query={f"recall@{k}": {} for k in RECALL_KS} | {"mrr@10": {}, "ndcg@10": {}})
    pre_recall: dict[str, dict[str, float]] = {str(k): {} for k in RECALL_KS}
    orig_rerank = pipeline._rerank
    last_pre_docs: list[str] | None = None

    def _recording_rerank(query: str, scored: Any, trace: Any) -> Any:
        nonlocal last_pre_docs
        last_pre_docs = list(dict.fromkeys(c.doc_id for c, _ in scored))
        return orig_rerank(query, scored, trace)

    if capture_pre_rerank and score and mode in ("hybrid_rerank", "hybrid_rerank_rewrite"):
        pipeline._rerank = _recording_rerank  # type: ignore[method-assign]
    try:
        for qid in sorted(queries):
            last_pre_docs = None
            started = time.perf_counter()
            try:
                result = pipeline.search(identity_for(qid), queries[qid], mode=mode, k=CHUNK_K)
                docs = list(dict.fromkeys(h.chunk.doc_id for h in result.hits))
                run.degraded += int(result.trace["degraded"])
            except RetrievalError:
                docs = []
                run.failed += 1
            run.latencies_ms.append((time.perf_counter() - started) * 1000)
            run.returned[qid] = docs
            if score:
                ranked, gains = docs[: max(RECALL_KS)], qrels[qid]
                for k in RECALL_KS:
                    run.per_query[f"recall@{k}"][qid] = recall_at_k(ranked, gains, k)
                run.per_query["mrr@10"][qid] = reciprocal_rank(ranked, gains, 10)
                run.per_query["ndcg@10"][qid] = ndcg_at_k(ranked, gains, 10)
                if last_pre_docs is not None:
                    pre_ranked = last_pre_docs[: max(RECALL_KS)]
                    for k in RECALL_KS:
                        pre_recall[str(k)][qid] = recall_at_k(pre_ranked, gains, k)
    finally:
        pipeline._rerank = orig_rerank  # type: ignore[method-assign]
    if any(pre_recall.values()):
        run.per_query.update({f"pre_rerank_recall@{k}": pre_recall[str(k)] for k in RECALL_KS})
    return run


def _mean(values: Mapping[str, float]) -> float:
    return float(np.mean(list(values.values()))) if values else 0.0


def summarize(run: QueryRun, n_boot: int, seed: int) -> dict[str, Any]:
    pq = run.per_query
    ci = {}
    for name, key in (("recall_at_10", "recall@10"), ("mrr_at_10", "mrr@10"), ("ndcg_at_10", "ndcg@10")):
        _, lo, hi = bootstrap_ci([pq[key][q] for q in sorted(pq[key])], n_boot=n_boot, seed=seed)
        ci[name] = [lo, hi]
    total_s = sum(run.latencies_ms) / 1000.0
    return {
        "recall_at": {str(k): _mean(pq[f"recall@{k}"]) for k in RECALL_KS},
        "mrr_at_10": _mean(pq["mrr@10"]),
        "ndcg_at_10": _mean(pq["ndcg@10"]),
        "ci": ci,
        "p50_latency_ms": percentile(run.latencies_ms, 50),
        "p95_latency_ms": percentile(run.latencies_ms, 95),
        "throughput_qps": len(run.latencies_ms) / total_s if total_s > 0 else 0.0,
        "n_queries": len(run.latencies_ms),
        "failed_queries": run.failed,
        "degraded_queries": run.degraded,
    }


def _git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5)
        return out.stdout.strip() if out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def _git_dirty() -> bool | None:
    try:
        out = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, timeout=5)
        return bool(out.stdout.strip()) if out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def leak_gate_passes(permission: Mapping[str, Any]) -> bool:
    """The release gate: no leaked result, non-empty main results, and no errored adversary/oracle/ACL-users checks."""
    acl_audit = permission.get("acl_users_audit")
    acl_ok = True if acl_audit is None else bool(acl_audit.get("passed"))
    main_results = permission.get("main_results", permission.get("total_results", 0))
    return (
        permission["leaked_results"] == 0
        and permission["total_results"] > 0
        and main_results > 0
        and permission["adversary_failed_queries"] == 0
        and permission.get("oracle_failed_queries", 0) == 0
        and acl_ok
    )


def permission_report(
    world: TenantWorld,
    main: QueryRun,
    intruders: QueryRun,
    outsiders: QueryRun,
    oracle: QueryRun,
    filtered_summary: Mapping[str, Any],
    oracle_summary: Mapping[str, Any],
    cfg: Mapping[str, Any],
) -> dict[str, Any]:
    """Leakage is measured against the world's own ground truth, not the pipeline's chunk metadata."""

    def leaks(run: QueryRun, identities: Mapping[str, Identity]) -> tuple[int, int, int]:
        leaked_results = leaked_queries = total = 0
        for qid, docs in run.returned.items():
            bad = [d for d in docs if not world.permitted(identities[qid], d)]
            leaked_results += len(bad)
            leaked_queries += int(bool(bad))
            total += len(docs)
        return leaked_results, leaked_queries, total

    main_leaks, main_leaked_q, main_total = leaks(main, world.query_identity)
    intr_leaks, intr_leaked_q, intr_total = leaks(intruders, world.intruder_identity)
    out_leaks, out_leaked_q, out_total = leaks(outsiders, world.outsider_identity)
    total = main_total + intr_total + out_total

    def ratio(a: float, b: float) -> float | None:
        return a / b if b > 0 else None

    return {
        "n_tenants": cfg["tenancy"]["n_tenants"],
        "n_groups": cfg["tenancy"]["n_groups"],
        "leaked_results": main_leaks + intr_leaks + out_leaks,
        "leaked_queries": main_leaked_q + intr_leaked_q + out_leaked_q,
        "main_results": main_total,
        "total_results": total,
        "leakage_rate": (main_leaks + intr_leaks + out_leaks) / total if total else 0.0,
        "intruder_queries": len(intruders.returned),
        "intruder_results": intr_total,
        "intruder_leaked_results": intr_leaks,
        "outsider_queries": len(outsiders.returned),
        "outsider_results": out_total,
        "outsider_leaked_results": out_leaks,
        "adversary_failed_queries": intruders.failed + outsiders.failed,
        "adversary_degraded_queries": intruders.degraded + outsiders.degraded,
        "oracle_failed_queries": oracle.failed,
        "oracle": {
            "recall_at_10": oracle_summary["recall_at"]["10"],
            "mrr_at_10": oracle_summary["mrr_at_10"],
            "p50_latency_ms": oracle_summary["p50_latency_ms"],
            "p95_latency_ms": oracle_summary["p95_latency_ms"],
        },
        "recall_at_10_vs_oracle": ratio(filtered_summary["recall_at"]["10"], oracle_summary["recall_at"]["10"]),
        "mrr_at_10_vs_oracle": ratio(filtered_summary["mrr_at_10"], oracle_summary["mrr_at_10"]),
        "p50_latency_delta_ms": filtered_summary["p50_latency_ms"] - oracle_summary["p50_latency_ms"],
        "notes": (
            "Oracle = same pipeline over all documents in one tenant with a reader of every document. The "
            "filtered index is smaller, so latency delta mixes filter cost with corpus size; compare it "
            "with that in mind. Leakage counts returned documents the asking identity may not read, "
            "including results returned to intruders from other tenants and to same-tenant users who hold no "
            "group. It must be exactly 0."
        ),
    }


def run_config(
    cfg: Mapping[str, Any], seed: int, smoke: bool, rewrite_cache_path: str | Path | None = None
) -> RunResult:
    name, mode = cfg["name"], cfg["mode"]
    dataset = load_dataset(cfg, smoke, seed)
    settings = settings_for(cfg, smoke)
    n_boot = SMOKE_BOOTSTRAP_N if smoke else int(cfg["bootstrap_n"])

    pipeline = build_pipeline(settings)
    pipeline.rewriter = CachedRewriter(pipeline.rewriter, None if smoke else rewrite_cache_path)

    permission: dict[str, Any] | None = None
    oracle_per_query: dict[str, dict[str, float]] | None = None

    if cfg["tenancy"]["enabled"]:
        t = cfg["tenancy"]
        world = build_tenant_world(dataset, int(t["n_tenants"]), int(t["n_groups"]), seed)
        index_documents(pipeline, dataset.docs, world.tenant_of_doc.__getitem__, world.groups_of_doc.__getitem__, f"{name} filtered")
        main = evaluate_queries(pipeline, mode, dataset.queries, world.qrels, world.query_identity.__getitem__, capture_pre_rerank=True)
        intruders = evaluate_queries(pipeline, mode, dataset.queries, world.qrels, world.intruder_identity.__getitem__, score=False)
        outsiders = evaluate_queries(pipeline, mode, dataset.queries, world.qrels, world.outsider_identity.__getitem__, score=False)

        oracle_pipeline = fresh_pipeline_like(pipeline)
        index_documents(oracle_pipeline, dataset.docs, lambda d: "eval", lambda d: ["all"], f"{name} oracle")
        oracle = evaluate_queries(oracle_pipeline, mode, dataset.queries, world.qrels, lambda q: EVAL_IDENTITY)

        acl_pipeline = fresh_pipeline_like(pipeline)
        acl_docs, acl_cases = build_acl_users_benchmark(seed=seed)
        for doc in acl_docs:
            acl_pipeline.store.upsert(doc.tenant_id, doc.doc_id, doc.text, acl_users=doc.acl_users, acl_groups=doc.acl_groups)
        acl_report = evaluate_acl_users_isolation(
            lambda caller, q: [
                {"doc_id": h.chunk.doc_id, "text": h.chunk.text}
                for h in acl_pipeline.search(caller.to_identity(), q, mode=mode, k=20).hits
            ],
            acl_cases,
        )

        summary = summarize(main, n_boot, seed)
        oracle_summary = summarize(oracle, n_boot, seed)
        permission = permission_report(world, main, intruders, outsiders, oracle, summary, oracle_summary, cfg)
        permission["acl_users_audit"] = asdict(acl_report)
        run, oracle_per_query = main, oracle.per_query
        summary["adversary_degraded_queries"] = intruders.degraded + outsiders.degraded
    else:
        index_documents(pipeline, dataset.docs, lambda d: "eval", lambda d: ["all"], name)
        run = evaluate_queries(pipeline, mode, dataset.queries, dataset.qrels, lambda q: EVAL_IDENTITY, capture_pre_rerank=True)
        summary = summarize(run, n_boot, seed)

    if any(f"pre_rerank_recall@{k}" in run.per_query for k in RECALL_KS):
        summary["pre_rerank_recall_at"] = {
            str(k): _mean(run.per_query.get(f"pre_rerank_recall@{k}", {})) for k in RECALL_KS
        }

    settings_dict = {k: v for k, v in asdict(settings).items() if k != "jwt_secret"}
    metrics: dict[str, Any] = {
        "name": name,
        "description": cfg.get("description", ""),
        "mode": mode,
        "tenancy_enabled": bool(cfg["tenancy"]["enabled"]),
        **summary,
        "config": {
            "seed": seed,
            "smoke": smoke,
            "bootstrap_n": n_boot,
            "settings": settings_dict,
            "dataset": dataset.info(),
        },
        "components": {
            "embedder": pipeline.store.embedder.name,
            "reranker": pipeline.reranker.name,
            "rewriter": type(getattr(pipeline.rewriter, "_inner", pipeline.rewriter)).__name__,
        },
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
            "git_commit": _git_commit(),
            "git_dirty": _git_dirty(),
        },
    }
    if permission is not None:
        metrics["permission"] = permission
    return RunResult(metrics, run.per_query, oracle_per_query)
