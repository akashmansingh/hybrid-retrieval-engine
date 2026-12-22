"""Turn the runs of an ablation into a markdown table, paired significance tests and a machine-readable summary."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from eval.metrics import paired_comparison
from eval.runner import RunResult, leak_gate_passes

PAIRED_METRICS = (("Recall@10", "recall@10"), ("MRR@10", "mrr@10"), ("nDCG@10", "ndcg@10"))


def _aligned(a: Mapping[str, float], b: Mapping[str, float]) -> tuple[list[float], list[float]]:
    common = sorted(set(a) & set(b))
    return [a[q] for q in common], [b[q] for q in common]


def paired_rows(
    configs: Sequence[Mapping[str, Any]], results: Sequence[RunResult], n_boot: int, seed: int
) -> list[dict[str, Any]]:
    """Each step against the previous one, on identical queries. A4 is compared with its own unfiltered
    oracle instead, because its relevance judgments differ from the single-tenant runs."""
    rows: list[dict[str, Any]] = []
    for i in range(1, len(results)):
        cur = results[i]
        if configs[i]["tenancy"]["enabled"] and cur.oracle_per_query is not None:
            base_pq, base_label = cur.oracle_per_query, "unfiltered oracle (same queries and judgments)"
        else:
            base_pq, base_label = results[i - 1].per_query, configs[i - 1]["name"].upper()
        for label, key in PAIRED_METRICS:
            a, b = _aligned(base_pq[key], cur.per_query[key])
            if not a:
                continue
            rows.append(
                {"step": configs[i]["name"].upper(), "baseline": base_label, "metric": label, "n": len(a)}
                | paired_comparison(a, b, n_boot=n_boot, seed=seed)
            )
    return rows


def _fmt(x: float | None, digits: int = 3) -> str:
    return "n/a" if x is None else f"{x:.{digits}f}"


def rewrite_impact(configs: Sequence[Mapping[str, Any]], results: Sequence[RunResult]) -> dict[str, int] | None:
    """Count queries where query rewriting (hybrid_rerank_rewrite) helped vs hurt vs left unchanged vs hybrid_rerank."""
    by_mode = {cfg["mode"]: res for cfg, res in zip(configs, results) if not cfg.get("tenancy", {}).get("enabled")}
    base = by_mode.get("hybrid_rerank")
    rew = by_mode.get("hybrid_rerank_rewrite")
    if base is None or rew is None:
        return None
    a, b = _aligned(base.per_query.get("ndcg@10", {}), rew.per_query.get("ndcg@10", {}))
    helped = sum(1 for x, y in zip(a, b) if y > x + 1e-12)
    hurt = sum(1 for x, y in zip(a, b) if y < x - 1e-12)
    return {"helped": helped, "hurt": hurt, "unchanged": len(a) - helped - hurt, "total": len(a)}


def _active_component(
    results: Sequence[RunResult],
    modes: frozenset[str],
    component_key: str,
) -> str:
    for res in results:
        if res.metrics.get("mode") in modes:
            return str(res.metrics["components"][component_key])
    return str(results[0].metrics["components"][component_key])


def render_markdown(
    configs: Sequence[Mapping[str, Any]], results: Sequence[RunResult], paired: Sequence[Mapping[str, Any]], smoke: bool
) -> str:
    first = results[0].metrics
    ds, env = first["config"]["dataset"], first["environment"]
    embedder = first["components"]["embedder"]
    reranker = _active_component(results, frozenset({"hybrid_rerank", "hybrid_rerank_rewrite"}), "reranker")
    rewriter = _active_component(results, frozenset({"hybrid_rerank_rewrite"}), "rewriter")
    out = ["# Ablation results", ""]
    if smoke:
        out += [
            "> **SMOKE RUN.** Synthetic data and offline stand-in models. This only proves the harness runs end to end.",
            "> Do not quote any number below as a result.",
            "",
        ]
    out += [
        f"Dataset: `{ds['name']}` ({ds['n_docs']} documents, {ds['n_queries']} queries). Seed: {first['config']['seed']}. "
        f"Embedder: `{embedder}`. Reranker (A2+): `{reranker}`. Rewriter (A3+): `{rewriter}`. "
        f"Commit: `{env['git_commit'] or 'unknown'}`.",
        "",
        "## Retrieval quality",
        "",
        "| Step | Mode | Recall@5 | Recall@10 | Recall@20 | Recall@50 | MRR@10 | nDCG@10 | p95 latency (ms) | QPS | Degraded queries |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for cfg, res in zip(configs, results):
        m = res.metrics
        label = cfg["name"].upper() + (" + permissions" if cfg["tenancy"]["enabled"] else "")
        out.append(
            f"| {label} | {m['mode']} | " + " | ".join(_fmt(m["recall_at"][k]) for k in ("5", "10", "20", "50"))
            + f" | {_fmt(m['mrr_at_10'])} | {_fmt(m['ndcg_at_10'])} | {m['p95_latency_ms']:.1f} | {m.get('throughput_qps', 0.0):.1f} | {m['degraded_queries']} |"
        )
    out += [
        "",
        "Recall@K at the larger K values shows what the reranker can reach: it only reorders its candidate "
        "pool, so it can change Recall@5 and Recall@10 but never add candidates.",
        "",
        "## 95% bootstrap confidence intervals",
        "",
        "| Step | Recall@10 | MRR@10 | nDCG@10 |",
        "|---|---|---|---|",
    ]
    for cfg, res in zip(configs, results):
        m = res.metrics
        cells = []
        for name, value in (("recall_at_10", m["recall_at"]["10"]), ("mrr_at_10", m["mrr_at_10"]), ("ndcg_at_10", m["ndcg_at_10"])):
            lo, hi = m["ci"][name]
            cells.append(f"{_fmt(value)} [{_fmt(lo)}, {_fmt(hi)}]")
        out.append(f"| {cfg['name'].upper()} | " + " | ".join(cells) + " |")

    out += [
        "",
        "## Paired comparison with the previous step",
        "",
        "Difference = this step minus the baseline, on the same queries. The interval is a bootstrap 95% CI of "
        "the mean difference; p is a two-sided paired sign-flip permutation test.",
        "",
        "| Step | Baseline | Metric | Queries | Difference | 95% CI | p |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in paired:
        out.append(
            f"| {r['step']} | {r['baseline']} | {r['metric']} | {r['n']} | {r['mean_diff']:+.3f} | "
            f"[{r['ci_low']:+.3f}, {r['ci_high']:+.3f}] | {r['p_value']:.4f} |"
        )

    perm = next((res.metrics["permission"] for res in results if "permission" in res.metrics), None)
    if perm:
        gate = "PASS" if leak_gate_passes(perm) else "FAIL"
        errored = perm["adversary_failed_queries"]
        n_tenants = perm["n_tenants"]
        out += [
            "",
            "## Permission layer",
            "",
            f"- **Leakage gate: {gate}.** {perm['leaked_results']} leaked results out of {perm['total_results']} returned "
            f"(rate {perm['leakage_rate']:.6f}), across {n_tenants} tenants and {perm['intruder_queries']} intruder queries "
            f"({perm['intruder_results']} results returned to intruders, {perm['intruder_leaked_results']} leaked) and "
            f"{perm['outsider_queries']} outsider queries (same tenant, no group: {perm['outsider_results']} results returned, "
            f"{perm['outsider_leaked_results']} leaked). Must be exactly 0."
            + (f" **{errored} adversary queries errored, so their legs are unverified.**" if errored else ""),
            f"- Recall@10 relative to the unfiltered oracle: {_fmt(perm['recall_at_10_vs_oracle'])}; "
            f"MRR@10 relative to the oracle: {_fmt(perm['mrr_at_10_vs_oracle'])}.",
            f"- p50 latency, filtered minus oracle: {perm['p50_latency_delta_ms']:+.2f} ms "
            f"(caveat: filtered candidate pool is smaller than the unfiltered oracle across {n_tenants} tenants and group ACL filtering).",
            f"- {perm['notes']}",
        ]
    impact = rewrite_impact(configs, results)
    if impact is not None:
        out += [
            "",
            "## Query rewriting impact (nDCG@10)",
            "",
            f"- Helped: {impact['helped']}/{impact['total']}, Hurt: {impact['hurt']}/{impact['total']}, "
            f"Unchanged: {impact['unchanged']}/{impact['total']}.",
        ]

    degraded = sum(r.metrics["degraded_queries"] + r.metrics["failed_queries"] for r in results)
    if degraded:
        out += ["", f"> **Warning:** {degraded} queries ran degraded or failed. Degraded steps may not be measuring the component they claim to."]
    return "\n".join(out) + "\n"


def summary_json(configs: Sequence[Mapping[str, Any]], results: Sequence[RunResult], paired: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "steps": [r.metrics for r in results],
        "paired": list(paired),
        "rewrite_impact": rewrite_impact(configs, results),
    }
