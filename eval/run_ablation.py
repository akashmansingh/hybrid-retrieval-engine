"""Command line entry point for the ablation study.

    python -m eval.run_ablation --config configs/a0.yaml          # one step
    python -m eval.run_ablation --all                              # the whole table
    python -m eval.run_ablation --all --smoke                      # offline plumbing check, not results

Exit codes: 0 ok, 2 bad config or dataset, 3 the leakage gate failed (a leaked result, no results at all, or an adversary query that errored).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from eval.configs import ConfigError, load_config, validate_ablation_configs
from eval.datasets import DatasetError
from eval.report import paired_rows, render_markdown, summary_json
from eval.runner import RunResult, leak_gate_passes, run_config

EXIT_BAD_INPUT, EXIT_LEAK = 2, 3
DEFAULT_REWRITE_CACHE = "results/rewrite_cache.json"


def _write_run(result: RunResult, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(result.metrics, indent=2), encoding="utf-8")
    per_query = {"metrics": result.per_query}
    if result.oracle_per_query is not None:
        per_query["oracle"] = result.oracle_per_query
    (out_dir / "per_query.json").write_text(json.dumps(per_query), encoding="utf-8")


def _leak_gate_failed(result: RunResult) -> bool:
    perm = result.metrics.get("permission")
    return bool(perm) and not leak_gate_passes(perm)


def _one_line(result: RunResult) -> str:
    m = result.metrics
    return (
        f"{m['name']}: mode={m['mode']} R@10={m['recall_at']['10']:.3f} MRR@10={m['mrr_at_10']:.3f} "
        f"nDCG@10={m['ndcg_at_10']:.3f} p95={m['p95_latency_ms']:.1f}ms degraded={m['degraded_queries']} failed={m['failed_queries']}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="eval.run_ablation", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--config", help="path to one config, for example configs/a0.yaml")
    which.add_argument("--all", action="store_true", help="run every config in --configs-dir and write the comparison table")
    parser.add_argument("--configs-dir", default="configs")
    parser.add_argument("--smoke", action="store_true", help="synthetic data and offline models; proves the harness runs, produces no results")
    parser.add_argument("--out", help="output directory (default results/<name> or results/ablation; results/smoke/... with --smoke)")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--rewrite-cache", default=DEFAULT_REWRITE_CACHE, help="on-disk cache of query rewrites for reproducible LLM runs")
    parser.add_argument("--dataset-path", help="optional override for dataset.path across loaded configs")
    parser.add_argument("--max-queries", type=int, help="optional override for dataset.max_queries across loaded configs")
    parser.add_argument("--embedder", help="optional override for settings.embedder across loaded configs")
    parser.add_argument("--reranker", help="optional override for settings.reranker across loaded configs")
    args = parser.parse_args(argv)

    def _apply_overrides(cfg: dict) -> dict:
        if args.dataset_path:
            cfg["dataset"] = {**cfg["dataset"], "path": args.dataset_path}
        if args.max_queries is not None:
            cfg["dataset"] = {**cfg["dataset"], "max_queries": args.max_queries}
        if args.embedder:
            cfg["settings"] = {**cfg["settings"], "embedder": args.embedder}
        if args.reranker:
            cfg["settings"] = {**cfg["settings"], "reranker": args.reranker}
        return cfg

    base = Path("results/smoke" if args.smoke else "results")
    try:
        if args.config:
            cfg = _apply_overrides(load_config(args.config))
            out = Path(args.out) if args.out else base / cfg["name"]
            result = run_config(cfg, args.seed, args.smoke, args.rewrite_cache)
            _write_run(result, out)
            print(_one_line(result))
            return EXIT_LEAK if _leak_gate_failed(result) else 0

        paths = sorted(p for p in Path(args.configs_dir).glob("*.yaml") if re.fullmatch(r"a\d+\.yaml", p.name))
        if not paths:
            raise ConfigError(f"no a*.yaml configs found in {args.configs_dir}")
        configs = [_apply_overrides(load_config(p)) for p in paths]
        validate_ablation_configs(configs)
        out = Path(args.out) if args.out else base / "ablation"
        results = []
        for cfg in configs:
            result = run_config(cfg, args.seed, args.smoke, args.rewrite_cache)
            _write_run(result, out / cfg["name"])
            print(_one_line(result), flush=True)
            results.append(result)

        n_boot = int(results[0].metrics["config"]["bootstrap_n"])
        paired = paired_rows(configs, results, n_boot=n_boot, seed=args.seed)
        (out / "ablation_table.md").write_text(render_markdown(configs, results, paired, args.smoke), encoding="utf-8")
        (out / "ablation.json").write_text(json.dumps(summary_json(configs, results, paired), indent=2), encoding="utf-8")
        print(f"wrote {out / 'ablation_table.md'}")
        return EXIT_LEAK if any(_leak_gate_failed(r) for r in results) else 0
    except (ConfigError, DatasetError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_BAD_INPUT


if __name__ == "__main__":
    raise SystemExit(main())
