"""Ablation config loading and the one-change-per-step rule."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

from core.config import Settings

MODE_COMPONENTS: dict[str, tuple[str, ...]] = {
    "vector": ("dense",),
    "hybrid": ("dense", "bm25_rrf"),
    "hybrid_rerank": ("dense", "bm25_rrf", "rerank"),
    "hybrid_rerank_rewrite": ("dense", "bm25_rrf", "rerank", "rewrite"),
}

# Settings forced in --smoke runs so they work offline and finish in seconds. Smoke numbers are not results.
SMOKE_SETTINGS: dict[str, Any] = {
    "embedder": "hashing",
    "reranker": "lexical",
    "rewriter": "rules",
    "candidate_k": 50,
    "rerank_n": 50,
    "stage_timeout_s": 30.0,
}
SMOKE_BOOTSTRAP_N = 200

_NOT_INVARIANT = ("name", "description", "mode", "tenancy", "settings")  # settings are compared key by key


class ConfigError(Exception):
    """A config file is malformed, or a set of configs is not a valid one-change-per-step ablation."""


def load_config(path: str | Path) -> dict[str, Any]:
    try:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"cannot read {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: expected a mapping at the top level")
    for key in ("name", "mode", "dataset", "settings"):
        if key not in raw:
            raise ConfigError(f"{path}: missing required key {key!r}")
    if raw["mode"] not in MODE_COMPONENTS:
        raise ConfigError(f"{path}: unknown mode {raw['mode']!r}; expected one of {sorted(MODE_COMPONENTS)}")
    if not isinstance(raw["settings"], dict) or not isinstance(raw["dataset"], dict):
        raise ConfigError(f"{path}: 'settings' and 'dataset' must be mappings")

    cfg = dict(raw)
    cfg.setdefault("description", "")
    cfg.setdefault("bootstrap_n", 1000)
    tenancy = dict(cfg.get("tenancy") or {})
    tenancy.setdefault("enabled", False)
    tenancy.setdefault("n_tenants", 3)
    tenancy.setdefault("n_groups", 4)
    cfg["tenancy"] = tenancy
    return cfg


NO_QUOTA = 10**12


def settings_for(cfg: Mapping[str, Any], smoke: bool) -> Settings:
    """Build Settings for a run. Components the mode does not use are replaced by cheap stand-ins so they
    are never loaded (no API key for an unused LLM, no cross-encoder download for a vector-only run)."""
    overrides = dict(cfg["settings"])
    if smoke:
        overrides.update(SMOKE_SETTINGS)
    components = MODE_COMPONENTS[cfg["mode"]]
    if "rerank" not in components:
        overrides["reranker"] = "lexical"
    if "rewrite" not in components:
        overrides["rewriter"] = "rules"
    overrides["cache_ttl_s"] = 1e-6  # measure uncached latency and never reuse results between queries
    overrides.setdefault("max_chunks_per_tenant", NO_QUOTA)  # the quota protects a server, not an experiment
    try:
        return Settings(jwt_secret="eval-only-not-a-secret-eval-only", **overrides)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{cfg['name']}: bad settings: {exc}") from exc


def _invariants(cfg: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in cfg.items() if k not in _NOT_INVARIANT}


def validate_ablation_configs(configs: Sequence[Mapping[str, Any]]) -> None:
    """Consecutive steps must differ by exactly one component, and nothing else may differ at all."""
    if not configs:
        raise ConfigError("no configs given")
    first = configs[0]
    base = _invariants(first)
    for cfg in configs[1:]:
        base_settings, settings = first["settings"], cfg["settings"]
        changed = sorted(k for k in set(base_settings) | set(settings) if base_settings.get(k) != settings.get(k))
        if changed:
            raise ConfigError(f"{cfg['name']} changes settings {changed} relative to {first['name']}; only mode and tenancy may change")
        other = _invariants(cfg)
        diff = sorted(k for k in set(base) | set(other) if base.get(k) != other.get(k))
        if diff:
            raise ConfigError(f"{cfg['name']} differs from {first['name']} in {diff}; only mode and tenancy may change")

    for prev, cur in zip(configs, configs[1:]):
        before, after = MODE_COMPONENTS[prev["mode"]], MODE_COMPONENTS[cur["mode"]]
        mode_changed = before != after
        tenancy_changed = bool(prev["tenancy"]["enabled"]) != bool(cur["tenancy"]["enabled"])
        if mode_changed and after[: len(before)] != before or (mode_changed and len(after) != len(before) + 1):
            raise ConfigError(f"{prev['name']} -> {cur['name']}: mode must add exactly one component to the previous mode")
        if int(mode_changed) + int(tenancy_changed) != 1:
            raise ConfigError(f"{prev['name']} -> {cur['name']}: exactly one component must change per step")
        if tenancy_changed and not cur["tenancy"]["enabled"]:
            raise ConfigError(f"{cur['name']}: the permission layer can only be added, not removed")
