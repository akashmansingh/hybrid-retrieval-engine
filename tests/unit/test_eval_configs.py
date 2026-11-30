import copy
from pathlib import Path

import pytest

from eval.configs import ConfigError, load_config, settings_for, validate_ablation_configs

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"
NAMES = ["a0", "a1", "a2", "a3", "a4"]


@pytest.fixture()
def configs():
    return [load_config(CONFIG_DIR / f"{n}.yaml") for n in NAMES]


def test_shipped_configs_form_a_valid_ablation(configs):
    validate_ablation_configs(configs)
    assert [c["mode"] for c in configs] == ["vector", "hybrid", "hybrid_rerank", "hybrid_rerank_rewrite", "hybrid_rerank_rewrite"]
    assert [c["tenancy"]["enabled"] for c in configs] == [False] * 4 + [True]


def test_changing_any_shared_setting_in_one_step_is_rejected(configs):
    configs[2]["settings"]["chunk_words"] = 200
    with pytest.raises(ConfigError, match="chunk_words"):
        validate_ablation_configs(configs)


def test_changing_the_dataset_in_one_step_is_rejected(configs):
    configs[1]["dataset"]["split"] = "dev"
    with pytest.raises(ConfigError, match="dataset"):
        validate_ablation_configs(configs)


def test_skipping_a_component_is_rejected(configs):
    skipped = [configs[0], configs[2]]  # vector -> hybrid_rerank adds two components at once
    with pytest.raises(ConfigError, match="exactly one component"):
        validate_ablation_configs(skipped)


def test_a_step_that_changes_nothing_is_rejected(configs):
    with pytest.raises(ConfigError, match="exactly one component"):
        validate_ablation_configs([configs[0], copy.deepcopy(configs[0])])


def test_changing_mode_and_tenancy_together_is_rejected(configs):
    both = copy.deepcopy(configs[3])
    both["tenancy"]["enabled"] = True
    with pytest.raises(ConfigError, match="exactly one component"):
        validate_ablation_configs([configs[2], both])


def test_permission_layer_cannot_be_removed(configs):
    with pytest.raises(ConfigError, match="only be added"):
        validate_ablation_configs([configs[4], configs[3]])


def test_load_config_validates_structure(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("name: x\nmode: nonsense\ndataset: {}\nsettings: {}\n")
    with pytest.raises(ConfigError, match="unknown mode"):
        load_config(bad)
    bad.write_text("name: x\n")
    with pytest.raises(ConfigError, match="missing required key"):
        load_config(bad)
    with pytest.raises(ConfigError):
        load_config(tmp_path / "missing.yaml")


def test_unused_components_are_replaced_so_they_are_never_loaded(configs):
    vector = settings_for(configs[0], smoke=False)
    assert (vector.reranker, vector.rewriter) == ("lexical", "rules")
    rerank = settings_for(configs[2], smoke=False)
    assert (rerank.reranker, rerank.rewriter) == ("cross-encoder", "rules")
    assert settings_for(configs[3], smoke=False).reranker == "cross-encoder"


def test_smoke_forces_offline_components(configs):
    s = settings_for(configs[3], smoke=True)
    assert (s.embedder, s.reranker, s.rewriter) == ("hashing", "lexical", "rules")


def test_real_settings_keep_what_the_config_says(configs):
    s = settings_for(configs[3], smoke=False)
    assert (s.embedder, s.candidate_k, s.rerank_n, s.rrf_k) == ("sentence-transformers", 100, 50, 60)
    assert s.cache_ttl_s < 0.001, "eval must not reuse cached results"


def test_unknown_setting_is_a_config_error(configs):
    configs[0]["settings"]["bogus"] = 1
    with pytest.raises(ConfigError, match="bad settings"):
        settings_for(configs[0], smoke=False)


@pytest.mark.parametrize("smoke", [True, False])
def test_the_server_storage_quota_never_limits_an_experiment(smoke):
    settings = settings_for(load_config(CONFIG_DIR / "a0.yaml"), smoke=smoke)
    assert settings.max_chunks_per_tenant >= 10**9
