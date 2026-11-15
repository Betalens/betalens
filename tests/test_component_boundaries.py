from pathlib import Path
from types import SimpleNamespace

import pytest

from betalens.factor import plugins
from betalens.factor.config import ConfigError, experiment_export_settings, resolve_run_output_dir
from betalens.paths import resolve_path, runtime_directory


def test_runtime_placeholder_and_explicit_paths_are_independent_of_cwd(tmp_path, monkeypatch):
    root = tmp_path / "runtime"
    monkeypatch.setenv("BETALENS_RUNTIME_DIR", str(root))
    config = tmp_path / "research/a/factor.yaml"
    assert resolve_run_output_dir({"run": {"output_dir": "${BETALENS_RUNTIME_DIR}/runs/a"}}, config) == root / "runs/a"
    assert resolve_path("custom/results", config.parent) == config.parent / "custom/results"
    assert resolve_path(tmp_path / "absolute", config.parent) == tmp_path / "absolute"
    assert experiment_export_settings({})["store_path"] == str(root / "experiments.lmdb")
    assert not root.exists()


def test_default_runtime_uses_user_state_location(tmp_path, monkeypatch):
    monkeypatch.delenv("BETALENS_RUNTIME_DIR", raising=False)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    import os
    if os.name != "nt":
        assert runtime_directory() == tmp_path / "betalens"


def test_generic_mining_needs_no_research_provider(monkeypatch):
    monkeypatch.setattr(plugins, "entry_points", lambda **kwargs: [])
    source = {"factor_class": "custom", "factors": [{"id": "A", "module": "adapter", "parameters": {}}]}
    assert plugins.resolve_mining_config(source)["factors"]["A"]["module"] == "adapter"
    assert isinstance(source["factors"], list)
    for factors in ["all", ["A"], {"A": {"parameters": "auto"}}]:
        with pytest.raises(ConfigError, match="provider"):
            plugins.resolve_mining_config({"factor_class": "custom", "factors": factors})


def test_provider_expands_config_without_mutating_caller(monkeypatch):
    def expand(config):
        config["factors"] = {"A": {"module": "adapter", "parameters": {}}}
        return config
    provider = SimpleNamespace(load=lambda: expand)
    monkeypatch.setattr(plugins, "entry_points", lambda **kwargs: [provider])
    original = {"factor_class": "custom", "factors": "all"}
    assert plugins.resolve_mining_config(original)["factors"]["A"]["module"] == "adapter"
    assert original["factors"] == "all"
    monkeypatch.setattr(plugins, "entry_points", lambda **kwargs: [provider, provider])
    with pytest.raises(ConfigError, match="Multiple"):
        plugins.resolve_mining_config(original)


def test_export_switch_and_paths_remain_strict(tmp_path):
    for enabled in ["false", 1, None]:
        with pytest.raises(ConfigError):
            experiment_export_settings({"experiment_export": {"enabled": enabled}})
    with pytest.raises(ConfigError):
        experiment_export_settings({"experiment_export": {"unknown": 1}})
    assert experiment_export_settings({"experiment_export": {"store_path": "archive"}}, base_dir=tmp_path)["store_path"] == str(tmp_path / "archive")
