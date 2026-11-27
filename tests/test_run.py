"""Tests for reproducibility helpers."""

import yaml

import pretrainer.utils.run as run
import torch

from pretrainer.utils.run import set_seed


def test_set_seed_enables_benchmark_when_determinism_is_not_requested(monkeypatch):
    monkeypatch.setattr(torch.backends.cudnn, "benchmark", False)
    monkeypatch.setattr(torch.backends.cudnn, "deterministic", True)

    set_seed(7)

    assert torch.backends.cudnn.benchmark is True
    assert torch.backends.cudnn.deterministic is False


def test_set_seed_disables_benchmark_for_deterministic_execution(monkeypatch):
    monkeypatch.setattr(torch.backends.cudnn, "benchmark", True)
    monkeypatch.setattr(torch.backends.cudnn, "deterministic", False)

    set_seed(7, deterministic=True)

    assert torch.backends.cudnn.benchmark is False
    assert torch.backends.cudnn.deterministic is True


def test_record_protocol_merges_into_the_config_snapshot(monkeypatch, tmp_path):
    monkeypatch.setattr(run, "RUNS", tmp_path)
    config = {"experiment": "demo"}
    version = run.create_version(config["experiment"])
    snapshot_path = run.write_config_snapshot(config, version)

    path = run.record_protocol(config, version, "cub", True, 5)

    assert path == snapshot_path
    snapshot = yaml.safe_load(snapshot_path.read_text(encoding="utf-8"))
    assert snapshot["protocol"] == {"dataset": "cub", "val_is_test": True, "shots": 5}
    assert snapshot["experiment"] == "demo"
    assert snapshot["created_at"]


def test_record_protocol_supports_null_shots(monkeypatch, tmp_path):
    monkeypatch.setattr(run, "RUNS", tmp_path)
    config = {"experiment": "demo"}
    version = run.create_version(config["experiment"])
    snapshot_path = run.write_config_snapshot(config, version)

    run.record_protocol(config, version, "dtd", False, None)

    snapshot = yaml.safe_load(snapshot_path.read_text(encoding="utf-8"))
    assert snapshot["protocol"] == {"dataset": "dtd", "val_is_test": False, "shots": None}


def test_record_protocol_ignores_a_missing_snapshot(monkeypatch, tmp_path):
    monkeypatch.setattr(run, "RUNS", tmp_path)

    assert run.record_protocol({"experiment": "demo"}, "v001", "cub", True, 5) is None
