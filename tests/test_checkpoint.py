"""Tests for versioned run directories and checkpoint paths."""

import builtins
import sys

import pytest
import torch
import torch.nn as nn
import yaml

import pretrainer.utils.run as run
from pretrainer.models.pca import PCATransform


def make_config(name="demo"):
    """Build a minimal configuration with an experiment name."""
    return {"experiment": name}


@pytest.fixture
def runs(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "RUNS", tmp_path)
    return tmp_path


def test_experiment_name_is_just_config_experiment():
    assert run.experiment_name(make_config("cub")) == "cub"


def test_create_version_increments_and_never_overwrites(runs):
    config = make_config("cub")
    first = run.create_version("cub")
    (runs / "cub" / first / "sentinel.txt").write_text("keep", encoding="utf-8")
    second = run.create_version("cub")
    third = run.create_version("cub")

    assert (first, second, third) == ("v001", "v002", "v003")
    assert run.list_versions("cub") == ["v001", "v002", "v003"]
    assert (runs / "cub" / first / "sentinel.txt").read_text() == "keep"
    assert (runs / "cub" / first / "artifacts" / "pca").is_dir()


def test_versioned_path_helpers(runs):
    config = make_config("cub")
    version = run.create_version("cub")

    assert run.run_dir(config, version) == runs / "cub" / version
    assert run.artifacts_dir(config, version) == runs / "cub" / version / "artifacts"
    assert run.stage_dir(config, version, "finetune", "distilled").name == "distilled"
    assert run.checkpoint_dir(config, version).name == "checkpoints"
    assert run.log_dir(config, version, "probe").name == "logs"
    assert run.best_checkpoint_path(config, version).name == "best.ckpt"
    assert run.last_checkpoint_path(config, version).name == "last.ckpt"
    assert run.knn_dir(config, version).name == "knn"
    assert run.metrics_path(config, version).name == "metrics.csv"
    assert run.pca_path(config, version).name == "pca.pt"
    assert run.run_label(config, version) == "runs/cub/v001"


def test_resolve_version_explicit_and_latest_noninteractive(runs, caplog):
    run.create_version("cub")
    run.create_version("cub")
    config = make_config("cub")

    assert run.resolve_version("cub", "v001", interactive=False) == "v001"
    assert run.resolve_version("cub", interactive=False) == "v002"


def test_resolve_version_interactive_pick(runs, monkeypatch):
    run.create_version("cub")
    run.create_version("cub")
    answers = iter(["bad", "1"])
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(builtins, "input", lambda prompt="": next(answers))

    assert run.resolve_version("cub", interactive=True) == "v001"


def test_resolve_version_interactive_enter_defaults_to_latest(runs, monkeypatch):
    run.create_version("cub")
    run.create_version("cub")
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(builtins, "input", lambda prompt="": "")

    assert run.resolve_version("cub", interactive=True) == "v002"


def test_resolve_version_missing_errors(runs):
    with pytest.raises(FileNotFoundError, match="No versions"):
        run.resolve_version("cub", interactive=False)
    with pytest.raises(FileNotFoundError, match="not found"):
        run.resolve_version("cub", "v001", interactive=False)


def test_config_snapshot_and_hparams_paths(runs):
    config = make_config("cub")
    version = run.create_version("cub")
    path = run.write_config_snapshot(config, version)

    snapshot = yaml.safe_load(path.read_text())
    assert path == run.config_path(config, version)
    assert snapshot["experiment"] == "cub"
    assert "created_at" in snapshot
    assert "git_commit" in snapshot
    assert run.hparams_path(config, version).parent == run.run_dir(config, version)


def test_load_best_checkpoint_loads_the_state(runs):
    config = make_config("cub")
    version = run.create_version("cub")
    directory = run.checkpoint_dir(config, version)
    layer = nn.Linear(2, 2)
    torch.save({"state_dict": layer.state_dict()}, directory / "best.ckpt")

    model = nn.Linear(2, 2)
    loaded = run.load_best_checkpoint(config, version, model=model)

    assert loaded is model
    for expected, actual in zip(layer.parameters(), model.parameters()):
        assert torch.equal(expected, actual)


def test_pca_is_saved_and_loaded_inside_the_version_folder(runs):
    config = make_config("cub")
    version = run.create_version("cub")
    path = run.pca_path(config, version)
    assert path.parent == runs / "cub" / version / "artifacts" / "pca"

    pca = PCATransform.fit(torch.randn(20, 4), k=2)
    pca.save(path)

    loaded = PCATransform.load(path)
    torch.testing.assert_close(loaded.mean, pca.mean)
    torch.testing.assert_close(loaded.components, pca.components)


def test_stage_outputs_share_the_same_version(runs):
    config = make_config("cub")
    version = run.create_version("cub")
    root = run.run_dir(config, version)

    paths = [
        run.checkpoint_dir(config, version, "finetune", "distilled"),
        run.log_dir(config, version, "finetune", "distilled"),
        run.checkpoint_dir(config, version, "probe"),
        run.log_dir(config, version, "probe"),
        run.knn_dir(config, version),
        run.pca_path(config, version),
    ]

    assert all(root in path.parents for path in paths)
