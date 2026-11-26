"""Tests for fixed checkpoint and log paths."""

import torch
import torch.nn as nn

import pretrainer.utils.run as run


def make_config(name="demo"):
    """Build a minimal configuration with a fixed experiment name."""
    return {"experiment": name}


def test_experiment_name_adds_stage_and_init_suffixes():
    config = make_config("cub")
    assert run.experiment_name(config) == "cub"
    assert run.experiment_name(config, stage="finetune", init="distilled") == (
        "cub_finetune_distilled"
    )
    assert run.experiment_name(config, stage="finetune", init="random") == (
        "cub_finetune_random"
    )
    assert run.experiment_name(config, stage="probe") == "cub_probe"


def test_checkpoint_and_log_dirs_are_fixed(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "OUTPUTS", tmp_path)
    config = make_config("cub")

    assert run.checkpoint_dir(config) == tmp_path / "checkpoints" / "cub"
    assert run.log_dir(config) == tmp_path / "logs" / "cub"
    assert run.best_checkpoint_path(config).name == "best.ckpt"
    assert run.last_checkpoint_path(config).name == "last.ckpt"


def test_ensure_experiment_dirs_creates_both_directories(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "OUTPUTS", tmp_path)
    config = make_config("cub")
    run.ensure_experiment_dirs(config)

    assert (tmp_path / "checkpoints" / "cub").is_dir()
    assert (tmp_path / "logs" / "cub").is_dir()


def test_reset_metrics_log_removes_the_csv(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "OUTPUTS", tmp_path)
    config = make_config("cub")
    run.ensure_experiment_dirs(config)
    metrics = run.log_dir(config) / "metrics.csv"
    metrics.write_text("epoch\n0\n", encoding="utf-8")

    run.reset_metrics_log(config)

    assert not metrics.exists()


def test_load_best_checkpoint_loads_the_state(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "OUTPUTS", tmp_path)
    config = make_config("cub")
    directory = run.checkpoint_dir(config)
    directory.mkdir(parents=True)
    layer = nn.Linear(2, 2)
    torch.save({"state_dict": layer.state_dict()}, directory / "best.ckpt")

    model = nn.Linear(2, 2)
    loaded = run.load_best_checkpoint(config, model=model)

    assert loaded is model
    for expected, actual in zip(layer.parameters(), model.parameters()):
        assert torch.equal(expected, actual)
