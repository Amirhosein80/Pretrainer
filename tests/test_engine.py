"""Tests for trainer construction, checkpointing, and the training entry point."""

from pathlib import Path
from types import SimpleNamespace

import pytorch_lightning as pl
import torch
import torch.nn as nn
import yaml
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
import pretrainer.utils.run as run
from pretrainer.engine.training import EpochCSVLogger, build_trainer, compile_module, train


def make_config(tmp_path, **overrides):
    """Build a minimal run configuration for the wiring tests."""
    values = {
        "experiment": "demo",
        "data": {
            "dataset": "cub",
            "root": str(tmp_path / "images"),
            "train_test_split_file": str(tmp_path / "train_test_split.txt"),
            "image_size": 256,
            "batch_size": 4,
            "num_workers": 0,
            "pin_memory": False,
            "drop_last": True,
            "mean": [0.5, 0.5, 0.5],
            "std": [0.5, 0.5, 0.5],
        },
        "model": {
            "w_gram": 1.0,
            "w_rkd_d": 1.0,
            "w_rkd_a": 1.0,
            "lr": 0.01,
            "weight_decay": 0.00001,
            "warmup_epochs": 0,
            "teacher_model_id": "convnext_tiny.dinov3_lvd1689m",
        },
        "trainer": {
            "max_epochs": 1,
            "accelerator": "cpu",
            "devices": 1,
            "precision": "32-true",
            "log_every_n_steps": 1,
            "seed": 0,
            "deterministic": False,
            "patience": 5,
        },
    }
    values.update(overrides)
    return values


def test_build_trainer_wires_checkpointing_and_callbacks(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "OUTPUTS", tmp_path)
    config = make_config(tmp_path)
    trainer = build_trainer(config)

    checkpoint = next(cb for cb in trainer.callbacks if isinstance(cb, ModelCheckpoint))
    assert checkpoint.monitor == "val_loss"
    assert checkpoint.mode == "min"
    assert checkpoint.filename == "best"
    assert checkpoint.save_last is True
    assert checkpoint.save_top_k == 1
    assert str(checkpoint.dirpath) == str(tmp_path / "checkpoints" / "demo")
    assert (tmp_path / "checkpoints" / "demo").is_dir()

    early_stopping = next(cb for cb in trainer.callbacks if isinstance(cb, EarlyStopping))
    assert early_stopping.monitor == "val_loss"
    assert early_stopping.patience == 5
    assert isinstance(trainer.logger, EpochCSVLogger)
    assert Path(trainer.logger.log_dir) == tmp_path / "logs" / "demo"


def test_build_trainer_reuses_the_same_fixed_directory(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "OUTPUTS", tmp_path)
    config = make_config(tmp_path)

    first = build_trainer(config)
    second = build_trainer(config)

    assert Path(first.logger.log_dir) == Path(second.logger.log_dir) == tmp_path / "logs" / "demo"
    assert (tmp_path / "checkpoints" / "demo").is_dir()


def test_build_trainer_uses_configured_early_stopping(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "OUTPUTS", tmp_path)
    config = make_config(tmp_path)
    config["trainer"]["early_stopping"] = {
        "enabled": True,
        "monitor": "train_loss",
        "mode": "min",
        "patience": 3,
        "min_delta": 0.01,
    }

    early_stopping = next(
        cb for cb in build_trainer(config).callbacks if isinstance(cb, EarlyStopping)
    )

    assert early_stopping.monitor == "train_loss"
    assert early_stopping.mode == "min"
    assert early_stopping.patience == 3
    assert abs(early_stopping.min_delta) == 0.01


def test_build_trainer_can_skip_early_stopping(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "OUTPUTS", tmp_path)
    config = make_config(tmp_path)
    config["trainer"]["early_stopping"] = {"enabled": False}

    assert not any(
        isinstance(cb, EarlyStopping) for cb in build_trainer(config).callbacks
    )


def test_compile_module_is_skipped_when_disabled():
    module = nn.Linear(2, 2)
    assert compile_module(module, {"enabled": False}) is module


def test_compile_module_is_skipped_without_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    module = nn.Linear(2, 2)
    assert compile_module(module, {"enabled": True}) is module


def test_compile_module_compiles_the_whole_module(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    compiled = nn.Linear(2, 2)
    calls = {}

    def fake_compile(module, **kwargs):
        calls["module"] = module
        calls.update(kwargs)
        return compiled

    monkeypatch.setattr(torch, "compile", fake_compile)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda index: SimpleNamespace(multi_processor_count=80)
    )
    module = nn.Linear(2, 2)

    result = compile_module(module, {"enabled": True, "backend": "inductor"})

    assert result is compiled
    assert calls["module"] is module
    assert calls["backend"] == "inductor"


def test_train_builds_the_datamodule_and_module(monkeypatch, tmp_path):
    monkeypatch.setattr(run, "OUTPUTS", tmp_path)
    config = make_config(tmp_path)
    created = {}

    class FakeDataModule:
        def __init__(self, data_config):
            created["data_config"] = data_config

        def val_dataloader(self):
            return []

    class FakeModule:
        def __init__(self, **kwargs):
            created["model_config"] = kwargs

    def fake_factory(data_config):
        return FakeDataModule(data_config)

    def fake_fit(self, module, datamodule=None, ckpt_path=None):
        created["fit"] = (module, datamodule, ckpt_path)

    monkeypatch.setattr("pretrainer.engine.training.KDPretrainModule", FakeModule)
    monkeypatch.setattr("pretrainer.engine.training.build_pretrain_datamodule", fake_factory)
    monkeypatch.setattr(pl.Trainer, "fit", fake_fit)

    train(config)

    assert created["data_config"]["stage"] == "pretrain"
    assert created["data_config"]["root"] == config["data"]["root"]
    assert created["model_config"]["w_gram"] == 1.0
    assert created["model_config"]["max_epochs"] == 1
    module, datamodule, ckpt_path = created["fit"]
    assert isinstance(module, FakeModule)
    assert isinstance(datamodule, FakeDataModule)
    assert ckpt_path is None
    assert (tmp_path / "checkpoints" / "demo").is_dir()


def test_train_forwards_the_resume_checkpoint(monkeypatch, tmp_path):
    monkeypatch.setattr(run, "OUTPUTS", tmp_path)
    config = make_config(tmp_path)
    created = {}

    monkeypatch.setattr(
        "pretrainer.engine.training.build_pretrain_datamodule", lambda data_config: object()
    )
    monkeypatch.setattr(
        "pretrainer.engine.training.KDPretrainModule",
        lambda **kwargs: SimpleNamespace(student=nn.Linear(2, 2)),
    )

    def fake_fit(self, module, datamodule=None, ckpt_path=None):
        created["ckpt_path"] = ckpt_path

    monkeypatch.setattr(pl.Trainer, "fit", fake_fit)

    train(config, ckpt_path="outputs/checkpoints/demo/last.ckpt", resume=True)

    assert created["ckpt_path"] == "outputs/checkpoints/demo/last.ckpt"


def test_yaml_config_round_trips(tmp_path):
    path = tmp_path / "config.yaml"
    config = make_config(tmp_path)
    path.write_text(yaml.safe_dump(config), encoding="utf-8")

    assert yaml.safe_load(path.read_text(encoding="utf-8")) == config
