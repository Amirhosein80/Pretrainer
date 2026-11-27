"""Tests for trainer construction, checkpointing, and the training entry point."""

import csv
from pathlib import Path
from types import SimpleNamespace

import pytest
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
    monkeypatch.setattr(run, "RUNS", tmp_path)
    config = make_config(tmp_path)
    version = run.create_version("demo")
    trainer = build_trainer(
        config,
        checkpoint_directory=run.checkpoint_dir(config, version),
        log_directory=run.log_dir(config, version),
        hparams_file=run.hparams_path(config, version),
    )

    checkpoint = next(cb for cb in trainer.callbacks if isinstance(cb, ModelCheckpoint))
    assert checkpoint.monitor == "val_loss"
    assert checkpoint.mode == "min"
    assert checkpoint.filename == "best"
    assert checkpoint.save_last is True
    assert checkpoint.save_top_k == 1
    assert Path(checkpoint.dirpath) == run.checkpoint_dir(config, version)
    assert run.checkpoint_dir(config, version).is_dir()

    early_stopping = next(cb for cb in trainer.callbacks if isinstance(cb, EarlyStopping))
    assert early_stopping.monitor == "val_loss"
    assert early_stopping.patience == 5
    assert isinstance(trainer.logger, EpochCSVLogger)
    assert Path(trainer.logger.log_dir) == run.log_dir(config, version)
    assert Path(trainer.log_dir) == run.log_dir(config, version)


def test_build_trainer_uses_explicit_directories(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "RUNS", tmp_path)
    config = make_config(tmp_path)
    version = run.create_version("demo")
    kwargs = {
        "checkpoint_directory": run.checkpoint_dir(config, version),
        "log_directory": run.log_dir(config, version),
    }
    first = build_trainer(config, **kwargs)
    second = build_trainer(config, **kwargs)

    assert Path(first.logger.log_dir) == Path(second.logger.log_dir) == kwargs["log_directory"]


def test_build_trainer_uses_configured_early_stopping(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "RUNS", tmp_path)
    config = make_config(tmp_path)
    config["trainer"]["early_stopping"] = {
        "enabled": True, "monitor": "train_loss", "mode": "min",
        "patience": 3, "min_delta": 0.01,
    }
    version = run.create_version("demo")
    early_stopping = next(
        cb for cb in build_trainer(
            config,
            checkpoint_directory=run.checkpoint_dir(config, version),
            log_directory=run.log_dir(config, version),
        ).callbacks if isinstance(cb, EarlyStopping)
    )

    assert early_stopping.monitor == "train_loss"
    assert early_stopping.mode == "min"
    assert early_stopping.patience == 3
    assert abs(early_stopping.min_delta) == 0.01


def test_build_trainer_can_skip_early_stopping(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "RUNS", tmp_path)
    config = make_config(tmp_path)
    config["trainer"]["early_stopping"] = {"enabled": False}
    version = run.create_version("demo")
    trainer = build_trainer(
        config,
        checkpoint_directory=run.checkpoint_dir(config, version),
        log_directory=run.log_dir(config, version),
    )

    assert not any(isinstance(cb, EarlyStopping) for cb in trainer.callbacks)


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
        torch.cuda, "get_device_properties",
        lambda index: SimpleNamespace(multi_processor_count=80),
    )
    module = nn.Linear(2, 2)

    result = compile_module(module, {"enabled": True, "backend": "inductor"})

    assert result is compiled
    assert calls["module"] is module
    assert calls["backend"] == "inductor"


def test_train_builds_the_datamodule_and_module(monkeypatch, tmp_path):
    monkeypatch.setattr(run, "RUNS", tmp_path)
    config = make_config(tmp_path)
    version = run.create_version("demo")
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

    train(config, version=version)

    assert created["data_config"]["stage"] == "pretrain"
    assert created["model_config"]["w_gram"] == 1.0
    assert created["model_config"]["max_epochs"] == 1
    assert Path(created["model_config"]["pca_save_path"]) == run.pca_path(config, version)
    module, datamodule, ckpt_path = created["fit"]
    assert isinstance(module, FakeModule)
    assert isinstance(datamodule, FakeDataModule)
    assert ckpt_path is None


def test_train_forwards_the_resume_checkpoint(monkeypatch, tmp_path):
    monkeypatch.setattr(run, "RUNS", tmp_path)
    config = make_config(tmp_path)
    version = run.create_version("demo")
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
    ckpt = str(run.last_checkpoint_path(config, version))

    train(config, version=version, ckpt_path=ckpt, resume=True)

    assert created["ckpt_path"] == ckpt


def test_yaml_config_round_trips(tmp_path):
    path = tmp_path / "config.yaml"
    config = make_config(tmp_path)
    path.write_text(yaml.safe_dump(config), encoding="utf-8")

    assert yaml.safe_load(path.read_text(encoding="utf-8")) == config


def test_resume_continues_the_same_version_without_duplicate_csv_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "RUNS", tmp_path)
    config = make_config(tmp_path)
    version = run.create_version("demo")

    class TinyDataset(torch.utils.data.Dataset):
        def __len__(self):
            return 5

        def __getitem__(self, index):
            return torch.zeros(1), torch.zeros(1)

    class TinyDataModule(pl.LightningDataModule):
        def train_dataloader(self):
            return torch.utils.data.DataLoader(TinyDataset(), batch_size=2)

        def val_dataloader(self):
            return torch.utils.data.DataLoader(TinyDataset(), batch_size=2)

    class TinyModule(pl.LightningModule):
        def __init__(self):
            super().__init__()
            self.param = nn.Parameter(torch.zeros(1))

        def training_step(self, batch, batch_idx):
            loss = self.param * 0 + float(batch_idx + 1)
            self.log("train_loss", loss, on_step=False, on_epoch=True, batch_size=batch[0].shape[0])
            return loss

        def validation_step(self, batch, batch_idx):
            loss = self.param * 0 + 1.0
            self.log("val_loss", loss, on_step=False, on_epoch=True, batch_size=batch[0].shape[0])

        def configure_optimizers(self):
            return torch.optim.SGD(self.parameters(), lr=0.1)

    kwargs = dict(
        checkpoint_directory=run.checkpoint_dir(config, version),
        log_directory=run.log_dir(config, version),
        hparams_file=run.hparams_path(config, version),
    )
    build_trainer(config, **kwargs).fit(TinyModule(), datamodule=TinyDataModule())

    config["trainer"]["max_epochs"] = 2
    ckpt = str(run.last_checkpoint_path(config, version))
    build_trainer(config, resume=True, **kwargs).fit(
        TinyModule(), datamodule=TinyDataModule(), ckpt_path=ckpt
    )

    metrics = run.metrics_path(config, version)
    with metrics.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["epoch"] for row in rows] == ["0", "1"]


def test_fit_writes_one_csv_row_per_epoch_with_step_logging_enabled(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "RUNS", tmp_path)
    config = make_config(tmp_path)
    config["trainer"].update(
        {"max_epochs": 3, "log_every_n_steps": 1, "early_stopping": {"enabled": False}}
    )
    version = run.create_version("demo")

    class TinyDataset(torch.utils.data.Dataset):
        def __len__(self):
            return 5

        def __getitem__(self, index):
            return torch.zeros(1), torch.zeros(1)

    class TinyDataModule(pl.LightningDataModule):
        def train_dataloader(self):
            return torch.utils.data.DataLoader(TinyDataset(), batch_size=2)

        def val_dataloader(self):
            return torch.utils.data.DataLoader(TinyDataset(), batch_size=2)

    class TinyModule(pl.LightningModule):
        def __init__(self):
            super().__init__()
            self.param = nn.Parameter(torch.zeros(1))

        def training_step(self, batch, batch_idx):
            loss = self.param * 0 + float(batch_idx + 1)
            self.log(
                "train_loss", loss, on_step=True, on_epoch=True,
                batch_size=batch[0].shape[0],
            )
            return loss

        def validation_step(self, batch, batch_idx):
            loss = self.param * 0 + 1.0
            self.log(
                "val_loss", loss, on_step=True, on_epoch=True,
                batch_size=batch[0].shape[0],
            )
            return loss

        def configure_optimizers(self):
            return torch.optim.SGD(self.parameters(), lr=0.1)

    kwargs = dict(
        checkpoint_directory=run.checkpoint_dir(config, version),
        log_directory=run.log_dir(config, version),
        hparams_file=run.hparams_path(config, version),
    )
    trainer = build_trainer(config, with_checkpoint=False, **kwargs)
    trainer.fit(TinyModule(), datamodule=TinyDataModule())

    assert Path(trainer.log_dir) == run.log_dir(config, version)

    with run.metrics_path(config, version).open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        header = reader.fieldnames
        rows = list(reader)

    assert len(rows) == 3
    assert [row["epoch"] for row in rows] == ["0", "1", "2"]
    assert {"train_loss", "val_loss"} <= set(header)
    assert not any(column.endswith("_step") for column in header)
    assert all(row["train_loss"] and row["val_loss"] for row in rows)


def test_interrupted_fit_keeps_completed_epoch_rows(tmp_path, monkeypatch):
    """A run interrupted mid-epoch still leaves the completed epochs on disk."""
    monkeypatch.setattr(run, "RUNS", tmp_path)
    config = make_config(tmp_path)
    config["trainer"].update({"max_epochs": 5, "log_every_n_steps": 1})
    version = run.create_version("demo")

    class TinyDataset(torch.utils.data.Dataset):
        def __len__(self):
            return 6

        def __getitem__(self, index):
            return torch.zeros(1), torch.zeros(1)

    class TinyDataModule(pl.LightningDataModule):
        def train_dataloader(self):
            return torch.utils.data.DataLoader(TinyDataset(), batch_size=2)

        def val_dataloader(self):
            return torch.utils.data.DataLoader(TinyDataset(), batch_size=2)

    class InterruptingModule(pl.LightningModule):
        def __init__(self):
            super().__init__()
            self.param = nn.Parameter(torch.zeros(1))
            self.epochs_seen = 0

        def training_step(self, batch, batch_idx):
            self.log("train_loss", float(batch_idx), on_step=False, on_epoch=True)
            if self.epochs_seen >= 1:
                raise KeyboardInterrupt
            return self.param * 0

        def on_train_epoch_end(self):
            self.epochs_seen += 1

        def validation_step(self, batch, batch_idx):
            self.log("val_loss", 1.0, on_step=False, on_epoch=True)

        def configure_optimizers(self):
            return torch.optim.SGD(self.parameters(), lr=0.1)

    kwargs = dict(
        checkpoint_directory=run.checkpoint_dir(config, version),
        log_directory=run.log_dir(config, version),
    )
    trainer = build_trainer(config, with_checkpoint=False, **kwargs)
    # Lightning funnels the interruption through sys.exit after flushing the
    # loggers (finalize("failed")), so completed epochs must be on disk.
    with pytest.raises(SystemExit):
        trainer.fit(InterruptingModule(), datamodule=TinyDataModule())

    metrics_path = run.metrics_path(config, version)
    assert metrics_path.exists()
    with metrics_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["epoch"] for row in rows] == ["0"]
    assert rows[0]["train_loss"] and rows[0]["val_loss"]
