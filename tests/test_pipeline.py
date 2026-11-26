"""Tests for the pipeline command-line entry points."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import yaml

import pipeline.evaluate as evaluate_pipeline
import pipeline.finetune as finetune_pipeline
import pipeline.probe as probe_pipeline
import pipeline.test as test_pipeline
import pipeline.train as train_pipeline
from pretrainer.utils.run import resolve_supervised_checkpoint
from pretrainer.utils.config import load_config


def write_config(path, output_dir, **extra):
    """Write a minimal run configuration for the CLI wiring tests."""
    values = {
        "output_dir": str(output_dir),
        "data": {
            "dataset": "cub",
            "root": "data/CUB_200_2011/images",
            "train_test_split_file": "data/CUB_200_2011/train_test_split.txt",
            "image_size": 256,
            "batch_size": 4,
            "num_workers": 0,
            "pin_memory": False,
            "drop_last": True,
            "mean": [0.5, 0.5, 0.5],
            "std": [0.5, 0.5, 0.5],
        },
        "model": {"w_gram": 1.0, "lr": 0.001},
        "trainer": {"max_epochs": 1},
        "checkpoint": {"save_last": True, "save_top_k": 1},
        "compile": {"enabled": False},
    }
    values.update(extra)
    path.write_text(yaml.safe_dump(values), encoding="utf-8")
    return values


def test_train_cli_loads_the_config_and_forwards_the_checkpoint(monkeypatch, tmp_path):
    config_path = tmp_path / "config.yaml"
    config = write_config(config_path, tmp_path / "run")
    calls = {}

    def fake_train(loaded, ckpt_path=None):
        calls["config"] = loaded
        calls["ckpt_path"] = ckpt_path

    monkeypatch.setattr(train_pipeline, "train", fake_train)

    train_pipeline.main(["--config", str(config_path), "--resume", "runs/last.ckpt"])

    assert calls["config"] == config
    assert calls["ckpt_path"] == "runs/last.ckpt"


def test_evaluate_cli_writes_the_metrics_json(monkeypatch, tmp_path):
    config_path = tmp_path / "config.yaml"
    config = write_config(
        config_path,
        tmp_path / "run",
        evaluate={"k": 20, "probe_steps": 200, "patch_batches": 20},
    )
    config["data"]["per_class"] = 5
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    created = {}
    data_configs = []

    class FakeDataModule:
        def setup(self, stage=None):
            created["setup"] = True

    class FakeModule(nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            created["model_config"] = kwargs

        def load_checkpoint(self, checkpoint_path):
            created["checkpoint"] = checkpoint_path

    def fake_evaluate(module, datamodule, **kwargs):
        created["split"] = kwargs["split"]
        created["max_images"] = kwargs["max_images"]
        created["patch_batches"] = kwargs["patch_batches"]
        created["knn_k"] = kwargs["k"]
        created["probe_steps"] = kwargs["probe_steps"]
        return {"num_images": 4, "knn_full_student": 0.5, "probe_full_teacher_raw": 0.75}

    def fake_factory(data):
        data_configs.append(data)
        return FakeDataModule()

    monkeypatch.setattr(evaluate_pipeline, "build_pretrain_datamodule", fake_factory)
    monkeypatch.setattr(evaluate_pipeline, "KDPretrainModule", FakeModule)
    monkeypatch.setattr(evaluate_pipeline, "evaluate_module", fake_evaluate)
    monkeypatch.setattr(evaluate_pipeline, "resolve_checkpoint", lambda cfg: tmp_path / "last.ckpt")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    evaluate_pipeline.main([
        "--config", str(config_path),
        "--split", "test",
        "--max-images", "500",
        "--patch-batches", "2",
    ])

    assert created["setup"] is True
    assert data_configs[0]["per_class"] is None  # evaluation ignores the train subset
    assert created["model_config"]["max_epochs"] == 1
    assert created["split"] == "test"
    assert created["max_images"] == 500
    assert created["patch_batches"] == 2
    assert created["knn_k"] == 20
    assert created["probe_steps"] == 200
    output_path = tmp_path / "run" / "version_0" / "knn" / "eval_test.json"
    assert json.loads(output_path.read_text(encoding="utf-8")) == {
        "num_images": 4,
        "knn_full_student": 0.5,
        "probe_full_teacher_raw": 0.75,
    }


def test_finetune_cli_runs_stage2_and_reports_accuracy(monkeypatch, tmp_path):
    config_path = tmp_path / "config.yaml"
    config = write_config(
        config_path,
        tmp_path / "run",
        finetune={
            "ckpt_path": None,
            "max_epochs": 2,
            "warmup_epochs": 1,
            "lr_head": 0.001,
            "backbone_lr_mult": 0.1,
        },
    )
    config["data"]["per_class"] = 7
    config["data"]["finetune_per_class"] = 2
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    created = {}
    data_configs = []

    class FakeDataModule:
        num_classes = 3

        def setup(self, stage=None):
            created["setup"] = True

        def test_dataloader(self):
            return []

    class FakeTrainer:
        def __init__(self, tag, with_checkpoint):
            self.tag = tag
            self.with_checkpoint = with_checkpoint
            self.checkpoint_callback = SimpleNamespace(
                best_model_path="runs/best.ckpt", best_model_score=0.6
            )

        def fit(self, module, datamodule=None):
            created["fit_tags"] = created.get("fit_tags", []) + [self.tag]

    class FakeStudent(nn.Module):
        last_feature_dim = 6

        def __init__(self):
            super().__init__()
            created["student_built"] = created.get("student_built", 0) + 1

        @staticmethod
        def load_stage1_state(ckpt_path):
            created["stage1_ckpt"] = ckpt_path
            return {}

    class FakeSupervised(nn.Module):
        def __init__(self, student=None, num_classes=None, cfg=None):
            super().__init__()

        @classmethod
        def load_from_checkpoint(cls, path, student=None, map_location=None):
            created["loaded_checkpoint"] = path
            return nn.Module()

    def fake_trainer(config, section=None, tag="finetune", with_checkpoint=True, **overrides):
        created["loaded_config"] = config
        created["tags"] = created.get("tags", []) + [(tag, with_checkpoint)]
        return FakeTrainer(tag, with_checkpoint)

    def fake_evaluate_supervised(module, loader):
        created["evaluated"] = created.get("evaluated", 0) + 1
        return {"test_acc": 0.25, "test_loss": 1.0, "num_images": 10}

    def fake_factory(data):
        data_configs.append(data)
        return FakeDataModule()

    monkeypatch.setattr(finetune_pipeline, "build_pretrain_datamodule", fake_factory)
    monkeypatch.setattr(finetune_pipeline, "Student", FakeStudent)
    monkeypatch.setattr(finetune_pipeline, "SupervisedModule", FakeSupervised)
    monkeypatch.setattr(finetune_pipeline, "build_trainer", fake_trainer)
    monkeypatch.setattr(finetune_pipeline, "evaluate_supervised", fake_evaluate_supervised)

    results = finetune_pipeline.run_finetune(
        load_config(config_path), ckpt_path="runs/stage1.ckpt"
    )

    assert created["setup"] is True
    assert [data["stage"] for data in data_configs] == ["eval", "finetune"]
    assert created["loaded_config"]["data"]["per_class"] == 7  # source not mutated
    assert created["stage1_ckpt"] == "runs/stage1.ckpt"
    assert created["student_built"] == 2  # training + checkpoint reload
    assert created["tags"] == [("finetune", True)]
    assert created["fit_tags"] == ["finetune"]
    assert created["evaluated"] == 1
    assert created["loaded_checkpoint"] == "runs/best.ckpt"
    assert results["test_top1"] == 0.25


def test_probe_cli_trains_a_frozen_backbone_probe(monkeypatch, tmp_path):
    config_path = tmp_path / "config.yaml"
    config = write_config(
        config_path,
        tmp_path / "run",
        probe={
            "ckpt_path": None,
            "max_epochs": 2,
            "warmup_epochs": 1,
            "lr_head": 0.001,
        },
    )
    config["data"]["per_class"] = 9
    config["data"]["finetune_per_class"] = 3
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    created = {}
    data_configs = []

    class FakeDataModule:
        num_classes = 3

        def setup(self, stage=None):
            created["setup"] = created.get("setup", 0) + 1

        def val_dataloader(self):
            return []

        def test_dataloader(self):
            return []

    class FakeTrainer:
        def fit(self, module, datamodule=None):
            created["fit"] = True

    class FakeStudent(nn.Module):
        last_feature_dim = 6

        def __init__(self):
            super().__init__()

        @staticmethod
        def load_stage1_state(ckpt_path):
            created["stage1_ckpt"] = ckpt_path
            return {}

    def fake_trainer(config, section=None, tag="finetune", with_checkpoint=True,
                     **overrides):
        created["trainer"] = (tag, with_checkpoint, section)
        return FakeTrainer()

    def fake_probe_module(student, num_classes, cfg, mode):
        created["num_classes"] = num_classes
        created["mode"] = mode
        return nn.Module()

    def fake_evaluate_supervised(module, loader):
        created["evaluated"] = created.get("evaluated", 0) + 1
        return {"test_acc": 0.5}

    def fake_factory(data):
        data_configs.append(data)
        return FakeDataModule()

    monkeypatch.setattr(probe_pipeline, "build_pretrain_datamodule", fake_factory)
    monkeypatch.setattr(probe_pipeline, "build_train_transform", lambda data: object())
    monkeypatch.setattr(probe_pipeline, "Student", FakeStudent)
    monkeypatch.setattr(probe_pipeline, "build_trainer", fake_trainer)
    monkeypatch.setattr(probe_pipeline, "SupervisedModule", fake_probe_module)
    monkeypatch.setattr(probe_pipeline, "evaluate_supervised", fake_evaluate_supervised)

    probe_pipeline.main(["--config", str(config_path), "--checkpoint", "runs/stage1.ckpt"])

    assert created["setup"] == 2  # evaluation splits + probe datamodule
    assert [data["stage"] for data in data_configs] == ["eval", "finetune"]
    assert config["data"]["per_class"] == 9  # source config not mutated
    assert created["stage1_ckpt"] == "runs/stage1.ckpt"
    assert created["num_classes"] == 3
    assert created["mode"] == "probe"
    assert created["trainer"] == ("probe", True, "probe")
    assert created["fit"] is True
    assert created["evaluated"] == 2  # val + test


def test_test_cli_evaluates_finetune_checkpoint_on_the_test_split(monkeypatch, tmp_path):
    config_path = tmp_path / "config.yaml"
    config = write_config(config_path, tmp_path / "run")
    config["data"]["per_class"] = 7
    config["data"]["finetune_per_class"] = 2
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    created = {}
    data_configs = []

    class FakeDataModule:
        num_classes = 3

        def setup(self, stage=None):
            created["setup"] = True

        def test_dataloader(self):
            return "test-loader"

        def val_dataloader(self):
            raise AssertionError("the test pipeline must not evaluate validation")

    def fake_factory(data):
        data_configs.append(data)
        return FakeDataModule()

    def fake_resolve(cfg, stage):
        created["resolved_stage"] = stage
        return tmp_path / "best.ckpt"

    class FakeSupervisedModule:
        @staticmethod
        def load_from_checkpoint(checkpoint, student=None, map_location=None):
            created["loaded"] = (str(checkpoint),)
            module = nn.Module()
            module.training = True
            return module

    def fake_evaluate(module, loader, max_images=None):
        created["evaluated"] = (loader, max_images, module.training)
        return {"num_images": 4, "test_loss": 0.5, "test_acc": 0.75}

    monkeypatch.setattr(test_pipeline, "build_pretrain_datamodule", fake_factory)
    monkeypatch.setattr(test_pipeline, "resolve_supervised_checkpoint", fake_resolve)
    monkeypatch.setattr(test_pipeline, "Student", lambda: nn.Module())
    monkeypatch.setattr(test_pipeline, "SupervisedModule", FakeSupervisedModule)
    monkeypatch.setattr(test_pipeline, "evaluate_supervised", fake_evaluate)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    test_pipeline.main([
        "--config", str(config_path), "--stage", "finetune", "--max-images", "50",
    ])

    assert created["setup"] is True
    assert data_configs[0]["per_class"] is None  # no pretraining subset at test time
    assert config["data"]["per_class"] == 7  # source config not mutated
    assert created["resolved_stage"] == "finetune"
    assert created["loaded"] == (str(tmp_path / "best.ckpt"),)
    assert created["evaluated"] == ("test-loader", 50, False)  # pipeline puts module in eval mode
    output = tmp_path / "run" / "version_0" / "finetune" / "test_metrics.json"
    assert json.loads(output.read_text(encoding="utf-8")) == {
        "num_images": 4, "test_loss": 0.5, "test_acc": 0.75,
    }


def test_test_cli_accepts_an_explicit_probe_checkpoint_and_output(monkeypatch, tmp_path):
    config_path = tmp_path / "config.yaml"
    write_config(config_path, tmp_path / "run")
    created = {}

    class FakeDataModule:
        def setup(self, stage=None):
            pass

        def test_dataloader(self):
            return []

    monkeypatch.setattr(
        test_pipeline, "build_pretrain_datamodule", lambda data: FakeDataModule()
    )

    def unexpected_resolve(*args, **kwargs):
        raise AssertionError("an explicit checkpoint must not be resolved")

    monkeypatch.setattr(test_pipeline, "resolve_supervised_checkpoint", unexpected_resolve)

    class FakeSupervisedModule:
        @staticmethod
        def load_from_checkpoint(checkpoint, student=None, map_location=None):
            created["loaded"] = str(checkpoint)
            return nn.Module()

    def fake_evaluate(module, loader, max_images=None):
        created["max_images"] = max_images
        return {"num_images": 2, "test_loss": 0.4, "test_acc": 1.0}

    monkeypatch.setattr(test_pipeline, "Student", lambda: nn.Module())
    monkeypatch.setattr(test_pipeline, "SupervisedModule", FakeSupervisedModule)
    monkeypatch.setattr(test_pipeline, "evaluate_supervised", fake_evaluate)

    output = tmp_path / "custom" / "metrics.json"
    test_pipeline.main([
        "--config", str(config_path),
        "--stage", "probe",
        "--checkpoint", "runs/probe.ckpt",
        "--version", "3",
        "--device", "cpu",
        "--output", str(output),
    ])

    assert created["loaded"] == "runs/probe.ckpt"
    assert created["max_images"] is None
    assert json.loads(output.read_text(encoding="utf-8")) == {
        "num_images": 2, "test_loss": 0.4, "test_acc": 1.0,
    }
    assert not (tmp_path / "run" / "version_3" / "probe" / "test_metrics.json").exists()


def test_resolve_supervised_checkpoint_prefers_the_highest_val_acc(tmp_path):
    config = {"output_dir": str(tmp_path / "run"), "run": {"version": 0}}
    directory = tmp_path / "run" / "version_0" / "finetune" / "checkpoints"
    directory.mkdir(parents=True)
    for name in (
        "epoch=04-val_acc=0.8000.ckpt",
        "epoch=09-val_acc=0.9200.ckpt",
        "epoch=12-val_acc=0.8800.ckpt",
        "last.ckpt",
    ):
        (directory / name).touch()

    assert resolve_supervised_checkpoint(config, "finetune").name == (
        "epoch=09-val_acc=0.9200.ckpt"
    )


def test_resolve_supervised_checkpoint_falls_back_to_last(tmp_path):
    config = {"output_dir": str(tmp_path / "run"), "run": {"version": 2}}
    directory = tmp_path / "run" / "version_2" / "probe" / "checkpoints"
    directory.mkdir(parents=True)
    (directory / "last.ckpt").touch()

    assert resolve_supervised_checkpoint(config, "probe") == directory / "last.ckpt"


def test_resolve_supervised_checkpoint_requires_a_checkpoint(tmp_path):
    config = {"output_dir": str(tmp_path / "run"), "run": {"version": 0}}
    with pytest.raises(FileNotFoundError, match="No finetune checkpoint"):
        resolve_supervised_checkpoint(config, "finetune")
