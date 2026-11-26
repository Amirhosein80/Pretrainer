"""Tests for the pipeline command-line entry points."""

import json
from types import SimpleNamespace

import torch
import torch.nn as nn
import yaml

import pipeline.evaluate as evaluate_pipeline
import pipeline.finetune as finetune_pipeline
import pipeline.probe as probe_pipeline
import pipeline.test as test_pipeline
import pipeline.train as train_pipeline
from pretrainer.utils.config import load_config


def write_config(path, tmp_path, **extra):
    """Write a minimal run configuration for the CLI wiring tests."""
    values = {
        "experiment": "demo",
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
        "compile": {"enabled": False},
    }
    values.update(extra)
    path.write_text(yaml.safe_dump(values), encoding="utf-8")
    return values


def test_train_cli_resumes_from_last_checkpoint(monkeypatch, tmp_path):
    config_path = tmp_path / "config.yaml"
    config = write_config(config_path, tmp_path)
    calls = {}

    def fake_train(loaded, ckpt_path=None, resume=False):
        calls["config"] = loaded
        calls["ckpt_path"] = ckpt_path
        calls["resume"] = resume

    monkeypatch.setattr(train_pipeline, "train", fake_train)
    monkeypatch.setattr(
        train_pipeline, "last_checkpoint_path", lambda cfg: tmp_path / "last.ckpt"
    )

    train_pipeline.main(["--config", str(config_path), "--resume"])

    assert calls["config"] == config
    assert calls["ckpt_path"] == str(tmp_path / "last.ckpt")
    assert calls["resume"] is True


def test_evaluate_cli_uses_best_checkpoint_and_fixed_output(monkeypatch, tmp_path):
    config_path = tmp_path / "config.yaml"
    config = write_config(config_path, tmp_path)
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

    monkeypatch.setattr(evaluate_pipeline, "build_pretrain_datamodule", lambda d: (data_configs.append(d), FakeDataModule())[1])
    monkeypatch.setattr(evaluate_pipeline, "KDPretrainModule", FakeModule)
    monkeypatch.setattr(evaluate_pipeline, "evaluate_module", fake_evaluate)
    monkeypatch.setattr(
        evaluate_pipeline, "best_checkpoint_path", lambda cfg: tmp_path / "best.ckpt"
    )
    monkeypatch.setattr(evaluate_pipeline, "log_dir", lambda cfg: tmp_path / "logs" / "demo")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    evaluate_pipeline.main([
        "--config", str(config_path),
        "--split", "test",
        "--max-images", "500",
        "--patch-batches", "2",
    ])

    assert created["setup"] is True
    assert data_configs[0]["per_class"] is None
    assert created["model_config"]["max_epochs"] == 1
    assert created["checkpoint"] == tmp_path / "best.ckpt"
    assert created["split"] == "test"
    assert created["max_images"] == 500
    assert created["patch_batches"] == 2
    assert created["knn_k"] == 20
    assert created["probe_steps"] == 200
    output_path = tmp_path / "logs" / "demo" / "eval_test.json"
    assert json.loads(output_path.read_text(encoding="utf-8")) == {
        "num_images": 4,
        "knn_full_student": 0.5,
        "probe_full_teacher_raw": 0.75,
    }


def test_finetune_cli_loads_stage1_best_and_reports_accuracy(monkeypatch, tmp_path):
    config_path = tmp_path / "config.yaml"
    config = write_config(
        config_path,
        tmp_path,
        finetune={"max_epochs": 2, "warmup_epochs": 1, "lr_head": 0.001},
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
        checkpoint_callback = SimpleNamespace(
            best_model_path="best.ckpt", best_model_score=0.6
        )

        def fit(self, module, datamodule=None):
            created["fit"] = True

    class FakeStudent(nn.Module):
        last_feature_dim = 6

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

    monkeypatch.setattr(
        finetune_pipeline, "build_pretrain_datamodule",
        lambda d: (data_configs.append(d), FakeDataModule())[1],
    )
    monkeypatch.setattr(finetune_pipeline, "Student", FakeStudent)
    monkeypatch.setattr(finetune_pipeline, "SupervisedModule", FakeSupervised)
    monkeypatch.setattr(
        finetune_pipeline, "build_trainer", lambda cfg, **kw: (created.update(kw), FakeTrainer())[1]
    )
    monkeypatch.setattr(
        finetune_pipeline, "evaluate_supervised",
        lambda module, loader: {"test_acc": 0.25, "test_loss": 1.0, "num_images": 10},
    )
    monkeypatch.setattr(
        finetune_pipeline, "best_checkpoint_path",
        lambda cfg, stage=None, init=None: tmp_path / "stage1_best.ckpt",
    )

    results = finetune_pipeline.run_finetune(load_config(config_path), init="distilled")

    assert [data["stage"] for data in data_configs] == ["eval", "finetune"]
    assert created["stage1_ckpt"] == tmp_path / "stage1_best.ckpt"
    assert created["stage"] == "finetune"
    assert created["init"] == "distilled"
    assert created["fit"] is True
    assert created["loaded_checkpoint"] == "best.ckpt"
    assert results["test_top1"] == 0.25


def test_probe_cli_trains_a_frozen_backbone_probe(monkeypatch, tmp_path):
    config_path = tmp_path / "config.yaml"
    config = write_config(
        config_path,
        tmp_path,
        probe={"max_epochs": 2, "warmup_epochs": 1, "lr_head": 0.001},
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
            raise AssertionError("probe training must not access the test split")

    class FakeTrainer:
        def fit(self, module, datamodule=None):
            created["fit"] = True

    class FakeStudent(nn.Module):
        last_feature_dim = 6

        @staticmethod
        def load_stage1_state(ckpt_path):
            created["stage1_ckpt"] = ckpt_path
            return {}

    monkeypatch.setattr(
        probe_pipeline, "build_pretrain_datamodule",
        lambda d: (data_configs.append(d), FakeDataModule())[1],
    )
    monkeypatch.setattr(probe_pipeline, "build_train_transform", lambda data: object())
    monkeypatch.setattr(probe_pipeline, "Student", FakeStudent)
    monkeypatch.setattr(
        probe_pipeline, "build_trainer", lambda cfg, **kw: (created.update(kw), FakeTrainer())[1]
    )
    monkeypatch.setattr(
        probe_pipeline, "SupervisedModule",
        lambda student, num_classes, cfg, mode: (created.update(mode=mode), nn.Module())[1],
    )
    monkeypatch.setattr(
        probe_pipeline, "evaluate_supervised",
        lambda module, loader: (created.update(evaluated=created.get("evaluated", 0) + 1), {"test_acc": 0.5})[1],
    )
    monkeypatch.setattr(
        probe_pipeline, "best_checkpoint_path", lambda cfg: tmp_path / "stage1_best.ckpt"
    )

    probe_pipeline.main(["--config", str(config_path)])

    assert created["setup"] == 2
    assert [data["stage"] for data in data_configs] == ["eval", "finetune"]
    assert created["stage1_ckpt"] == tmp_path / "stage1_best.ckpt"
    assert created["mode"] == "probe"
    assert created["stage"] == "probe"
    assert created["fit"] is True
    assert created["evaluated"] == 1


def test_test_cli_loads_best_checkpoint_on_the_test_split(monkeypatch, tmp_path):
    config_path = tmp_path / "config.yaml"
    config = write_config(config_path, tmp_path)
    created = {}
    data_configs = []

    class FakeDataModule:
        def setup(self, stage=None):
            created["setup"] = True

        def test_dataloader(self):
            return "test-loader"

        def val_dataloader(self):
            raise AssertionError("the test pipeline must not evaluate validation")

    def fake_factory(data):
        data_configs.append(data)
        return FakeDataModule()

    class FakeSupervisedModule:
        @staticmethod
        def load_from_checkpoint(checkpoint, student=None, map_location=None):
            created["loaded"] = str(checkpoint)
            return nn.Module()

    def fake_evaluate(module, loader, max_images=None):
        created["evaluated"] = (loader, max_images)
        return {"num_images": 4, "test_loss": 0.5, "test_acc": 0.75}

    monkeypatch.setattr(test_pipeline, "build_pretrain_datamodule", fake_factory)
    monkeypatch.setattr(
        test_pipeline, "best_checkpoint_path",
        lambda cfg, stage=None, init=None: tmp_path / f"{stage}_{init}_best.ckpt",
    )
    monkeypatch.setattr(test_pipeline, "SupervisedModule", FakeSupervisedModule)
    monkeypatch.setattr(test_pipeline, "evaluate_supervised", fake_evaluate)
    monkeypatch.setattr(test_pipeline, "log_dir", lambda cfg, stage=None, init=None: tmp_path / "logs" / "demo")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    test_pipeline.main([
        "--config", str(config_path), "--stage", "finetune", "--init", "random",
        "--max-images", "50",
    ])

    assert created["setup"] is True
    assert data_configs[0]["per_class"] is None
    assert created["loaded"] == str(tmp_path / "finetune_random_best.ckpt")
    assert created["evaluated"] == ("test-loader", 50)
    output = tmp_path / "logs" / "demo" / "test_metrics.json"
    assert json.loads(output.read_text(encoding="utf-8")) == {
        "num_images": 4, "test_loss": 0.5, "test_acc": 0.75,
    }
