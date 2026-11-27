"""Tests for the pipeline command-line entry points."""

import json
import subprocess
import sys
from pathlib import Path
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


def test_train_cli_creates_a_new_version_and_snapshot(monkeypatch, tmp_path):
    config_path = tmp_path / "config.yaml"
    config = write_config(config_path, tmp_path)
    calls = {}

    monkeypatch.setattr(train_pipeline, "create_version", lambda name: "v001")
    monkeypatch.setattr(
        train_pipeline, "write_config_snapshot",
        lambda cfg, version: calls.update(snapshot=(cfg, version)),
    )

    def fake_train(cfg, version, **kwargs):
        calls.update(config=cfg, version=version, kwargs=kwargs)

    monkeypatch.setattr(train_pipeline, "train", fake_train)

    train_pipeline.main(["--config", str(config_path), "--set", "model.lr=0.002"])

    assert calls["version"] == "v001"
    assert calls["config"]["model"]["lr"] == 0.002
    assert calls["snapshot"][1] == "v001"
    assert calls["kwargs"]["resume"] is False


def test_train_cli_resumes_the_requested_version(monkeypatch, tmp_path):
    config_path = tmp_path / "config.yaml"
    write_config(config_path, tmp_path)
    calls = {}

    monkeypatch.setattr(
        train_pipeline,
        "resolve_version",
        lambda experiment, version, interactive: version or "v002",
    )
    monkeypatch.setattr(
        train_pipeline, "last_checkpoint_path", lambda cfg, version: tmp_path / "last.ckpt"
    )

    def fake_train(cfg, version, **kwargs):
        calls.update(version=version, kwargs=kwargs)

    monkeypatch.setattr(train_pipeline, "train", fake_train)

    train_pipeline.main(["--config", str(config_path), "--resume", "--version", "v003"])

    assert calls["version"] == "v003"
    assert calls["kwargs"]["resume"] is True
    assert calls["kwargs"]["ckpt_path"] == str(tmp_path / "last.ckpt")


def test_evaluate_cli_uses_versioned_best_and_writes_knn_json(monkeypatch, tmp_path):
    config_path = tmp_path / "config.yaml"
    config = write_config(config_path, tmp_path)
    created = {}

    class FakeDataModule:
        val_is_test = True

        def setup(self, stage=None):
            created["setup"] = True

    class FakeModule(nn.Module):
        def __init__(self, **kwargs):
            super().__init__()

        def load_checkpoint(self, checkpoint_path):
            created["checkpoint"] = checkpoint_path

    def fake_evaluate(module, datamodule, **kwargs):
        created["split"] = kwargs["split"]
        return {"num_images": 4, "knn_full_student": 0.5}

    monkeypatch.setattr(evaluate_pipeline, "build_pretrain_datamodule", lambda d: FakeDataModule())
    monkeypatch.setattr(evaluate_pipeline, "KDPretrainModule", FakeModule)
    monkeypatch.setattr(evaluate_pipeline, "evaluate_module", fake_evaluate)
    monkeypatch.setattr(
        evaluate_pipeline, "resolve_version",
        lambda experiment, version, interactive: version or "v001",
    )
    monkeypatch.setattr(
        evaluate_pipeline, "best_checkpoint_path",
        lambda cfg, version: tmp_path / version / "best.ckpt",
    )
    monkeypatch.setattr(evaluate_pipeline, "knn_dir", lambda cfg, version: tmp_path / "knn")
    monkeypatch.setattr(evaluate_pipeline, "record_protocol", lambda *args, **kwargs: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    evaluate_pipeline.main([
        "--config", str(config_path), "--split", "test", "--version", "v002"
    ])

    assert created["checkpoint"] == tmp_path / "v002" / "best.ckpt"
    assert created["split"] == "test"
    assert json.loads((tmp_path / "knn" / "eval_test.json").read_text()) == {
        "dataset": "cub", "val_is_test": True, "shots": None,
        "num_images": 4, "knn_full_student": 0.5,
    }


def test_finetune_cli_passes_the_chosen_version(monkeypatch, tmp_path):
    config_path = tmp_path / "config.yaml"
    write_config(config_path, tmp_path)
    calls = {}

    monkeypatch.setattr(
        finetune_pipeline, "resolve_version",
        lambda experiment, version, interactive: version or "v001",
    )
    monkeypatch.setattr(
        finetune_pipeline, "run_finetune",
        lambda cfg, init, seed, version, shots=None: calls.update(
            init=init, seed=seed, version=version, shots=shots
        ),
    )

    finetune_pipeline.main([
        "--config", str(config_path), "--init", "random", "--version", "v004"
    ])

    assert calls == {"init": "random", "seed": None, "version": "v004", "shots": None}


def test_finetune_cli_forwards_the_shots_override(monkeypatch, tmp_path):
    config_path = tmp_path / "config.yaml"
    write_config(config_path, tmp_path)
    calls = {}

    monkeypatch.setattr(
        finetune_pipeline, "resolve_version",
        lambda experiment, version, interactive: version or "v001",
    )
    monkeypatch.setattr(
        finetune_pipeline, "run_finetune",
        lambda cfg, init, seed, version, shots=None: calls.update(shots=shots),
    )

    finetune_pipeline.main([
        "--config", str(config_path), "--shots", "7", "--version", "v004"
    ])

    assert calls["shots"] == 7


def test_probe_cli_passes_the_chosen_version(monkeypatch, tmp_path):
    config_path = tmp_path / "config.yaml"
    write_config(config_path, tmp_path)
    calls = {}

    monkeypatch.setattr(
        probe_pipeline, "resolve_version",
        lambda experiment, version, interactive: version or "v001",
    )
    monkeypatch.setattr(
        probe_pipeline, "run_probe",
        lambda cfg, version, shots=None: calls.update(version=version, shots=shots),
    )

    probe_pipeline.main(["--config", str(config_path), "--version", "v005"])

    assert calls == {"version": "v005", "shots": None}


def test_probe_cli_forwards_the_shots_override(monkeypatch, tmp_path):
    config_path = tmp_path / "config.yaml"
    write_config(config_path, tmp_path)
    calls = {}

    monkeypatch.setattr(
        probe_pipeline, "resolve_version",
        lambda experiment, version, interactive: version or "v001",
    )
    monkeypatch.setattr(
        probe_pipeline, "run_probe",
        lambda cfg, version, shots=None: calls.update(shots=shots),
    )

    probe_pipeline.main(["--config", str(config_path), "--shots", "1", "--version", "v005"])

    assert calls["shots"] == 1


def test_test_cli_loads_versioned_best_checkpoint(monkeypatch, tmp_path):
    config_path = tmp_path / "config.yaml"
    write_config(config_path, tmp_path)
    created = {}

    class FakeDataModule:
        val_is_test = False

        def setup(self, stage=None):
            pass

        def test_dataloader(self):
            return "test-loader"

    class FakeSupervisedModule:
        @staticmethod
        def load_from_checkpoint(checkpoint, student=None, map_location=None):
            created["loaded"] = str(checkpoint)
            return nn.Module()

    monkeypatch.setattr(test_pipeline, "build_pretrain_datamodule", lambda d: FakeDataModule())
    monkeypatch.setattr(
        test_pipeline, "resolve_version",
        lambda experiment, version, interactive: version or "v001",
    )
    monkeypatch.setattr(
        test_pipeline, "best_checkpoint_path",
        lambda cfg, version, stage=None, init=None: tmp_path / version / stage / init / "best.ckpt",
    )
    monkeypatch.setattr(test_pipeline, "SupervisedModule", FakeSupervisedModule)
    monkeypatch.setattr(
        test_pipeline, "evaluate_supervised",
        lambda module, loader: {"num_images": 4, "test_loss": 0.5, "test_acc": 0.75},
    )
    monkeypatch.setattr(
        test_pipeline, "log_dir",
        lambda cfg, version, stage=None, init=None: tmp_path / "logs",
    )
    monkeypatch.setattr(test_pipeline, "record_protocol", lambda *args, **kwargs: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    test_pipeline.main([
        "--config", str(config_path), "--stage", "finetune", "--init", "random",
        "--version", "v006",
    ])

    assert created["loaded"] == str(tmp_path / "v006" / "finetune" / "random" / "best.ckpt")
    output = tmp_path / "logs" / "test_metrics.json"
    assert json.loads(output.read_text()) == {
        "dataset": "cub", "val_is_test": False, "shots": None,
        "num_images": 4, "test_loss": 0.5, "test_acc": 0.75,
    }


def test_pipeline_modules_expose_main():
    modules = (
        train_pipeline,
        evaluate_pipeline,
        finetune_pipeline,
        probe_pipeline,
        test_pipeline,
    )

    assert all(callable(getattr(module, "main", None)) for module in modules)


def test_pipeline_scripts_help_exits_zero():
    root = Path(__file__).resolve().parents[1]

    for name in ("train", "evaluate", "finetune", "probe", "test"):
        result = subprocess.run(
            [sys.executable, str(root / "pipeline" / f"{name}.py"), "--help"],
            cwd=root,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr
        assert "usage" in result.stdout.lower()
