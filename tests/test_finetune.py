from pathlib import Path
"""Tests for the stage-2 finetune module and trainer factory."""

import pytest
import pytorch_lightning as pl
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

import pretrainer.utils.run as run
from pretrainer.engine.training import build_trainer
from pretrainer.models import Student, SupervisedModule


class TinyStudent(nn.Module):
    """Tiny stand-in returning ``(cls [B, 6], tokens [B, 64, 6])``."""

    last_feature_dim = 6

    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(3, self.last_feature_dim)

    def forward(self, x):
        tokens = self.proj(x.permute(0, 2, 3, 1).flatten(1, 2))
        return tokens.mean(1), tokens


class TinyImages(Dataset):
    def __init__(self, length=8, num_classes=3):
        generator = torch.Generator().manual_seed(0)
        self.images = torch.randn(length, 3, 8, 8, generator=generator)
        self.labels = torch.arange(length) % num_classes

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        return self.images[index], self.labels[index]


def build_module(**overrides):
    cfg = {"lr_head": 1e-3, "backbone_lr_mult": 0.1,
           "max_epochs": 4, "warmup_epochs": 1, "weight_decay": 0.01,
           "label_smoothing": 0.1}
    cfg.update(overrides)
    return SupervisedModule(student=TinyStudent(), num_classes=overrides.get("num_classes", 3),
                            cfg=cfg)


def test_student_load_stage1_state_keeps_only_student_keys(tmp_path):
    state = {"student.proj.weight": torch.randn(6, 3), "student.proj.bias": torch.randn(6)}
    torch.save(
        {"state_dict": {
            "teacher.visual.weight": torch.zeros(1),
            "loss_fn.projector.weight": torch.zeros(1),
            "student._orig_mod.proj.weight": state["student.proj.weight"],
            "student.proj.bias": state["student.proj.bias"],
        }},
        tmp_path / "stage1.ckpt",
    )

    loaded = Student.load_stage1_state(tmp_path / "stage1.ckpt")

    assert set(loaded) == {"proj.weight", "proj.bias"}


def test_student_load_stage1_state_rejects_a_checkpoint_without_students(tmp_path):
    torch.save({"state_dict": {"teacher.visual.weight": torch.zeros(1)}},
               tmp_path / "bad.ckpt")

    with pytest.raises(RuntimeError, match="student"):
        Student.load_stage1_state(tmp_path / "bad.ckpt")


def test_forward_pools_tokens_and_applies_the_head():
    module = build_module(num_classes=5)
    logits = module(torch.randn(2, 3, 8, 8))

    assert logits.shape == (2, 5)


def test_every_parameter_is_trainable_from_the_start():
    module = build_module()

    assert all(p.requires_grad for p in module.parameters())
    module.eval()
    assert not module.student.training
    module.train()
    assert module.student.training
    assert module.head.training


def test_shared_step_returns_loss_and_accuracy():
    module = build_module(num_classes=3)
    batch = (torch.randn(4, 3, 8, 8), torch.arange(4) % 3)

    loss, accuracy = module._shared_step(batch)

    assert torch.isfinite(loss)
    assert 0.0 <= accuracy.item() <= 1.0


def test_optimizer_uses_discriminative_lrs():
    module = build_module(lr_head=1e-2, backbone_lr_mult=0.1)
    optimizer = module.configure_optimizers()["optimizer"]

    group_lrs = [group["lr"] for group in optimizer.param_groups]
    head_names = {
        name for name, _ in module.named_parameters() if not name.startswith("student.")
    }
    backbone_names = {
        name for name, _ in module.named_parameters() if name.startswith("student.")
    }
    ids_to_name = {id(p): name for name, p in module.named_parameters()}
    for group in optimizer.param_groups:
        names = {ids_to_name[id(p)] for p in group["params"]}
        if names <= head_names:
            assert group["lr"] == pytest.approx(1e-2 * 0.01)
        elif names <= backbone_names:
            assert group["lr"] == pytest.approx(1e-3 * 0.01)
        else:
            pytest.fail("optimizer group mixes head and backbone parameters")
    assert max(group_lrs) / min(group_lrs) == pytest.approx(10.0)


def test_finetune_fit_logs_val_acc(tmp_path):
    module = build_module(max_epochs=1, warmup_epochs=0)
    trainer = pl.Trainer(
        max_epochs=1,
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_progress_bar=False,
        enable_checkpointing=False,
        enable_model_summary=False,
        log_every_n_steps=1,
        num_sanity_val_steps=0,
    )
    loader = DataLoader(TinyImages(), batch_size=4)

    trainer.fit(module, train_dataloaders=loader, val_dataloaders=loader)

    logged = trainer.callback_metrics
    assert "val_acc" in logged
    assert 0.0 <= logged["val_acc"].item() <= 1.0


def finetune_config(tmp_path):
    return {
        "experiment": "demo",
        "trainer": {"accelerator": "cpu", "devices": 1, "precision": "32-true"},
        "finetune": {
            "max_epochs": 2,
            "warmup_epochs": 1,
            "lr_head": 0.01,
            "backbone_lr_mult": 0.1,
            "gradient_clip_val": 5.0,
            "patience": 3,
        },
    }


def trainer_for(config, stage, init=None, **kwargs):
    version = run.create_version(config["experiment"])
    return build_trainer(
        config,
        stage=stage,
        init=init,
        checkpoint_directory=run.checkpoint_dir(config, version, stage, init),
        log_directory=run.log_dir(config, version, stage, init),
        **kwargs,
    )


def test_build_finetune_trainer_monitors_val_acc(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "RUNS", tmp_path)
    config = finetune_config(tmp_path)
    trainer = trainer_for(config, "finetune", "distilled")

    assert trainer.max_epochs == 2
    checkpoint = trainer.checkpoint_callback
    assert checkpoint.monitor == "val_acc"
    assert checkpoint.mode == "max"
    assert checkpoint.filename == "best"
    assert Path(checkpoint.dirpath).name == "checkpoints"
    assert "finetune" in Path(checkpoint.dirpath).parts
    early_stopping = next(
        cb for cb in trainer.callbacks if isinstance(cb, pl.callbacks.EarlyStopping)
    )
    assert early_stopping.monitor == "val_acc"
    assert Path(checkpoint.dirpath).is_dir()


def test_build_finetune_trainer_can_skip_checkpointing(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "RUNS", tmp_path)
    trainer = trainer_for(finetune_config(tmp_path), "finetune", with_checkpoint=False)

    assert not any(isinstance(cb, pl.callbacks.ModelCheckpoint) for cb in trainer.callbacks)


def test_finetune_trainer_uses_configured_early_stopping(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "RUNS", tmp_path)
    config = finetune_config(tmp_path)
    config["finetune"]["early_stopping"] = {
        "enabled": True,
        "monitor": "val_loss",
        "mode": "min",
        "patience": 4,
        "min_delta": 0.001,
    }

    early_stopping = next(
        cb for cb in trainer_for(config, "finetune").callbacks
        if isinstance(cb, pl.callbacks.EarlyStopping)
    )

    assert early_stopping.monitor == "val_loss"
    assert early_stopping.mode == "min"
    assert early_stopping.patience == 4
    assert abs(early_stopping.min_delta) == 0.001


def test_finetune_trainer_can_skip_early_stopping(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "RUNS", tmp_path)
    config = finetune_config(tmp_path)
    config["finetune"]["early_stopping"] = {"enabled": False}

    assert not any(
        isinstance(cb, pl.callbacks.EarlyStopping)
        for cb in trainer_for(config, "finetune").callbacks
    )


def test_shared_step_has_no_teacher_kd_term():
    module = build_module(num_classes=3)
    batch = (torch.randn(4, 3, 8, 8), torch.arange(4) % 3)

    loss, accuracy = module._shared_step(batch)

    assert torch.isfinite(loss)
    assert 0.0 <= accuracy.item() <= 1.0
    assert not hasattr(module, "teacher")
