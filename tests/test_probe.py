"""Tests for the standalone head-only linear probe."""

import pytorch_lightning as pl
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from pretrainer.engine.training import build_trainer
from pretrainer.models.supervised import SupervisedModule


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
    cfg = {"lr_head": 1e-3, "max_epochs": 4, "warmup_epochs": 1,
           "weight_decay": 0.01, "label_smoothing": 0.0}
    cfg.update(overrides)
    return SupervisedModule(
        student=TinyStudent(),
        num_classes=overrides.get("num_classes", 3),
        cfg=cfg,
        mode="probe",
    )


# ------------------------------------------------------------------ module


def test_probe_freezes_the_backbone_and_keeps_it_in_eval():
    module = build_module()

    assert all(not p.requires_grad for p in module.student.parameters())
    assert all(p.requires_grad for p in module.head.parameters())
    assert not module.student.training

    module.train()  # Lightning's train() must not flip the frozen backbone
    assert module.student.training is False
    assert module.head.training


def test_forward_pools_tokens_and_applies_the_head():
    module = build_module(num_classes=5)

    logits = module(torch.randn(2, 3, 8, 8))

    assert logits.shape == (2, 5)


def test_probe_does_not_produce_backbone_gradients():
    module = build_module()
    batch = (torch.randn(4, 3, 8, 8), torch.arange(4) % 3)

    loss, _ = module._shared_step(batch)
    loss.backward()

    assert all(p.grad is None for p in module.student.parameters())
    assert module.head[1].weight.grad is not None


def test_optimizer_contains_only_head_parameters():
    module = build_module()
    optimizer = module.configure_optimizers()["optimizer"]
    head_ids = {id(p) for p in module.head.parameters()}

    for group in optimizer.param_groups:
        assert group["params"]
        assert all(id(p) in head_ids for p in group["params"])
    assert len(head_ids) == sum(len(g["params"]) for g in optimizer.param_groups)


def test_probe_fit_logs_val_acc():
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


# ----------------------------------------------------------------- trainer


def probe_config(tmp_path):
    return {
        "output_dir": str(tmp_path / "run"),
        "trainer": {"accelerator": "cpu", "devices": 1, "precision": "32-true"},
        "finetune": {"max_epochs": 9, "patience": 3},
        "probe": {"max_epochs": 2, "patience": 5, "gradient_clip_val": 1.0},
    }


def test_build_finetune_trainer_reads_the_probe_section(tmp_path):
    config = probe_config(tmp_path)

    trainer = build_trainer(config, section="probe", tag="probe")

    assert trainer.max_epochs == 2
    checkpoint = trainer.checkpoint_callback
    assert checkpoint.monitor == "val_acc"
    assert checkpoint.mode == "max"
    assert str(checkpoint.dirpath) == str(
        tmp_path / "run" / "version_0" / "probe" / "checkpoints"
    )
    early_stopping = next(
        cb for cb in trainer.callbacks if isinstance(cb, pl.callbacks.EarlyStopping)
    )
    assert early_stopping.patience == 5
    lr_monitor = next(
        cb for cb in trainer.callbacks if isinstance(cb, pl.callbacks.LearningRateMonitor)
    )
    assert lr_monitor.logging_interval == "epoch"


def test_probe_trainer_uses_configured_early_stopping(tmp_path):
    config = probe_config(tmp_path)
    config["probe"]["early_stopping"] = {
        "enabled": True,
        "monitor": "val_loss",
        "mode": "min",
        "patience": 2,
        "min_delta": 0.01,
    }

    trainer = build_trainer(config, section="probe", tag="probe")

    early_stopping = next(
        cb for cb in trainer.callbacks if isinstance(cb, pl.callbacks.EarlyStopping)
    )
    assert early_stopping.monitor == "val_loss"
    assert early_stopping.mode == "min"
    assert early_stopping.patience == 2
    assert abs(early_stopping.min_delta) == 0.01


def test_probe_trainer_can_skip_early_stopping(tmp_path):
    config = probe_config(tmp_path)
    config["probe"]["early_stopping"] = {"enabled": False}

    trainer = build_trainer(config, section="probe", tag="probe")

    assert not any(isinstance(cb, pl.callbacks.EarlyStopping) for cb in trainer.callbacks)
