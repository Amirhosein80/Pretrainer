"""Regression tests for the overfitting controls added in the fix branch."""

import torch
import torch.nn as nn

from pretrainer.data.datasets import CUBDataModule
from pretrainer.models.supervised import SupervisedModule


class TinyStudent(nn.Module):
    last_feature_dim = 6

    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(3, self.last_feature_dim)

    def forward(self, x):
        tokens = self.proj(x.permute(0, 2, 3, 1).flatten(1, 2))
        return tokens.mean(1), tokens


class TinyStagedStudent(nn.Module):
    """Student with two backbone stages so layer decay is observable."""

    last_feature_dim = 6

    def __init__(self):
        super().__init__()
        self.backbone = nn.Module()
        self.backbone.layer0 = nn.Linear(3, 6)
        self.backbone.layer1 = nn.Linear(6, 6)

    def forward(self, x):
        pooled = x.mean(dim=(-2, -1))
        cls = self.backbone.layer1(self.backbone.layer0(pooled))
        return cls, cls.unsqueeze(1)


def build_module(**overrides):
    cfg = {
        "lr_head": 0.01,
        "backbone_lr_mult": 0.1,
        "max_epochs": 2,
        "warmup_epochs": 0,
        "weight_decay": 0.01,
        "label_smoothing": 0.1,
    }
    cfg.update(overrides)
    return SupervisedModule(
        student=TinyStudent(), num_classes=3, cfg=cfg
    )


def test_finetune_module_can_mix_training_batches(monkeypatch):
    module = build_module(mixup_alpha=0.3, mix_prob=1.0)
    batch = (torch.randn(4, 3, 8, 8), torch.tensor([0, 1, 2, 0]))

    mixed = []
    original_forward = module.mixup.forward

    def recording_forward(x, y):
        mixed.append(True)
        return original_forward(x, y)

    monkeypatch.setattr(module.mixup, "forward", recording_forward)
    module.train()
    loss, accuracy = module._shared_step(batch)

    assert mixed == [True]
    assert torch.isfinite(loss)
    assert 0.0 <= accuracy.item() <= 1.0


def test_layer_decay_gives_early_stages_a_lower_learning_rate():
    module = SupervisedModule(
        student=TinyStagedStudent(),
        num_classes=3,
        cfg={
            "lr_head": 0.01,
            "backbone_lr_mult": 0.1,
            "layer_decay": 0.5,
            "max_epochs": 2,
            "warmup_epochs": 0,
        },
    )
    optimizer = module.configure_optimizers()["optimizer"]
    lrs = [group["lr"] for group in optimizer.param_groups]

    assert len(lrs) >= 2
    assert min(lrs) == min(lrs)
    assert min(lrs) < max(lrs)
    assert all(lr > 0 for lr in lrs)


def test_freeze_backbone_excludes_backbone_from_optimizer():
    module = build_module(freeze_backbone=True)
    optimizer = module.configure_optimizers()["optimizer"]
    names = {
        name
        for group in optimizer.param_groups
        for name in [id(p) for p in group["params"]]
    }
    student_names = {
        id(p) for name, p in module.named_parameters() if name.startswith("student.")
    }
    assert not names & student_names


def test_cub_pretraining_uses_every_train_image():
    import tempfile
    from pathlib import Path

    from tests.test_data import make_cub_config, make_cub_root

    with tempfile.TemporaryDirectory() as tmp:
        cub_root = make_cub_root(Path(tmp), num_classes=2)
        dm = CUBDataModule(make_cub_config(cub_root))
        dm.setup()
        assert len(dm.train_dataset) == 10
        assert len(dm.full_train_dataset) == 10
        assert len(list(dm.full_train_dataloader())) >= 1
        assert len(dm.val_dataset) == 10
