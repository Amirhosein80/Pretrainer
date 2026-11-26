"""Tests for the shared AdamW + warmup + cosine scheduler builder."""

from types import SimpleNamespace

import pytest
import torch.nn as nn
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

from pretrainer.models import CompiledLightningModule


class TinyModel(CompiledLightningModule):
    """Minimal module exposing only the attributes the scheduler builder reads."""

    def __init__(self, warmup_epochs, max_epochs):
        super().__init__()
        self.layer = nn.Linear(2, 2)
        self.warmup_epochs = warmup_epochs
        self.max_epochs = max_epochs

    def build(self, groups=None):
        if groups is None:
            groups = [{"params": self.layer.parameters()}]
        return self._optimizer_and_scheduler(groups, base_lr=1e-3, eta_min=1e-5)


def test_warmup_zero_uses_only_cosine_decay():
    config = TinyModel(warmup_epochs=0, max_epochs=4).build()

    assert isinstance(config["lr_scheduler"]["scheduler"], CosineAnnealingLR)
    assert config["optimizer"].param_groups[0]["lr"] == pytest.approx(1e-3)


def test_warmup_steps_follow_the_epoch_fraction():
    model = TinyModel(warmup_epochs=1, max_epochs=4)
    model._trainer = SimpleNamespace(estimated_stepping_batches=40, datamodule=None)

    scheduler = model.build()["lr_scheduler"]["scheduler"]

    assert isinstance(scheduler, SequentialLR)
    assert isinstance(scheduler._schedulers[0], LinearLR)
    assert scheduler._schedulers[0].total_iters == 10
    assert scheduler._schedulers[1].T_max == 30


def test_epoch_accumulation_weights_the_final_partial_batch():
    model = TinyModel(warmup_epochs=0, max_epochs=1)
    model._reset_metrics()
    model._accumulate("train_loss", 10.0, 4)
    model._accumulate("train_loss", 2.0, 1)

    mean = model._metric_sums["train_loss"] / model._metric_counts["train_loss"]

    assert mean == pytest.approx((10.0 * 4 + 2.0) / 5)


def test_warmup_steps_are_capped_at_total_steps():
    model = TinyModel(warmup_epochs=2, max_epochs=2)
    model._trainer = SimpleNamespace(estimated_stepping_batches=1, datamodule=None)

    scheduler = model.build()["lr_scheduler"]["scheduler"]

    assert scheduler._schedulers[0].total_iters == 1
    assert scheduler._milestones == [1]


