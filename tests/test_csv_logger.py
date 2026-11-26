"""Tests for the epoch-only CSV logger."""

import csv

import pytorch_lightning as pl
import pytest
import torch
from pytorch_lightning.callbacks import LearningRateMonitor
from torch.utils.data import DataLoader, TensorDataset

from pretrainer.engine.training import EpochCSVLogger, EpochTracker


class TinyModule(pl.LightningModule):
    def __init__(self):
        super().__init__()
        self.layer = torch.nn.Linear(1, 1)

    def training_step(self, batch, batch_idx):
        loss = self.layer(batch[0]).pow(2).mean()
        self.log("train_loss", loss, on_step=False, on_epoch=True)
        return loss

    def validation_step(self, batch, batch_idx):
        loss = self.layer(batch[0]).pow(2).mean()
        self.log("val_loss", loss, on_step=False, on_epoch=True)

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.1)


def test_epoch_csv_logger_writes_one_row_per_epoch(tmp_path):
    loader = DataLoader(TensorDataset(torch.randn(8, 1)), batch_size=4)
    trainer = pl.Trainer(
        max_epochs=2,
        accelerator="cpu",
        devices=1,
        logger=EpochCSVLogger(save_dir=str(tmp_path), name="logs"),
        callbacks=[LearningRateMonitor(logging_interval="epoch")],
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        log_every_n_steps=1,
        num_sanity_val_steps=0,
    )

    trainer.fit(TinyModule(), train_dataloaders=loader, val_dataloaders=loader)

    path = sorted((tmp_path / "logs").glob("version_*/metrics.csv"))[-1]
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    assert len(rows) == 2
    assert [row["epoch"] for row in rows] == ["0", "1"]
    for row in rows:
        assert row["train_loss"]
        assert row["val_loss"]
        assert any(key.startswith("lr-") for key in row)
        assert not any(key.endswith("_step") for key in row)


class KeylessLogger(pl.Callback):
    """Mimics OverfitMonitor: a keyless metric logged at validation end."""

    def on_validation_epoch_end(self, trainer, pl_module):
        trainer.logger.log_metrics(
            {"overfit/gap": 0.123 + trainer.current_epoch},
            step=int(trainer.global_step),
        )


class StepLoggingModule(TinyModule):
    def training_step(self, batch, batch_idx):
        loss = self.layer(batch[0]).pow(2).mean()
        self.log("train_loss", loss, on_step=True, on_epoch=True)
        return loss


def test_epoch_csv_logger_attributes_keyless_metrics_to_the_right_epoch(tmp_path):
    loader = DataLoader(TensorDataset(torch.randn(8, 1)), batch_size=4)
    logger = EpochCSVLogger(save_dir=str(tmp_path), name="logs")
    trainer = pl.Trainer(
        max_epochs=2,
        accelerator="cpu",
        devices=1,
        logger=logger,
        callbacks=[
            EpochTracker(logger),
            LearningRateMonitor(logging_interval="epoch"),
            KeylessLogger(),
        ],
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        log_every_n_steps=1,
        num_sanity_val_steps=0,
    )

    trainer.fit(StepLoggingModule(), train_dataloaders=loader, val_dataloaders=loader)

    path = sorted((tmp_path / "logs").glob("version_*/metrics.csv"))[-1]
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    assert [row["epoch"] for row in rows] == ["0", "1"]
    for epoch, row in enumerate(rows):
        # The keyless callback metric must land in the epoch that produced it.
        assert float(row["overfit/gap"]) == pytest.approx(0.123 + epoch)
        assert row["val_loss"]
        # Every metric logged during the epoch is present, including on_step.
        assert row["train_loss_epoch"]
        assert row["train_loss_step"]
        assert any(key.startswith("lr-") for key in row)
