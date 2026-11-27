"""Tests for the Lightning-backed epoch-only CSV logger."""

import csv
from pathlib import Path

import torch
import pytorch_lightning as pl

from pretrainer.engine.training import EpochCSVLogger, EpochLogger, EpochExperimentWriter


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_logger_writes_one_row_per_epoch(tmp_path):
    logger = EpochCSVLogger(tmp_path / "logs")

    for epoch in (0, 1, 2):
        logger.start_epoch(epoch)
        logger.log_metrics({"train_loss": 1.0 - epoch, "epoch": epoch})
        logger.log_metrics({"val_loss": 0.5 + epoch, "val_acc": 0.6 + epoch * 0.1})
        logger.flush()

    rows = read_rows(Path(logger.log_dir) / "metrics.csv")

    assert len(rows) == 3
    assert [row["epoch"] for row in rows] == ["0", "1", "2"]
    assert rows[0]["train_loss"] == "1.0"
    assert rows[0]["val_loss"] == "0.5"
    assert rows[2]["val_acc"] == "0.8"
    assert not any("step" in row for row in rows)


def test_logger_merges_batches_of_one_epoch_into_one_row(tmp_path):
    logger = EpochCSVLogger(tmp_path / "logs")
    logger.start_epoch(0)
    logger.log_metrics({"train_loss": 1.0, "train_acc": 0.5})
    logger.log_metrics({"val_loss": 0.5, "val_acc": 0.6, "learning_rate": 0.001})
    logger.flush()

    rows = read_rows(Path(logger.log_dir) / "metrics.csv")

    assert len(rows) == 1
    assert rows[0]["train_loss"] == "1.0"
    assert rows[0]["val_loss"] == "0.5"
    assert rows[0]["learning_rate"] == "0.001"


def test_logger_flushes_completed_epochs_when_a_new_one_starts(tmp_path):
    logger = EpochCSVLogger(tmp_path / "logs")
    logger.start_epoch(0)
    logger.log_metrics({"train_loss": 1.0, "val_loss": 0.5})

    path = Path(logger.log_dir) / "metrics.csv"
    assert not path.exists()  # epoch 0 not flushed yet

    logger.start_epoch(1)  # epoch 0 is complete now

    assert [row["epoch"] for row in read_rows(path)] == ["0"]
    # epoch 1 stays buffered until it completes
    assert len(read_rows(path)) == 1


def test_logger_ignores_step_metrics(tmp_path):
    logger = EpochCSVLogger(tmp_path / "logs")
    logger.start_epoch(0)
    logger.log_metrics({"train_loss": 1.0, "train_loss_step": 0.2})
    logger.flush()

    rows = read_rows(Path(logger.log_dir) / "metrics.csv")

    assert len(rows) == 1
    assert "train_loss_step" not in rows[0]


def test_logger_normalizes_lightning_epoch_aliases(tmp_path):
    logger = EpochCSVLogger(tmp_path / "logs")
    logger.start_epoch(0)
    logger.log_metrics(
        {
            "train_loss_step": 0.1,
            "train_loss_epoch": 1.0,
            "val_loss_epoch": 2.0,
            "epoch": 0,
        }
    )
    logger.flush()

    rows = read_rows(Path(logger.log_dir) / "metrics.csv")

    assert len(rows) == 1
    assert rows[0]["train_loss"] == "1.0"
    assert rows[0]["val_loss"] == "2.0"
    assert not any(key.endswith("_step") for key in rows[0])
    assert not any(key.endswith("_epoch") for key in rows[0])


def test_logger_skips_metrics_outside_training_epochs(tmp_path):
    logger = EpochCSVLogger(tmp_path / "logs")
    logger.log_metrics({"val_loss": 0.5})  # e.g. sanity check or trainer.validate
    logger.finalize("success")

    assert not (Path(logger.log_dir) / "metrics.csv").exists()


def test_finalize_flushes_buffered_epochs(tmp_path):
    logger = EpochCSVLogger(tmp_path / "logs")
    for epoch in (0, 1):
        logger.start_epoch(epoch)
        logger.log_metrics({"train_loss": float(epoch), "val_loss": float(epoch)})

    logger.finalize("failed")  # e.g. interrupted run

    rows = read_rows(Path(logger.log_dir) / "metrics.csv")
    assert [row["epoch"] for row in rows] == ["0", "1"]


def test_resume_appends_without_deleting_old_rows(tmp_path):
    first = EpochCSVLogger(tmp_path / "logs")
    first.start_epoch(0)
    first.log_metrics({"train_loss": 1.0})
    first.flush()

    second = EpochCSVLogger(tmp_path / "logs")
    second.start_epoch(1)
    second.log_metrics({"train_loss": 2.0, "val_loss": 0.5})
    second.flush()

    path = Path(second.log_dir) / "metrics.csv"
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        header = reader.fieldnames
        rows = list(reader)

    assert header == ["epoch", "train_loss", "val_loss"]
    assert [row["epoch"] for row in rows] == ["0", "1"]
    assert rows[0]["val_loss"] == ""
    assert rows[1]["val_loss"] == "0.5"


def test_resume_skips_epochs_already_in_the_csv(tmp_path):
    first = EpochCSVLogger(tmp_path / "logs")
    first.start_epoch(0)
    first.log_metrics({"train_loss": 1.0})
    first.flush()

    second = EpochCSVLogger(tmp_path / "logs")
    second.start_epoch(0)
    second.log_metrics({"train_loss": 9.0})
    second.flush()

    rows = read_rows(Path(second.log_dir) / "metrics.csv")

    assert len(rows) == 1
    assert rows[0]["train_loss"] == "1.0"


def test_writer_handles_tensor_values(tmp_path):
    writer = EpochExperimentWriter(log_dir=str(tmp_path))
    writer.log_metrics({"train_loss": torch.tensor(0.5)})

    writer.save()
    rows = read_rows(tmp_path / "metrics.csv")

    assert rows[0]["train_loss"] == "0.5"
    assert "step" not in rows[0]


def test_log_hyperparams_writes_the_version_hparams_file(tmp_path):
    hparams_file = tmp_path / "version" / "hparams.yaml"
    logger = EpochCSVLogger(tmp_path / "logs", hparams_file=hparams_file)

    logger.log_hyperparams({"lr": 0.001})

    assert "lr: 0.001" in hparams_file.read_text(encoding="utf-8")


def test_logger_without_hparams_file_writes_nothing(tmp_path):
    logger = EpochCSVLogger(tmp_path / "logs")

    logger.log_hyperparams({"lr": 0.001})

    assert not (tmp_path / "logs" / "hparams.yaml").exists()


def test_trainer_integration_writes_rows_to_the_log_directory(tmp_path):
    log_directory = tmp_path / "artifacts" / "logs"
    logger = EpochCSVLogger(log_directory)

    trainer = pl.Trainer(
        max_epochs=2,
        accelerator="cpu",
        devices=1,
        logger=logger,
        callbacks=[EpochLogger(logger)],
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
        log_every_n_steps=1,
    )

    trainer.fit(
        _TinyModule(),
        train_dataloaders=torch.utils.data.DataLoader(_TinyDataset(), batch_size=2),
        val_dataloaders=torch.utils.data.DataLoader(_TinyDataset(), batch_size=2),
    )

    rows = read_rows(log_directory / "metrics.csv")
    assert [row["epoch"] for row in rows] == ["0", "1"]
    assert all(row["train_loss"] and row["val_loss"] for row in rows)
    assert rows[0]["learning_rate"] != ""


class _TinyDataset(torch.utils.data.Dataset):
    def __len__(self):
        return 6

    def __getitem__(self, index):
        return torch.zeros(1), torch.zeros(1)


class _TinyModule(pl.LightningModule):
    def __init__(self):
        super().__init__()
        self.parameter = torch.nn.Parameter(torch.zeros(1))

    def training_step(self, batch, batch_idx):
        loss = self.parameter * 0 + float(batch_idx % 3)
        self.log("train_loss", loss, on_step=False, on_epoch=True, batch_size=1)
        return loss

    def validation_step(self, batch, batch_idx):
        self.log("val_loss", 1.0, on_step=False, on_epoch=True, batch_size=1)

    def on_validation_epoch_end(self):
        self.log("learning_rate", 0.1, on_step=False, on_epoch=True)

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.1)
