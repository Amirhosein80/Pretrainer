"""Tests for the epoch-only CSV logger."""

import csv
from pathlib import Path

from pretrainer.engine.training import EpochCSVLogger


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_logger_writes_one_row_per_epoch(tmp_path):
    logger = EpochCSVLogger(tmp_path)

    for epoch in (0, 1, 2):
        logger.start_epoch(epoch)
        logger.log_metrics({"train_loss": 1.0 - epoch, "epoch": epoch})
        logger.log_metrics({"val_loss": 0.5 + epoch, "val_acc": 0.6 + epoch * 0.1})
        logger.write_epoch(epoch)

    rows = read_rows(Path(logger.log_dir) / "metrics.csv")

    assert len(rows) == 3
    assert [row["epoch"] for row in rows] == ["0", "1", "2"]
    assert rows[0]["train_loss"] == "1.0"
    assert rows[0]["val_loss"] == "0.5"
    assert rows[2]["val_acc"] == "0.8"


def test_logger_ignores_step_metrics(tmp_path):
    logger = EpochCSVLogger(tmp_path)
    logger.start_epoch(0)
    logger.log_metrics({"train_loss": 1.0, "train_loss_step": 0.2})
    logger.write_epoch(0)

    rows = read_rows(Path(logger.log_dir) / "metrics.csv")

    assert len(rows) == 1
    assert "train_loss_step" not in rows[0]


def test_logger_does_not_write_unfinished_epochs(tmp_path):
    logger = EpochCSVLogger(tmp_path)
    logger.start_epoch(0)
    logger.log_metrics({"train_loss": 1.0})

    assert not (Path(logger.log_dir) / "metrics.csv").exists()


def test_write_all_flushes_buffered_epochs(tmp_path):
    logger = EpochCSVLogger(tmp_path)
    for epoch in (0, 1):
        logger.start_epoch(epoch)
        logger.log_metrics({"train_loss": float(epoch), "val_loss": float(epoch)})

    logger.write_all()
    rows = read_rows(Path(logger.log_dir) / "metrics.csv")

    assert [row["epoch"] for row in rows] == ["0", "1"]


def test_header_uses_preferred_columns_then_sorted_keys(tmp_path):
    logger = EpochCSVLogger(tmp_path)
    logger.start_epoch(0)
    logger.log_metrics(
        {"zeta": 1.0, "alpha": 2.0, "train_loss": 3.0, "val_loss": 4.0}
    )
    logger.write_epoch(0)

    with (Path(logger.log_dir) / "metrics.csv").open(encoding="utf-8", newline="") as handle:
        header = csv.DictReader(handle).fieldnames

    assert header == ["epoch", "train_loss", "val_loss", "alpha", "zeta"]


def test_logger_normalizes_lightning_epoch_aliases(tmp_path):
    logger = EpochCSVLogger(tmp_path)
    logger.start_epoch(0)
    logger.log_metrics(
        {
            "train_loss_step": 0.1,
            "train_loss_epoch": 1.0,
            "val_loss_epoch": 2.0,
            "epoch": 0,
        }
    )
    logger.write_all()

    rows = read_rows(Path(logger.log_dir) / "metrics.csv")

    assert len(rows) == 1
    assert rows[0]["train_loss"] == "1.0"
    assert rows[0]["val_loss"] == "2.0"
    assert not any(key.endswith("_step") for key in rows[0])
    assert not any(key.endswith("_epoch") for key in rows[0])


def test_resume_expands_the_header_without_corrupting_old_rows(tmp_path):
    first = EpochCSVLogger(tmp_path)
    first.start_epoch(0)
    first.log_metrics({"train_loss": 1.0})
    first.write_all()

    second = EpochCSVLogger(tmp_path)
    second.start_epoch(1)
    second.log_metrics({"train_loss": 2.0, "val_loss": 0.5})
    second.write_all()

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
    first = EpochCSVLogger(tmp_path)
    first.start_epoch(0)
    first.log_metrics({"train_loss": 1.0})
    first.write_all()

    second = EpochCSVLogger(tmp_path)
    second.start_epoch(0)
    second.log_metrics({"train_loss": 9.0})
    second.write_all()

    rows = read_rows(Path(second.log_dir) / "metrics.csv")

    assert len(rows) == 1
    assert rows[0]["train_loss"] == "1.0"
