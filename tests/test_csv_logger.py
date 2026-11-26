"""Tests for the epoch-only CSV logger."""

import csv
from pathlib import Path

from pretrainer.engine.training import EpochCSVLogger


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_logger_writes_one_row_per_epoch(tmp_path):
    logger = EpochCSVLogger(save_dir=str(tmp_path), name="demo")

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
    logger = EpochCSVLogger(save_dir=str(tmp_path), name="demo")
    logger.start_epoch(0)
    logger.log_metrics({"train_loss": 1.0, "train_loss_step": 0.2})
    logger.write_epoch(0)

    rows = read_rows(Path(logger.log_dir) / "metrics.csv")

    assert len(rows) == 1
    assert "train_loss_step" not in rows[0]


def test_logger_does_not_write_unfinished_epochs(tmp_path):
    logger = EpochCSVLogger(save_dir=str(tmp_path), name="demo")
    logger.start_epoch(0)
    logger.log_metrics({"train_loss": 1.0})

    assert not (Path(logger.log_dir) / "metrics.csv").exists()


def test_write_all_flushes_buffered_epochs(tmp_path):
    logger = EpochCSVLogger(save_dir=str(tmp_path), name="demo")
    for epoch in (0, 1):
        logger.start_epoch(epoch)
        logger.log_metrics({"train_loss": float(epoch), "val_loss": float(epoch)})

    logger.write_all()
    rows = read_rows(Path(logger.log_dir) / "metrics.csv")

    assert [row["epoch"] for row in rows] == ["0", "1"]
