"""Trainer construction, epoch-level CSV logging, and training entry points."""

from __future__ import annotations

import csv
from pathlib import Path

import yaml

import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_lightning.loggers.csv_logs import CSVLogger, ExperimentWriter

from pretrainer.data.datasets import build_pretrain_datamodule
from pretrainer.models import KDPretrainModule
from pretrainer.utils.run import (
    artifacts_dir,
    get_logger,
    pca_path,
    set_seed,
)

logger = get_logger(__name__)

_MIN_MAX_AUTOTUNE_GPUS = 68
_MAX_AUTOTUNE_MODES = {"max-autotune", "max-autotune-no-cudagraphs"}


class EpochExperimentWriter(ExperimentWriter):
    """CSV writer that appends to an existing file and stores epoch rows only."""

    def _check_log_dir_exists(self) -> None:
        # Never delete previous metrics: resumed runs append to them.
        self._fs.makedirs(self.log_dir, exist_ok=True)

    def log_metrics(self, metrics_dict, step=None):
        """Record one epoch row without the ``step`` column."""
        self.metrics.append(
            {
                key: (value.item() if torch.is_tensor(value) else value)
                for key, value in metrics_dict.items()
            }
        )


class EpochCSVLogger(CSVLogger):
    """Lightning CSVLogger recording exactly one merged row per epoch.

    Built on Lightning's ``CSVLogger``: rows are saved to disk as soon as an
    epoch completes, and ``finalize`` (also called on interruption and
    failure) flushes everything buffered, so interrupted runs keep the epochs
    they completed. Per-step metric entries are merged into the epoch row and
    ``<name>_epoch`` aggregates are stored under their bare names, so the CSV
    contains epoch results only. Resumed versions append to the existing
    ``metrics.csv``; epochs already on disk are never rewritten.
    """

    def __init__(self, log_directory, hparams_file=None):
        path = Path(log_directory)
        super().__init__(
            save_dir=str(path.parent),
            name=path.name,
            version="",
            flush_logs_every_n_steps=1,
        )
        self._hparams_file = Path(hparams_file) if hparams_file is not None else None
        self._epoch = None
        self._pending: dict[int, dict[str, float]] = {}
        self._written_epochs: set[int] = set()

    @property
    def experiment(self) -> EpochExperimentWriter | None:
        if self._experiment is not None:
            return self._experiment
        self._fs.makedirs(self.root_dir, exist_ok=True)
        self._experiment = EpochExperimentWriter(log_dir=self.log_dir)
        return self._experiment

    def start_epoch(self, epoch):
        """Track the current training epoch and flush fully-logged earlier ones."""
        self._epoch = int(epoch)
        self.flush(complete_up_to=self._epoch)

    def log_metrics(self, metrics, step=None):
        """Buffer epoch-level metrics; per-step entries are merged or dropped."""
        if self._epoch is None:
            return  # outside a training epoch (validate/test/sanity check)
        row = self._pending.setdefault(self._epoch, {})
        for key, value in metrics.items():
            if key in {"epoch", "step"} or key.endswith("_step"):
                continue
            # Lightning exposes epoch aggregates as ``<name>_epoch`` when a
            # metric is logged for both step and epoch. Store the bare name so
            # the CSV always has stable train_*/val_* columns; the aggregate
            # arrives last and wins.
            if key.endswith("_epoch"):
                key = key.removesuffix("_epoch")
            row[key] = float(value.detach().cpu()) if torch.is_tensor(value) else float(value)

    def flush(self, complete_up_to=None):
        """Write buffered epoch rows; ``complete_up_to`` excludes newer epochs."""
        writer = self.experiment
        if writer is None:
            return
        self._load_written_epochs(writer)
        for epoch in sorted(self._pending):
            if complete_up_to is not None and epoch >= complete_up_to:
                continue
            if epoch in self._written_epochs:
                self._pending.pop(epoch, None)
                continue
            row = {"epoch": epoch, **self._pending.pop(epoch)}
            self._written_epochs.add(epoch)
            writer.log_metrics(row)
            writer.save()

    def finalize(self, status):
        """Flush everything still buffered, on success or failure alike."""
        self.flush()

    def log_hyperparams(self, params, *args, **kwargs):
        if self._hparams_file is None:
            return
        try:
            params = dict(params)
        except (TypeError, ValueError):
            params = vars(params)
        self._hparams_file.parent.mkdir(parents=True, exist_ok=True)
        self._hparams_file.write_text(
            yaml.safe_dump(params, sort_keys=False), encoding="utf-8"
        )

    def _load_written_epochs(self, writer):
        if self._written_epochs:
            return
        path = Path(writer.metrics_file_path)
        if not path.exists():
            return
        with path.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                if row.get("epoch"):
                    self._written_epochs.add(int(float(row["epoch"])))


class EpochLogger(pl.Callback):
    """Track the current training epoch for the CSV logger and flush rows."""

    def __init__(self, csv_logger):
        super().__init__()
        self.csv_logger = csv_logger

    def on_train_epoch_start(self, trainer, pl_module):
        self.csv_logger.start_epoch(trainer.current_epoch)

    def on_fit_end(self, trainer, pl_module):
        self.csv_logger.flush()


def build_trainer(config, stage=None, init=None, *, checkpoint_directory,
                  log_directory, hparams_file=None, resume=False, with_checkpoint=True):
    """Create a Lightning trainer writing to the explicit version directories."""
    stage_config = config["trainer"] if stage is None else config[stage]
    runtime_config = config["trainer"] if stage is None else config.get("trainer", {})

    monitor, mode = ("val_loss", "min") if stage is None else ("val_acc", "max")
    default_patience = stage_config.get("patience", 10 if stage is None else 8)

    trainer_options = {
        "max_epochs": stage_config["max_epochs"],
        "log_every_n_steps": stage_config.get("log_every_n_steps", 10),
        "gradient_clip_val": stage_config.get("gradient_clip_val"),
    }
    if stage is None:
        trainer_options["accumulate_grad_batches"] = stage_config.get(
            "accumulate_grad_batches", 1
        )
        trainer_options["deterministic"] = stage_config.get("deterministic", False)
    else:
        trainer_options["log_every_n_steps"] = 20
        trainer_options["gradient_clip_val"] = stage_config.get("gradient_clip_val", 5.0)

    Path(checkpoint_directory).mkdir(parents=True, exist_ok=True)
    Path(log_directory).mkdir(parents=True, exist_ok=True)

    csv_logger = EpochCSVLogger(log_directory, hparams_file=hparams_file)

    callbacks = [EpochLogger(csv_logger)]
    if with_checkpoint:
        callbacks.append(
            ModelCheckpoint(
                dirpath=str(checkpoint_directory),
                filename="best",
                save_last=True,
                save_top_k=1,
                every_n_epochs=1,
                monitor=monitor,
                mode=mode,
                auto_insert_metric_name=False,
                verbose=False,
            )
        )

    es_config = stage_config.get("early_stopping", {})
    if es_config.get("enabled", True):
        callbacks.append(
            EarlyStopping(
                monitor=es_config.get("monitor", monitor),
                mode=es_config.get("mode", mode),
                patience=es_config.get("patience", default_patience),
                min_delta=es_config.get("min_delta", 0.0),
            )
        )

    trainer_options.update(
        accelerator=runtime_config.get("accelerator", "auto"),
        devices=runtime_config.get("devices", 1),
        precision=runtime_config.get("precision", "32-true"),
        enable_checkpointing=with_checkpoint,
        callbacks=callbacks,
        logger=csv_logger,
    )
    return pl.Trainer(**trainer_options)


def compile_module(module, compile_config=None):
    """Compile the complete LightningModule with ``torch.compile``."""
    compile_config = dict(compile_config or {})
    if not compile_config.get("enabled", False):
        return module
    if not torch.cuda.is_available():
        logger.warning("compile.enabled is true but CUDA is unavailable; skipping torch.compile.")
        return module
    if not hasattr(torch, "compile"):
        logger.warning("torch.compile is unavailable; skipping.")
        return module

    sm_count = int(torch.cuda.get_device_properties(0).multi_processor_count)
    if sm_count < _MIN_MAX_AUTOTUNE_GPUS:
        import torch._inductor.config as inductor_config

        inductor_config.max_autotune = False
        inductor_config.max_autotune_gemm = False
        if compile_config.get("mode") in _MAX_AUTOTUNE_MODES:
            logger.warning(
                "compile.mode=%s needs >=%d SMs; this GPU has %d. "
                "Falling back to the default Inductor mode.",
                compile_config["mode"],
                _MIN_MAX_AUTOTUNE_GPUS,
                sm_count,
            )
            compile_config["mode"] = None

    kwargs = {"backend": compile_config.get("backend", "inductor")}
    for key in ("mode", "dynamic", "fullgraph"):
        if key in compile_config and compile_config[key] not in (None, "default"):
            kwargs[key] = compile_config[key]
    compiled = torch.compile(module, **kwargs)
    logger.info("LightningModule compiled with torch.compile (backend=%s).", kwargs["backend"])
    return compiled


def train(config, version, ckpt_path=None, resume=False,
          checkpoint_directory=None, log_directory=None, hparams_file=None):
    """Pretrain the KD module on the full official train split.

    Checkpoint selection and early stopping monitor ``val_loss`` on the
    validation split (the official val split, or the full official test split
    when the dataset has no validation split, ``val_is_test``).
    """
    set_seed(
        config["trainer"]["seed"],
        deterministic=config["trainer"].get("deterministic", False),
    )

    data_config = dict(config["data"])
    data_config["stage"] = "pretrain"
    datamodule = build_pretrain_datamodule(data_config)
    model_config = dict(config["model"])
    model_config.setdefault("max_epochs", config["trainer"]["max_epochs"])
    module = compile_module(
        KDPretrainModule(**model_config, pca_save_path=pca_path(config, version)),
        config.get("compile", {}),
    )

    trainer = build_trainer(
        config,
        checkpoint_directory=checkpoint_directory or artifacts_dir(config, version) / "checkpoints",
        log_directory=log_directory or artifacts_dir(config, version) / "logs",
        hparams_file=hparams_file,
        resume=resume,
    )
    trainer.fit(module, datamodule=datamodule, ckpt_path=ckpt_path)
    return trainer
