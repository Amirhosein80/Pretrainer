"""Trainer construction, epoch-level CSV logging, and training entry points."""

from __future__ import annotations

import csv
from pathlib import Path

import yaml

import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_lightning.loggers import Logger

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

_PREFERRED_COLUMNS = [
    "epoch",
    "learning_rate",
    "train_loss",
    "val_loss",
    "train_acc",
    "train_mixed_acc",
    "val_acc",
    "train_gram_loss",
    "val_gram_loss",
    "train_rkd_d_loss",
    "val_rkd_d_loss",
    "train_rkd_a_loss",
    "val_rkd_a_loss",
    "train_feature_loss",
    "val_feature_loss",
    "train_feat_smooth_l1_loss",
    "val_feat_smooth_l1_loss",
    "train_feat_cosine_loss",
    "val_feat_cosine_loss",
]


class EpochCSVLogger(Logger):
    """Logger that writes exactly one CSV row per completed epoch."""

    def __init__(self, log_directory, hparams_file=None):
        super().__init__()
        self._name = "epoch_csv"
        self._save_dir = Path(log_directory)
        self._hparams_file = Path(hparams_file) if hparams_file is not None else None
        self._epoch = None
        self._rows = {}

    @property
    def name(self):
        return self._name

    @property
    def version(self):
        return ""

    @property
    def experiment(self):
        return self

    @property
    def log_dir(self):
        return str(self._save_dir)

    @property
    def save_dir(self):
        return str(self._save_dir)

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

    def start_epoch(self, epoch):
        self._epoch = int(epoch)
        self._rows.setdefault(self._epoch, {"epoch": self._epoch})

    def log_metrics(self, metrics, step=None):
        if self._epoch is None:
            return
        row = self._rows.setdefault(self._epoch, {"epoch": self._epoch})
        for key, value in metrics.items():
            if key in {"epoch", "step"} or key.endswith("_step"):
                continue
            # Lightning exposes epoch aggregates as ``<name>_epoch`` when a
            # metric is logged for both step and epoch. Store the bare name so
            # the CSV always has stable train_*/val_* columns.
            if key.endswith("_epoch"):
                key = key.removesuffix("_epoch")
            row[key] = float(value.detach().cpu()) if torch.is_tensor(value) else float(value)

    def write_all(self):
        """Write buffered epoch rows after all epoch-end metrics are available."""
        for epoch in sorted(self._rows):
            self.write_epoch(epoch)

    def write_epoch(self, epoch):
        row = self._rows.get(epoch)
        if row is None:
            return
        path = Path(self.log_dir) / "metrics.csv"
        path.parent.mkdir(parents=True, exist_ok=True)

        write_header = not path.exists() or path.stat().st_size == 0
        if write_header:
            columns = [key for key in _PREFERRED_COLUMNS if key in row]
            columns += sorted(key for key in row if key not in columns)
        else:
            with path.open(encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle)
                columns = list(reader.fieldnames or [])
                existing_rows = list(reader)
            if any(existing.get("epoch") == str(epoch) for existing in existing_rows):
                self._rows.pop(epoch, None)
                return

            missing = sorted(key for key in row if key not in columns)
            if missing:
                # Expand the header without losing old rows. Appending a wider
                # row under an old header would corrupt the CSV.
                columns += missing
                temporary = path.with_name(f"{path.name}.tmp")
                with temporary.open("w", encoding="utf-8", newline="") as handle:
                    writer = csv.DictWriter(handle, fieldnames=columns)
                    writer.writeheader()
                    for existing in existing_rows:
                        writer.writerow(
                            {key: existing.get(key, "") for key in columns}
                        )
                temporary.replace(path)

        with path.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            if write_header:
                writer.writeheader()
            writer.writerow({key: row.get(key, "") for key in columns})
        self._rows.pop(epoch, None)


class EpochLogger(pl.Callback):
    """Start and finish CSV rows at epoch boundaries, without using global_step."""

    def __init__(self, csv_logger):
        super().__init__()
        self.csv_logger = csv_logger

    def on_train_epoch_start(self, trainer, pl_module):
        self.csv_logger.start_epoch(trainer.current_epoch)

    def on_fit_end(self, trainer, pl_module):
        self.csv_logger.write_all()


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
    """Pretrain the KD module inside an existing version folder."""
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
