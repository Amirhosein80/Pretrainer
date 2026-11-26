"""Trainer construction, epoch-level CSV logging, and training entry points."""

from __future__ import annotations

import csv
from pathlib import Path

import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_lightning.loggers import Logger

from pretrainer.data.datasets import build_pretrain_datamodule
from pretrainer.models import KDPretrainModule
from pretrainer.utils.run import (
    checkpoint_dir,
    ensure_experiment_dirs,
    experiment_name,
    get_logger,
    log_dir,
    reset_metrics_log,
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

    def __init__(self, save_dir, name):
        super().__init__()
        self._name = name
        self._save_dir = Path(save_dir) / name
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

    def log_hyperparams(self, params):
        pass

    def start_epoch(self, epoch):
        self._epoch = int(epoch)
        self._rows.setdefault(self._epoch, {"epoch": self._epoch})

    def log_metrics(self, metrics, step=None):
        if self._epoch is None:
            return
        row = self._rows.setdefault(self._epoch, {"epoch": self._epoch})
        for key, value in metrics.items():
            if key == "epoch" or key.endswith("_step"):
                continue
            row[key] = float(value.detach().cpu()) if torch.is_tensor(value) else float(value)

    def write_all(self):
        """Write buffered epoch rows after all epoch-end metrics are available."""
        for epoch in sorted(self._rows):
            self.write_epoch(epoch)

    def write_epoch(self, epoch):
        row = self._rows.pop(epoch, None)
        if row is None:
            return
        path = Path(self.log_dir) / "metrics.csv"
        path.parent.mkdir(parents=True, exist_ok=True)

        write_header = not path.exists()
        if not write_header:
            with path.open(encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle)
                columns = list(reader.fieldnames or [])
                if any(existing["epoch"] == str(epoch) for existing in reader):
                    return
            columns += [key for key in row if key not in columns]
        else:
            columns = [key for key in _PREFERRED_COLUMNS if key in row]
            columns += sorted(key for key in row if key not in columns)

        with path.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            if write_header:
                writer.writeheader()
            writer.writerow({key: row.get(key, "") for key in columns})


class EpochLogger(pl.Callback):
    """Start and finish CSV rows at epoch boundaries, without using global_step."""

    def __init__(self, csv_logger):
        super().__init__()
        self.csv_logger = csv_logger

    def on_train_epoch_start(self, trainer, pl_module):
        self.csv_logger.start_epoch(trainer.current_epoch)

    def on_fit_end(self, trainer, pl_module):
        self.csv_logger.write_all()


def build_trainer(config, stage=None, init=None, resume=False, with_checkpoint=True):
    """Create a fixed-path Lightning trainer for stage 1 or a supervised stage."""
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

    ensure_experiment_dirs(config, stage, init)
    if not resume:
        reset_metrics_log(config, stage, init)

    csv_logger = EpochCSVLogger(
        save_dir=str(log_dir(config, stage, init).parent),
        name=experiment_name(config, stage, init),
    )

    callbacks = [EpochLogger(csv_logger)]
    if with_checkpoint:
        callbacks.append(
            ModelCheckpoint(
                dirpath=checkpoint_dir(config, stage, init),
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


def train(config, ckpt_path=None, resume=False):
    """Pretrain the KD module with the given configuration."""
    set_seed(
        config["trainer"]["seed"],
        deterministic=config["trainer"].get("deterministic", False),
    )

    data_config = dict(config["data"])
    data_config["stage"] = "pretrain"
    datamodule = build_pretrain_datamodule(data_config)
    model_config = dict(config["model"])
    model_config.setdefault("max_epochs", config["trainer"]["max_epochs"])
    module = compile_module(KDPretrainModule(**model_config), config.get("compile", {}))

    trainer = build_trainer(config, resume=resume)
    trainer.fit(module, datamodule=datamodule, ckpt_path=ckpt_path)
    return trainer
