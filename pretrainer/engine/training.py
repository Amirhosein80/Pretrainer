"""Trainer construction, epoch-only CSV logging, and the training entry points."""

from __future__ import annotations

from pathlib import Path

import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger
from pytorch_lightning.utilities.rank_zero import rank_zero_only

from pretrainer.data.datasets import build_pretrain_datamodule
from pretrainer.models.kd import KDPretrainModule
from pretrainer.utils.run import (
    get_logger,
    resolve_version,
    run_dir,
    set_seed,
)

logger = get_logger(__name__)

_MIN_MAX_AUTOTUNE_GPUS = 68
_MAX_AUTOTUNE_MODES = {"max-autotune", "max-autotune-no-cudagraphs"}


class EpochCSVLogger(CSVLogger):
    """``CSVLogger`` that buffers an epoch's metrics and writes them as one row."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._epoch_rows = {}
        self._epoch_steps = {}
        self._last_epoch = None
        self._last_step = None
        self._current_epoch = None

    def set_epoch(self, epoch):
        """Tell the logger which epoch is currently running (callback-driven)."""
        self._current_epoch = int(epoch)

    def _prefixed(self, metrics):
        metrics = dict(metrics)
        metrics.pop("step", None)
        if not self._prefix:
            return metrics
        return {
            f"{self._prefix}{self.LOGGER_JOIN_CHAR}{key}": value
            for key, value in metrics.items()
        }

    def _resolve_epoch(self, metrics, step):
        """Explicit ``epoch`` keys win; then the tracked epoch; then a step guess."""
        raw = metrics.get("epoch")
        if raw is not None:
            try:
                return int(raw)
            except (TypeError, ValueError):
                pass
        if self._current_epoch is not None:
            return self._current_epoch
        if self._last_epoch is None:
            return 0
        if step is not None and self._last_step is not None and int(step) > self._last_step:
            return self._last_epoch + 1
        return self._last_epoch

    def _write_epoch(self, epoch):
        metrics = self._epoch_rows.pop(epoch, None)
        if metrics is None:
            return
        step = self._epoch_steps.pop(epoch, epoch)
        metrics = dict(metrics)
        metrics.setdefault("epoch", epoch)
        self.experiment.log_metrics(metrics, step)

    @rank_zero_only
    def log_metrics(self, metrics, step=None):
        epoch = self._resolve_epoch(metrics, step)
        self._current_epoch = epoch
        metrics = self._prefixed(metrics)

        # Metrics for a new epoch mean every older epoch is complete.
        completed = sorted(e for e in self._epoch_rows if e < epoch)
        for old in completed:
            self._write_epoch(old)
        if completed:
            self.experiment.save()

        self._epoch_rows.setdefault(epoch, {}).update(metrics)
        if step is not None:
            self._epoch_steps[epoch] = max(self._epoch_steps.get(epoch, 0), int(step))

        self._last_epoch = epoch if self._last_epoch is None else max(self._last_epoch, epoch)
        if step is not None:
            self._last_step = (
                int(step) if self._last_step is None else max(self._last_step, int(step))
            )

    @rank_zero_only
    def save(self):
        """Flush completed epochs; the current one waits for its next metrics."""
        if self._last_epoch is not None:
            for epoch in sorted(e for e in self._epoch_rows if e < self._last_epoch):
                self._write_epoch(epoch)
        self.experiment.save()

    @rank_zero_only
    def finalize(self, status):
        """Flush the last epoch before closing the experiment."""
        if self._experiment is None:
            return
        for epoch in sorted(self._epoch_rows):
            self._write_epoch(epoch)
        self.experiment.save()


class EpochTracker(pl.Callback):
    """Keep :class:`EpochCSVLogger` in sync with Lightning's current epoch."""

    def __init__(self, logger):
        super().__init__()
        self.logger = logger

    def _sync(self, trainer):
        if isinstance(self.logger, EpochCSVLogger):
            self.logger.set_epoch(trainer.current_epoch)

    def on_train_epoch_start(self, trainer, pl_module):
        self._sync(trainer)

    def on_validation_epoch_start(self, trainer, pl_module):
        self._sync(trainer)


class OverfitMonitor(pl.Callback):
    """Log train/validation gaps once per validation epoch and warn when large."""

    def __init__(self, loss_gap_warn=0.15, acc_gap_warn=0.25, prefix="overfit"):
        self.loss_gap_warn = float(loss_gap_warn)
        self.acc_gap_warn = float(acc_gap_warn)
        self.prefix = prefix
        self._warned = False

    @staticmethod
    def _value(metrics, key):
        value = metrics.get(key)
        if value is None:
            return None
        try:
            return float(value.detach().cpu()) if hasattr(value, "detach") else float(value)
        except (TypeError, ValueError):
            return None

    def on_validation_epoch_end(self, trainer, pl_module):
        if trainer.sanity_checking:
            return

        metrics = trainer.callback_metrics
        train_loss = self._value(metrics, "train_loss")
        val_loss = self._value(metrics, "val_loss")
        train_acc = self._value(metrics, "train_acc")
        val_acc = self._value(metrics, "val_acc")

        logged = {}
        if train_loss is not None and val_loss is not None:
            logged[f"{self.prefix}/train_val_loss_gap"] = val_loss - train_loss
        if train_acc is not None and val_acc is not None:
            logged[f"{self.prefix}/train_val_acc_gap"] = train_acc - val_acc
        if not logged:
            return

        logged["epoch"] = trainer.current_epoch
        trainer.logger.log_metrics(logged, step=int(trainer.global_step))

        loss_gap = logged.get(f"{self.prefix}/train_val_loss_gap")
        acc_gap = logged.get(f"{self.prefix}/train_val_acc_gap")
        if not self._warned and (
            (loss_gap is not None and loss_gap > self.loss_gap_warn)
            or (acc_gap is not None and acc_gap > self.acc_gap_warn)
        ):
            logger.warning(
                "OverfitMonitor: gap is growing (loss_gap=%s, acc_gap=%s). "
                "Consider stronger augmentation, mixup, layer decay, or earlier stopping.",
                None if loss_gap is None else round(loss_gap, 4),
                None if acc_gap is None else round(acc_gap, 4),
            )
            self._warned = True


def build_trainer(
    config,
    section=None,
    tag="logs",
    with_checkpoint=True,
    callbacks=None,
    **overrides,
):
    """Create a Lightning trainer for stage 1 (``section=None``) or a supervised stage.

    All stages reuse the version allocated by stage 1; control runs are nested
    under the main stage folder. Stage-specific policy (monitor, checkpoint
    filename/position, version allocation) is chosen by ``section``.
    """
    stage_config = config["trainer"] if section is None else config[section]
    runtime_config = config["trainer"] if section is None else config.get("trainer", {})

    if section is None:
        version_path = run_dir(config, resolve_version(config, allocate=True))
        logger_version = "logs"
        monitor, mode = "val_loss", "min"
        default_patience = stage_config.get("patience", 10)
        checkpoint_name = "epoch={epoch:02d}-val_loss={val_loss:.4f}"
        save_last = config.get("checkpoint", {}).get("save_last", True)
        save_top_k = config.get("checkpoint", {}).get("save_top_k", 1)
        trainer_options = {
            "max_epochs": stage_config["max_epochs"],
            "log_every_n_steps": stage_config.get("log_every_n_steps", 10),
            "gradient_clip_val": stage_config.get("gradient_clip_val"),
            "accumulate_grad_batches": stage_config.get("accumulate_grad_batches", 1),
            "deterministic": stage_config.get("deterministic", False),
        }
        checkpoint_dirpath = version_path / "checkpoints"
    else:
        version_path = run_dir(config)
        logger_version = (
            "finetune/" + tag[len("finetune_"):]
            if tag.startswith("finetune_")
            else tag
        )
        monitor, mode = "val_acc", "max"
        default_patience = stage_config.get("patience", 8)
        checkpoint_name = "epoch={epoch:02d}-val_acc={val_acc:.4f}"
        save_last = True
        save_top_k = 1
        trainer_options = {
            "max_epochs": stage_config.get("max_epochs", 30),
            "log_every_n_steps": 20,
            "gradient_clip_val": stage_config.get("gradient_clip_val", 5.0),
        }
        checkpoint_dirpath = None

    csv_logger = EpochCSVLogger(
        save_dir=str(version_path), name=None, version=logger_version
    )
    _ = csv_logger.experiment
    if checkpoint_dirpath is None:
        checkpoint_dirpath = Path(csv_logger.log_dir) / "checkpoints"
    checkpoint_dirpath.mkdir(parents=True, exist_ok=True)

    checkpoint_callback = None
    if with_checkpoint:
        checkpoint_callback = ModelCheckpoint(
            dirpath=checkpoint_dirpath,
            filename=checkpoint_name,
            save_last=save_last,
            every_n_epochs=1,
            save_top_k=save_top_k,
            monitor=monitor,
            mode=mode,
            auto_insert_metric_name=False,
            verbose=False,
        )

    trainer_callbacks = [EpochTracker(csv_logger)]
    if section is None and checkpoint_callback is not None:
        trainer_callbacks.append(checkpoint_callback)

    es_config = stage_config.get("early_stopping", {})
    if es_config.get("enabled", True):
        trainer_callbacks.append(
            EarlyStopping(
                monitor=es_config.get("monitor", monitor),
                mode=es_config.get("mode", mode),
                patience=es_config.get("patience", default_patience),
                min_delta=es_config.get("min_delta", 0.0),
            )
        )
    trainer_callbacks.append(LearningRateMonitor(logging_interval="epoch"))

    diagnostics_config = config.get("diagnostics", {})
    if diagnostics_config.get("overfit_monitor", True):
        trainer_callbacks.append(
            OverfitMonitor(
                loss_gap_warn=diagnostics_config.get("loss_gap_warn", 0.15),
                acc_gap_warn=diagnostics_config.get("acc_gap_warn", 0.25),
            )
        )

    if section is not None and checkpoint_callback is not None:
        trainer_callbacks.append(checkpoint_callback)
    trainer_callbacks.extend(callbacks or [])

    trainer_options.update(
        accelerator=runtime_config.get("accelerator", "auto"),
        devices=runtime_config.get("devices", 1),
        precision=runtime_config.get("precision", "32-true"),
        callbacks=trainer_callbacks,
        logger=csv_logger,
    )
    trainer_options.update(overrides)
    return pl.Trainer(**trainer_options)


def compile_module(module, compile_config=None):
    """Compile the complete LightningModule with ``torch.compile``.

    Lightning unwraps the ``OptimizedModule`` and compiles the model steps;
    metric logging stays eager via :class:`CompiledLightningModule`.
    """
    compile_config = dict(compile_config or {})
    if not compile_config.get("enabled", False):
        return module
    if not torch.cuda.is_available():
        logger.warning("compile.enabled is true but CUDA is unavailable; skipping torch.compile.")
        return module
    if not hasattr(torch, "compile"):
        logger.warning("torch.compile is unavailable; skipping.")
        return module
    if compile_config.get("suppress_errors", True):
        torch._dynamo.config.suppress_errors = True

    try:
        sm_count = (
            int(torch.cuda.get_device_properties(0).multi_processor_count)
            if torch.cuda.is_available()
            else None
        )
    except Exception:  # driver/container dependent
        sm_count = None
    if sm_count is not None and sm_count < _MIN_MAX_AUTOTUNE_GPUS:
        try:
            import torch._inductor.config as inductor_config

            inductor_config.max_autotune = False
            inductor_config.max_autotune_gemm = False
        except Exception as error:  # optional dependency
            logger.debug("Could not disable Inductor max autotune: %s", error)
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
    try:
        compiled = torch.compile(module, **kwargs)
        logger.info("LightningModule compiled with torch.compile (backend=%s).", kwargs["backend"])
        return compiled
    except Exception as error:  # depends on the local toolchain
        logger.warning("torch.compile skipped: %s", error)
        return module


def train(config, ckpt_path=None):
    """Pretrain the KD module with the given configuration."""
    set_seed(config["trainer"]["seed"])

    data_config = dict(config["data"])
    data_config["stage"] = "pretrain"
    datamodule = build_pretrain_datamodule(data_config)
    model_config = dict(config["model"])
    model_config.setdefault("max_epochs", config["trainer"]["max_epochs"])
    module = compile_module(KDPretrainModule(**model_config), config.get("compile", {}))

    trainer = build_trainer(config)
    trainer.fit(module, datamodule=datamodule, ckpt_path=ckpt_path)
    return trainer
