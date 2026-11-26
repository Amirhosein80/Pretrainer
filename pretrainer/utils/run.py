"""Seeding, logging, and fixed checkpoint/log paths.

Each experiment has one stable directory under ``outputs/``:

    outputs/checkpoints/<experiment>/best.ckpt
    outputs/checkpoints/<experiment>/last.ckpt
    outputs/logs/<experiment>/metrics.csv
"""

from __future__ import annotations

import gc
import logging
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
OUTPUTS = ROOT / "outputs"


def get_logger(name):
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setLevel(logging.DEBUG)
        handler.setFormatter(
            logging.Formatter(
                fmt="%(asctime)s | %(levelname)-8s | %(name)s - %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )
        logger.addHandler(handler)
        logger.setLevel(logging.DEBUG)
        logger.propagate = False
    return logger


def set_seed(seed, deterministic=False):
    """Seed Python, NumPy, PyTorch, and CUDA."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = bool(deterministic)
    gc.collect()
    torch.set_float32_matmul_precision("high")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.enable_mem_efficient_sdp(True)


def experiment_name(config, stage=None, init=None):
    """Return the fixed experiment name, with optional stage/init suffix."""
    base = config["experiment"]
    if stage == "finetune":
        return f"{base}_finetune_{init or 'distilled'}"
    if stage == "probe":
        return f"{base}_probe"
    return base


def checkpoint_dir(config, stage=None, init=None):
    """Return ``outputs/checkpoints/<experiment>``."""
    return OUTPUTS / "checkpoints" / experiment_name(config, stage, init)


def log_dir(config, stage=None, init=None):
    """Return ``outputs/logs/<experiment>``."""
    return OUTPUTS / "logs" / experiment_name(config, stage, init)


def best_checkpoint_path(config, stage=None, init=None):
    """Return the experiment's ``best.ckpt`` path."""
    return checkpoint_dir(config, stage, init) / "best.ckpt"


def last_checkpoint_path(config, stage=None, init=None):
    """Return the experiment's ``last.ckpt`` path."""
    return checkpoint_dir(config, stage, init) / "last.ckpt"


def ensure_experiment_dirs(config, stage=None, init=None):
    """Create the fixed checkpoint and log directories."""
    checkpoint_dir(config, stage, init).mkdir(parents=True, exist_ok=True)
    log_dir(config, stage, init).mkdir(parents=True, exist_ok=True)


def reset_metrics_log(config, stage=None, init=None):
    """Start a fresh metrics CSV for a new training run."""
    path = log_dir(config, stage, init) / "metrics.csv"
    path.unlink(missing_ok=True)


def load_best_checkpoint(config, model=None, stage=None, init=None, map_location="cpu"):
    """Load ``best.ckpt`` for an experiment and optionally load it into ``model``."""
    path = best_checkpoint_path(config, stage, init)
    checkpoint = torch.load(path, map_location=map_location, weights_only=False)
    state_dict = checkpoint.get("state_dict", checkpoint)
    if model is not None:
        model.load_state_dict(state_dict)
        return model
    return state_dict
