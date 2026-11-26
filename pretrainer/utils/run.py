"""Logging, seeding, and run/checkpoint path helpers.

One dataset shares a single ``output_dir/version_N`` folder: stage-1 logs and
checkpoints at its root, stage-specific subfolders for finetune, probe and knn.
"""

from __future__ import annotations

import gc
import logging
import random
import re
import sys
from pathlib import Path

import numpy as np
import torch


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


def set_seed(seed):
    """Seed Python, NumPy, PyTorch, and CUDA."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = True
    gc.collect()
    torch.set_float32_matmul_precision("high")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.enable_mem_efficient_sdp(True)


def checkpoint_dir(config):
    """Return the legacy checkpoint directory derived from ``output_dir``."""
    return Path(config["output_dir"]) / "checkpoints"


def _version_number(path):
    match = re.fullmatch(r"version_(\d+)", path.name)
    return int(match.group(1)) if match else -1


def _versions(output_dir):
    return [
        _version_number(path)
        for path in Path(output_dir).glob("version_*")
        if path.is_dir()
    ]


def next_run_version(output_dir):
    return max(_versions(output_dir), default=-1) + 1


def latest_run_version(output_dir):
    return max(_versions(output_dir), default=0)


def resolve_version(config, allocate=False):
    """Choose the shared version for all stages of a run.

    An explicit ``run.version`` wins; otherwise stage 1 allocates a new version
    and later stages reuse the newest existing one.
    """
    explicit = config.get("run", {}).get("version")
    if explicit is not None:
        return int(explicit)
    output_dir = Path(config["output_dir"])
    return next_run_version(output_dir) if allocate else latest_run_version(output_dir)


def run_dir(config, version=None):
    if version is None:
        version = resolve_version(config, allocate=False)
    return Path(config["output_dir"]) / f"version_{version}"


def _find_checkpoint(directory):
    """Prefer ``last.ckpt``, then the newest ``epoch=*.ckpt`` in a directory."""
    last_checkpoint = directory / "last.ckpt"
    if last_checkpoint.exists():
        return last_checkpoint
    candidates = sorted(directory.glob("epoch=*.ckpt"))
    return candidates[-1] if candidates else None


def resolve_checkpoint(config):
    """Return the KD checkpoint: own version first, then newest, then legacy dir."""
    output_dir = Path(config["output_dir"])
    preferred = f"version_{resolve_version(config, allocate=False)}"
    version_dirs = sorted(
        (path for path in output_dir.glob("version_*") if path.is_dir()),
        key=lambda path: (path.name != preferred, -_version_number(path)),
    )
    directories = [path / "checkpoints" for path in version_dirs]
    directories.append(checkpoint_dir(config))
    for directory in directories:
        found = _find_checkpoint(directory)
        if found is not None:
            return found
    raise FileNotFoundError(f"No checkpoint found in {output_dir}.")


def resolve_supervised_checkpoint(config, stage):
    """Return the best stage-2 checkpoint (highest embedded ``val_acc``)."""
    directory = run_dir(config) / stage / "checkpoints"
    scored = []
    for path in directory.glob("*.ckpt"):
        match = re.search(r"val_acc=([0-9]*\.?[0-9]+)", path.name)
        if match is not None:
            scored.append((float(match.group(1)), path.stat().st_mtime, path))
    if scored:
        return max(scored, key=lambda item: (item[0], item[1]))[2]

    found = _find_checkpoint(directory)
    if found is not None:
        return found
    raise FileNotFoundError(f"No {stage} checkpoint found in {directory}.")
