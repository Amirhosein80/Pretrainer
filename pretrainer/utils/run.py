"""Seeding, logging, and versioned run paths.

Every training run gets its own immutable version folder:

    runs/<experiment>/<version>/
        config.yaml
        artifacts/
            pca/pca.pt
            logs/metrics.csv
            checkpoints/{best,last}.ckpt
            finetune/<init>/...
            probe/...
            knn/eval_<split>.json
"""

from __future__ import annotations

import builtins
import csv
import gc
import logging
import random
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs"

_VERSION_RE = re.compile(r"^v(\d+)$")
_LOGGER = logging.getLogger(__name__)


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


def experiment_name(config):
    """Return the experiment name from the resolved configuration."""
    return config["experiment"]


def list_versions(experiment):
    """Return sorted version names for an experiment."""
    root = RUNS / experiment
    if not root.is_dir():
        return []
    versions = [p.name for p in root.iterdir() if p.is_dir() and _VERSION_RE.match(p.name)]
    return sorted(versions, key=lambda name: int(_VERSION_RE.match(name).group(1)))


def create_version(experiment):
    """Create the next free version directory and never overwrite an existing one."""
    versions = list_versions(experiment)
    number = int(_VERSION_RE.match(versions[-1]).group(1)) + 1 if versions else 1
    version = f"v{number:03d}"
    path = RUNS / experiment / version
    for directory in (
        path / "artifacts" / "pca",
        path / "artifacts" / "logs",
        path / "artifacts" / "checkpoints",
        path / "artifacts" / "knn",
    ):
        directory.mkdir(parents=True, exist_ok=False)
    return version


def run_dir(config, version):
    """Return ``runs/<experiment>/<version>``."""
    return RUNS / experiment_name(config) / version


def artifacts_dir(config, version):
    """Return the artifacts directory of one version."""
    return run_dir(config, version) / "artifacts"


def stage_dir(config, version, stage, init=None):
    """Return the artifact directory for a stage or artifact kind."""
    artifacts = artifacts_dir(config, version)
    if stage == "finetune":
        return artifacts / "finetune" / (init or "distilled")
    if stage == "probe":
        return artifacts / "probe"
    return artifacts / stage


def checkpoint_dir(config, version, stage=None, init=None):
    """Return the checkpoint directory for stage 1 or a supervised stage."""
    if stage is None:
        return artifacts_dir(config, version) / "checkpoints"
    return stage_dir(config, version, stage, init) / "checkpoints"


def log_dir(config, version, stage=None, init=None):
    """Return the log directory for stage 1 or a supervised stage."""
    if stage is None:
        return artifacts_dir(config, version) / "logs"
    return stage_dir(config, version, stage, init) / "logs"


def best_checkpoint_path(config, version, stage=None, init=None):
    """Return ``best.ckpt`` for the requested stage."""
    return checkpoint_dir(config, version, stage, init) / "best.ckpt"


def last_checkpoint_path(config, version, stage=None, init=None):
    """Return ``last.ckpt`` for the requested stage."""
    return checkpoint_dir(config, version, stage, init) / "last.ckpt"


def knn_dir(config, version):
    """Return the transfer-evaluation output directory."""
    return artifacts_dir(config, version) / "knn"


def metrics_path(config, version, stage=None, init=None):
    """Return the epoch-level ``metrics.csv`` path."""
    return log_dir(config, version, stage, init) / "metrics.csv"


def pca_path(config, version):
    """Return the PCA artifact inside one version."""
    return artifacts_dir(config, version) / "pca" / "pca.pt"


def config_path(config, version):
    """Return the resolved config snapshot path."""
    return run_dir(config, version) / "config.yaml"


def hparams_path(config, version):
    """Return the adjacent hyperparameter dump path."""
    return run_dir(config, version) / "hparams.yaml"


def run_label(config, version):
    """Return the short human-readable run label."""
    return f"runs/{experiment_name(config)}/{version}"


def ensure_stage_dirs(config, version, stage=None, init=None):
    """Create checkpoint and log directories for a stage."""
    checkpoint_dir(config, version, stage, init).mkdir(parents=True, exist_ok=True)
    log_dir(config, version, stage, init).mkdir(parents=True, exist_ok=True)


def write_config_snapshot(config, version):
    """Write the resolved config with provenance into a version folder."""
    snapshot = dict(config)
    snapshot["created_at"] = datetime.now().isoformat(timespec="seconds")
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        snapshot["git_commit"] = commit.stdout.strip() if commit.returncode == 0 else None
    except OSError:
        snapshot["git_commit"] = None
    path = config_path(config, version)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(snapshot, sort_keys=False), encoding="utf-8")
    return path


def record_protocol(config, version, dataset, val_is_test, shots):
    """Merge the data-protocol record into a version's config snapshot.

    Records ``dataset``, ``val_is_test`` and the few-shot ``shots`` count next
    to the configuration so every run documents the protocol it used. Returns
    the snapshot path, or ``None`` when no snapshot exists.
    """
    path = config_path(config, version)
    if not path.exists():
        return None
    snapshot = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    snapshot["protocol"] = {
        "dataset": dataset,
        "val_is_test": bool(val_is_test),
        "shots": int(shots) if shots is not None else None,
    }
    path.write_text(yaml.safe_dump(snapshot, sort_keys=False), encoding="utf-8")
    return path


def _version_summary(experiment, version):
    """Return a one-line summary used by the interactive chooser."""
    path = RUNS / experiment / version
    date = datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
    metric = ""
    config = {"experiment": experiment}
    csv_path = metrics_path(config, version)
    if csv_path.exists():
        with csv_path.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        if rows:
            last = rows[-1]
            if last.get("val_acc"):
                metric = f"val_acc={float(last['val_acc']):.4f}"
            elif last.get("val_loss"):
                metric = f"val_loss={float(last['val_loss']):.4f}"
    best = "best.ckpt" if best_checkpoint_path(config, version).exists() else "no best.ckpt"
    return f"{version}  {date}  {metric or 'no metrics'}  {best}"


def resolve_version(experiment, version=None, interactive=True):
    """Resolve an explicit, interactive, or latest version for an experiment."""
    versions = list_versions(experiment)
    if version is not None:
        if version not in versions:
            raise FileNotFoundError(
                f"Version {version} not found. Expected {RUNS / experiment / version}."
            )
        return version
    if not versions:
        raise FileNotFoundError(
            f"No versions found for experiment {experiment!r} in {RUNS / experiment}."
        )

    latest = versions[-1]
    if not interactive or not sys.stdin.isatty():
        _LOGGER.warning("No --version given; using latest version %s", latest)
        return latest

    print(f"Available versions for {experiment}:")
    for index, name in enumerate(versions, start=1):
        print(f"  [{index}] {_version_summary(experiment, name)}")
    while True:
        choice = builtins.input(f"Select version [Enter={latest}]: ").strip()
        if not choice:
            return latest
        if choice in versions:
            return choice
        if choice.isdigit() and 1 <= int(choice) <= len(versions):
            return versions[int(choice) - 1]
        print(f"Invalid selection: {choice!r}")


def load_best_checkpoint(config, version, model=None, stage=None, init=None,
                         map_location="cpu"):
    """Load ``best.ckpt`` from one version and optionally load into ``model``."""
    path = best_checkpoint_path(config, version, stage, init)
    checkpoint = torch.load(path, map_location=map_location, weights_only=False)
    state_dict = checkpoint.get("state_dict", checkpoint)
    if model is not None:
        model.load_state_dict(state_dict)
        return model
    return state_dict
