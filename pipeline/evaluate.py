"""Evaluate a versioned stage-1 best checkpoint with the transfer protocol.

Metrics are written to ``runs/<experiment>/<version>/artifacts/knn/``.
Stage 1 uses no few-shot subset, so ``shots`` is ``null`` in the JSON.

Example
-------
uv run python pipeline/evaluate.py --config configs/kd_cub.yaml --split val --version v002
"""

from __future__ import annotations

import argparse
import json

import torch

from pretrainer.data.datasets import build_pretrain_datamodule
from pretrainer.engine.evaluate import evaluate_module
from pretrainer.models import KDPretrainModule
from pretrainer.utils.config import load_config
from pretrainer.utils.run import (
    best_checkpoint_path,
    get_logger,
    knn_dir,
    record_protocol,
    resolve_version,
    run_label,
)

logger = get_logger(__name__)


def main(argv=None):
    """Evaluate the student and teacher representations of a versioned checkpoint."""
    parser = argparse.ArgumentParser(description="Evaluate a KD pretraining checkpoint.")
    parser.add_argument("--config", required=True, help="Path to a YAML configuration file.")
    parser.add_argument("--version", default=None, help="Run version to evaluate.")
    parser.add_argument(
        "--split", choices=("val", "test"), default="test",
        help="Split to evaluate (default: test).",
    )
    parser.add_argument("--k", type=int, default=20, help="Neighbours for kNN transfer.")
    parser.add_argument("--probe-steps", type=int, default=200, help="LBFGS iterations for probes.")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    version = resolve_version(config["experiment"], args.version, interactive=True)
    logger.info("Run: %s", run_label(config, version))
    checkpoint_path = best_checkpoint_path(config, version)
    logger.info("Evaluating %s on the %s split", checkpoint_path, args.split)

    eval_data = dict(config["data"])
    eval_data["stage"] = "eval"
    datamodule = build_pretrain_datamodule(eval_data)
    datamodule.setup()

    model_config = dict(config["model"])
    model_config.setdefault("max_epochs", config["trainer"]["max_epochs"])
    module = KDPretrainModule(**model_config)
    module.load_checkpoint(checkpoint_path)
    module.to(torch.device("cuda" if torch.cuda.is_available() else "cpu")).eval()

    metrics = evaluate_module(
        module,
        datamodule,
        split=args.split,
        k=args.k,
        probe_steps=args.probe_steps,
    )
    protocol = {
        "dataset": config["data"]["dataset"],
        "val_is_test": bool(datamodule.val_is_test),
        "shots": None,  # stage-1 transfer evaluation uses no few-shot subset
    }
    metrics = {**protocol, **metrics}
    for name, value in metrics.items():
        print(f"{name:>24}: {value:.4f}" if isinstance(value, float) else f"{name:>24}: {value}")

    output_path = knn_dir(config, version) / f"eval_{args.split}.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    record_protocol(config, version, **protocol)
    logger.info("Evaluation metrics written to %s", output_path)


if __name__ == "__main__":
    main()
