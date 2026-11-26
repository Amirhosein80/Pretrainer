"""Evaluate the stage-1 best checkpoint with the transfer protocol.

Metrics are written to ``outputs/logs/<experiment>/eval_<split>.json``.

Example
-------
uv run python pipeline/evaluate.py --config configs/kd_cub.yaml --split val
"""

from __future__ import annotations

import argparse
import json

import torch

from pretrainer.data.datasets import build_pretrain_datamodule
from pretrainer.engine.evaluate import evaluate_module
from pretrainer.models import KDPretrainModule
from pretrainer.utils.config import load_config
from pretrainer.utils.run import best_checkpoint_path, get_logger, log_dir

logger = get_logger(__name__)


def main(argv=None):
    """Evaluate the student and teacher representations of the best checkpoint."""
    parser = argparse.ArgumentParser(description="Evaluate a KD pretraining checkpoint.")
    parser.add_argument("--config", required=True, help="Path to a YAML configuration file.")
    parser.add_argument(
        "--split", choices=("val", "test"), default="test",
        help="Split to evaluate (default: test).",
    )
    parser.add_argument("--max-images", type=int, default=None, help="Cap on evaluated images.")
    parser.add_argument("--patch-batches", type=int, default=20, help="Batches for cosine diagnostics.")
    parser.add_argument("--k", type=int, default=20, help="Neighbours for kNN transfer.")
    parser.add_argument("--probe-steps", type=int, default=200, help="LBFGS iterations for probes.")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    checkpoint_path = best_checkpoint_path(config)
    logger.info(f"Evaluating {checkpoint_path} on the {args.split} split")

    eval_data = dict(config["data"])
    eval_data["per_class"] = None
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
        max_images=args.max_images,
        patch_batches=args.patch_batches,
        k=args.k,
        probe_steps=args.probe_steps,
    )
    for name, value in metrics.items():
        print(f"{name:>24}: {value:.4f}" if isinstance(value, float) else f"{name:>24}: {value}")

    output_path = log_dir(config) / f"eval_{args.split}.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    logger.info(f"Evaluation metrics written to {output_path}")
