"""Evaluate a stage-1 checkpoint with the transfer protocol.

Reports linear probes and kNN-20 transfer from the full labeled train bank
(student plus raw DINOv3 teacher), plus CLS and patch-Gram cosine against the
teacher. Metrics are written to ``output_dir/version_N/knn/eval_<split>.json``.

Example
-------
uv run python pipeline/evaluate.py --config configs/kd_cub.yaml --split test
"""

from __future__ import annotations

import argparse
import json

import torch

from pretrainer.data.datasets import build_pretrain_datamodule
from pretrainer.engine.evaluate import evaluate_module
from pretrainer.models.kd import KDPretrainModule
from pretrainer.utils.config import load_config
from pretrainer.utils.run import get_logger, resolve_checkpoint, run_dir

logger = get_logger(__name__)


def main(argv=None):
    """Evaluate the student and teacher representations of a checkpoint."""
    parser = argparse.ArgumentParser(description="Evaluate a KD pretraining checkpoint.")
    parser.add_argument("--config", required=True, help="Path to a YAML configuration file.")
    parser.add_argument("--version", type=int, default=None, help="Run version folder to use.")
    parser.add_argument("--checkpoint", default=None, help="Checkpoint (default: best/last).")
    parser.add_argument(
        "--split", choices=("val", "test"), default="test",
        help="Split to evaluate (default: test).",
    )
    parser.add_argument("--max-images", type=int, default=None, help="Cap on evaluated images.")
    parser.add_argument("--patch-batches", type=int, default=None, help="Batches for cosine diagnostics.")
    parser.add_argument("--k", type=int, default=None, help="Neighbours for kNN transfer.")
    parser.add_argument("--probe-steps", type=int, default=None, help="LBFGS iterations for probes.")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    if args.version is not None:
        config.setdefault("run", {})["version"] = args.version
    evaluate_config = config.get("evaluate", {})

    def setting(name, flag, default):
        return flag if flag is not None else evaluate_config.get(name, default)

    max_images = setting("max_images", args.max_images, None)
    patch_batches = setting("patch_batches", args.patch_batches, 20)
    k = setting("k", args.k, 20)
    probe_steps = setting("probe_steps", args.probe_steps, 200)

    checkpoint_path = args.checkpoint or resolve_checkpoint(config)
    logger.info(f"Evaluating {checkpoint_path} on the {args.split} split")

    # Evaluation never trains, so ignore the pretraining per-class subset.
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
        max_images=max_images,
        patch_batches=patch_batches,
        k=k,
        probe_steps=probe_steps,
    )
    for name, value in metrics.items():
        print(f"{name:>24}: {value:.4f}" if isinstance(value, float) else f"{name:>24}: {value}")

    output_path = run_dir(config) / "knn" / f"eval_{args.split}.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    logger.info(f"Evaluation metrics written to {output_path}")


if __name__ == "__main__":
    main()
