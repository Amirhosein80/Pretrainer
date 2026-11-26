"""Test a saved Stage-2 checkpoint on the official test split.

The checkpoint is selected automatically from the experiment name, stage, and
initialization arm.

Example
-------
uv run python pipeline/test.py --config configs/kd_cub.yaml --stage finetune --init distilled
"""

from __future__ import annotations

import argparse
import json

import torch

from pretrainer.data.datasets import build_pretrain_datamodule
from pretrainer.engine.evaluate import evaluate_supervised
from pretrainer.models import Student, SupervisedModule
from pretrainer.utils.config import load_config
from pretrainer.utils.run import best_checkpoint_path, get_logger, log_dir

logger = get_logger(__name__)

_STAGES = ("finetune", "probe")


def run_test(config: dict, stage: str = "finetune", init: str = "distilled",
             device: str = "auto", max_images: int | None = None) -> dict:
    """Evaluate the experiment's best finetune/probe checkpoint on the test split."""
    eval_data = dict(config["data"])
    eval_data["per_class"] = None
    eval_data["stage"] = "eval"
    datamodule = build_pretrain_datamodule(eval_data)
    datamodule.setup()
    loader = datamodule.test_dataloader()

    checkpoint = best_checkpoint_path(config, stage=stage, init=init)
    logger.info("Testing %s checkpoint %s", stage, checkpoint)
    module = SupervisedModule.load_from_checkpoint(
        str(checkpoint), student=Student(), map_location="cpu"
    )

    target = torch.device(
        device if device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    metrics = evaluate_supervised(module.to(target), loader, max_images=max_images)

    output_path = log_dir(config, stage=stage, init=init) / "test_metrics.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    for name, value in metrics.items():
        print(f"{name:>16}: {value:.4f}" if isinstance(value, float) else f"{name:>16}: {value}")
    logger.info("Test metrics written to %s", output_path)
    return metrics


def main(argv=None):
    """Command-line entry point for held-out Stage-2 evaluation."""
    parser = argparse.ArgumentParser(
        description="Test a saved finetune/probe checkpoint on the official test split."
    )
    parser.add_argument("--config", required=True, help="Path to a YAML configuration file.")
    parser.add_argument(
        "--stage", choices=_STAGES, default="finetune",
        help="Stage-2 checkpoint type (default: finetune).",
    )
    parser.add_argument(
        "--init", choices=("distilled", "random"), default="distilled",
        help="Initialization arm for finetune checkpoints (default: distilled).",
    )
    parser.add_argument(
        "--device", default="auto",
        help="Torch device: auto, cpu, cuda, cuda:0, ... (default: auto).",
    )
    parser.add_argument("--max-images", type=int, default=None, help="Cap on evaluated images.")
    args = parser.parse_args(argv)

    run_test(
        load_config(args.config),
        stage=args.stage,
        init=args.init,
        device=args.device,
        max_images=args.max_images,
    )


if __name__ == "__main__":
    main()
