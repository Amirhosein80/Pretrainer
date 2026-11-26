"""Test a trained stage-2 checkpoint on the official test split.

The stage-1 KD student has no supervised head; its transfer protocol lives in
``pipeline/evaluate.py``. This entry point scores the *classifiers* produced by
``pipeline/finetune.py`` and ``pipeline/probe.py`` on the untouched official
test split, without retraining or saving a new checkpoint.

Example
-------
uv run python pipeline/test.py --config configs/kd_cub.yaml --stage finetune
uv run python pipeline/test.py --config configs/kd_cub.yaml --stage probe
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from pretrainer.data.datasets import build_pretrain_datamodule
from pretrainer.engine.evaluate import evaluate_supervised
from pretrainer.models.student import Student
from pretrainer.models.supervised import SupervisedModule
from pretrainer.utils.config import load_config
from pretrainer.utils.run import get_logger, resolve_supervised_checkpoint, run_dir

logger = get_logger(__name__)

_STAGES = ("finetune", "probe")


def run_test(
    config: dict,
    stage: str = "finetune",
    checkpoint_path=None,
    device: str = "auto",
    max_images: int | None = None,
    output=None,
) -> dict:
    """Evaluate a saved finetune/probe checkpoint on the official test split."""
    # Test images always come from the full official split with the
    # deterministic eval transform, never from a training subset or augmentation.
    eval_data = dict(config["data"])
    eval_data["per_class"] = None
    eval_data["stage"] = "eval"
    datamodule = build_pretrain_datamodule(eval_data)
    datamodule.setup()
    loader = datamodule.test_dataloader()

    checkpoint = Path(checkpoint_path) if checkpoint_path is not None else (
        resolve_supervised_checkpoint(config, stage)
    )
    logger.info("Testing %s checkpoint %s", stage, checkpoint)
    module = SupervisedModule.load_from_checkpoint(
        str(checkpoint), student=Student(), map_location="cpu"
    )

    target = torch.device(
        device if device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    module.to(target).eval()
    metrics = evaluate_supervised(module, loader, max_images=max_images)

    output_path = Path(output) if output is not None else (
        run_dir(config) / stage / "test_metrics.json"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    for name, value in metrics.items():
        print(f"{name:>16}: {value:.4f}" if isinstance(value, float) else f"{name:>16}: {value}")
    logger.info("Test metrics written to %s", output_path)
    return metrics


def main(argv=None):
    """Command-line entry point for held-out stage-2 evaluation."""
    parser = argparse.ArgumentParser(
        description="Test a saved finetune/probe checkpoint on the official test split."
    )
    parser.add_argument("--config", required=True, help="Path to a YAML configuration file.")
    parser.add_argument(
        "--stage", choices=_STAGES, default="finetune",
        help="Stage-2 checkpoint type (default: finetune).",
    )
    parser.add_argument("--version", type=int, default=None, help="Run version folder to use.")
    parser.add_argument("--checkpoint", default=None, help="Checkpoint (default: best/last).")
    parser.add_argument(
        "--device", default="auto",
        help="Torch device: auto, cpu, cuda, cuda:0, ... (default: auto).",
    )
    parser.add_argument("--max-images", type=int, default=None, help="Cap on evaluated images.")
    parser.add_argument("--output", default=None, help="Override the metrics JSON path.")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    if args.version is not None:
        config.setdefault("run", {})["version"] = args.version
    run_test(
        config,
        stage=args.stage,
        checkpoint_path=args.checkpoint,
        device=args.device,
        max_images=args.max_images,
        output=args.output,
    )


if __name__ == "__main__":
    main()
