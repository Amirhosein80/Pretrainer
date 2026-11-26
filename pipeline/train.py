"""Train the KD pretraining module from a YAML configuration.

Example
-------
uv run python pipeline/train.py --config configs/kd_cub.yaml
"""

from __future__ import annotations

import argparse

from pretrainer.engine.training import train
from pretrainer.utils.config import apply_overrides, load_config
from pretrainer.utils.run import get_logger, last_checkpoint_path

logger = get_logger(__name__)


def main(argv=None):
    """Train the KD pretraining module."""
    parser = argparse.ArgumentParser(description="Train the KD pretraining module.")
    parser.add_argument("--config", required=True, help="Path to a YAML configuration file.")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from the experiment's last.ckpt.",
    )
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help=(
            "Override a dotted configuration key, e.g. "
            "--set model.pca.loss=cosine. Repeatable."
        ),
    )
    args = parser.parse_args(argv)

    config = load_config(args.config)
    apply_overrides(config, args.set)
    logger.info(f"Loaded configuration from {args.config}")
    if args.set:
        logger.info(f"Applied overrides: {', '.join(args.set)}")

    ckpt_path = str(last_checkpoint_path(config)) if args.resume else None
    if ckpt_path:
        logger.info(f"Resuming from {ckpt_path}")
    train(config, ckpt_path=ckpt_path, resume=args.resume)

if __name__ == "__main__":
    main()
