"""Train the KD pretraining module from a YAML configuration.

Example
-------
uv run python pipeline/train.py --config configs/kd_cub.yaml
uv run python pipeline/train.py --config configs/kd_cub.yaml --resume --version v002
"""

from __future__ import annotations

import argparse

from pretrainer.engine.training import train
from pretrainer.utils.config import apply_overrides, load_config
from pretrainer.utils.run import (
    checkpoint_dir,
    create_version,
    get_logger,
    hparams_path,
    last_checkpoint_path,
    log_dir,
    resolve_version,
    run_label,
    write_config_snapshot,
)

logger = get_logger(__name__)


def main(argv=None):
    """Train or resume stage-1 KD pretraining in a versioned run directory."""
    parser = argparse.ArgumentParser(description="Train the KD pretraining module.")
    parser.add_argument("--config", required=True, help="Path to a YAML configuration file.")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from the chosen version's last.ckpt.",
    )
    parser.add_argument(
        "--version",
        default=None,
        help="Existing version to resume (only valid with --resume).",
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

    if args.version is not None and not args.resume:
        parser.error("--version is only meaningful with --resume")

    config = load_config(args.config)
    apply_overrides(config, args.set)
    logger.info(f"Loaded configuration from {args.config}")
    if args.set:
        logger.info(f"Applied overrides: {', '.join(args.set)}")

    experiment = config["experiment"]
    if args.resume:
        version = resolve_version(experiment, args.version, interactive=True)
    else:
        version = create_version(experiment)
        write_config_snapshot(config, version)

    logger.info("Run: %s", run_label(config, version))

    ckpt_path = str(last_checkpoint_path(config, version)) if args.resume else None
    if ckpt_path:
        logger.info("Resuming from %s", ckpt_path)

    train(
        config,
        version=version,
        ckpt_path=ckpt_path,
        resume=args.resume,
        checkpoint_directory=checkpoint_dir(config, version),
        log_directory=log_dir(config, version),
        hparams_file=hparams_path(config, version),
    )
    logger.info("Run complete: %s", run_label(config, version))


if __name__ == "__main__":
    main()
