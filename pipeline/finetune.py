"""Stage-2 supervised finetuning from a stage-1 best checkpoint.

Training is few-shot: ``finetune_per_class`` images per class (overridable
with ``--shots``) are drawn reproducibly from the full official train split.
Checkpoint selection uses the full validation split (the official ``val``
split, or the official test split when the dataset has no validation split,
``val_is_test``). The test split is scored exactly once, from the saved best
checkpoint.

Example
-------
uv run python pipeline/finetune.py --config configs/kd_cub.yaml --init distilled --version v002
"""

from __future__ import annotations

import argparse
import copy
import json

import torch

from pretrainer.data.datasets import build_pretrain_datamodule
from pretrainer.engine.evaluate import evaluate_supervised
from pretrainer.engine.training import build_trainer, compile_module
from pretrainer.models import Student, SupervisedModule
from pretrainer.utils.config import load_config
from pretrainer.utils.run import (
    best_checkpoint_path,
    checkpoint_dir,
    get_logger,
    log_dir,
    record_protocol,
    resolve_version,
    run_label,
    set_seed,
    stage_dir,
)

logger = get_logger(__name__)


def run_finetune(config: dict, init: str = "distilled", seed: int | None = None,
                 version: str | None = None, shots: int | None = None) -> dict:
    """Run one Stage-2 arm and score its best checkpoint on the official test split."""
    cfg = copy.deepcopy(config)
    seed = cfg["trainer"].get("seed", 42) if seed is None else int(seed)
    cfg["trainer"]["seed"] = seed
    set_seed(seed, deterministic=cfg["trainer"].get("deterministic", False))

    ft_config = cfg["finetune"]
    data_config = cfg["data"]
    if shots is not None:
        data_config["finetune_per_class"] = int(shots)

    eval_data = dict(data_config)
    eval_data["stage"] = "eval"
    eval_dm = build_pretrain_datamodule(eval_data)
    eval_dm.setup()

    train_data = dict(data_config)
    train_data["stage"] = "finetune"
    train_dm = build_pretrain_datamodule(train_data)
    train_dm.setup()

    shots_used = data_config.get("finetune_per_class")
    protocol = {
        "dataset": data_config["dataset"],
        "val_is_test": bool(eval_dm.val_is_test),
        "shots": int(shots_used) if shots_used is not None else None,
    }

    student = Student()
    if init == "distilled":
        stage1_ckpt = best_checkpoint_path(cfg, version)
        student.load_state_dict(Student.load_stage1_state(stage1_ckpt))
        logger.info("Loaded stage-1 student weights from %s", stage1_ckpt)
    elif init != "random":
        raise ValueError(f"Unknown init: {init}")

    module = SupervisedModule(
        student=student,
        num_classes=eval_dm.num_classes,
        cfg=ft_config,
    )
    module = compile_module(module, cfg.get("compile", {}))
    trainer = build_trainer(
        cfg,
        stage="finetune",
        init=init,
        checkpoint_directory=checkpoint_dir(cfg, version, "finetune", init),
        log_directory=log_dir(cfg, version, "finetune", init),
    )
    trainer.fit(module, datamodule=train_dm)

    best_path = trainer.checkpoint_callback.best_model_path
    best_val = trainer.checkpoint_callback.best_model_score
    if not best_path:
        raise RuntimeError("Stage-2 training saved no best checkpoint.")

    best_module = SupervisedModule.load_from_checkpoint(
        best_path, student=Student(), map_location="cpu"
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    best_module.to(device).eval()
    metrics = evaluate_supervised(best_module, eval_dm.test_dataloader())

    results = {
        "init": init,
        "seed": seed,
        **protocol,
        "best_val_top1": float(best_val) if best_val is not None else None,
        "best_checkpoint": str(best_path),
        "test_top1": metrics["test_acc"],
        "test_loss": metrics["test_loss"],
        "test_images": metrics["num_images"],
    }
    output_dir = stage_dir(cfg, version, "finetune", init)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.json").write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "test_metrics.json").write_text(
        json.dumps({**protocol, **metrics}, indent=2) + "\n", encoding="utf-8"
    )
    record_protocol(cfg, version, **protocol)
    for name, value in results.items():
        print(f"{name:>20}: {value}")
    return results


def main(argv=None):
    """Finetune a distilled or random student on the labeled few-shot split."""
    parser = argparse.ArgumentParser(description="Stage-2 finetune of the KD student.")
    parser.add_argument("--config", required=True, help="Path to a YAML configuration file.")
    parser.add_argument(
        "--init", choices=("distilled", "random"), default="distilled",
        help="Backbone initialization (default: distilled).",
    )
    parser.add_argument("--seed", type=int, default=None, help="Override the run seed.")
    parser.add_argument(
        "--shots", type=int, default=None,
        help="Override data.finetune_per_class (images per class for stage 2).",
    )
    parser.add_argument("--version", default=None, help="Run version to fine-tune.")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    version = resolve_version(config["experiment"], args.version, interactive=True)
    logger.info("Run: %s", run_label(config, version))
    run_finetune(config, init=args.init, seed=args.seed, version=version, shots=args.shots)


if __name__ == "__main__":
    main()
