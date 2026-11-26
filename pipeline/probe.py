"""Head-only linear probe of a distilled student on labeled data.

Loads the stage-1 distillation checkpoint, freezes the student backbone, and
trains only the classification head on pooled patch tokens. This measures how
linearly separable the distilled representation already is. The full
trainable finetune lives in ``pipeline/finetune.py``.

Example
-------
uv run python pipeline/probe.py --config configs/kd_cub.yaml
"""

from __future__ import annotations

import argparse

from pretrainer.data.datasets import build_pretrain_datamodule, build_train_transform
from pretrainer.engine.evaluate import evaluate_supervised
from pretrainer.engine.training import build_trainer, compile_module
from pretrainer.models.student import Student
from pretrainer.models.supervised import SupervisedModule
from pretrainer.utils.config import load_config
from pretrainer.utils.run import get_logger, resolve_checkpoint, set_seed

logger = get_logger(__name__)


def run_probe(config: dict, ckpt_path: str | None = None) -> dict:
    """Train a linear probe on frozen stage-1 features and report accuracy."""
    set_seed(config["trainer"].get("seed", 42))
    probe_config = config["probe"]
    data_config = config["data"]

    # Evaluation/validation views always use the full official train split.
    eval_data = dict(data_config)
    eval_data["per_class"] = None
    eval_data["stage"] = "eval"
    datamodule = build_pretrain_datamodule(eval_data)
    datamodule.setup()

    # The probe uses the finetune subset with the same KD augmentation.
    probe_data = dict(data_config)
    probe_data["per_class"] = None
    probe_data["stage"] = "finetune"
    probe_datamodule = build_pretrain_datamodule(probe_data)
    probe_datamodule.train_transform = build_train_transform(data_config)
    probe_datamodule.setup()

    # Stage-1 init: explicit path, else the best/last stage-1 checkpoint.
    stage1_ckpt = ckpt_path or probe_config.get("ckpt_path") or str(resolve_checkpoint(config))
    student = Student()
    student.load_state_dict(Student.load_stage1_state(stage1_ckpt))
    logger.info("Loaded stage-1 student weights from %s", stage1_ckpt)

    module = SupervisedModule(
        student=student,
        num_classes=datamodule.num_classes,
        cfg=probe_config,
        mode="probe",
    )
    module = compile_module(module, config.get("compile", {}))
    trainer = build_trainer(config, section="probe", tag="probe")
    trainer.fit(module, datamodule=probe_datamodule)

    results = {
        "probe_top1": evaluate_supervised(module, datamodule.val_dataloader())["test_acc"]
    }
    results["probe_top1_test"] = evaluate_supervised(
        module, datamodule.test_dataloader()
    )["test_acc"]

    for name, value in results.items():
        print(f"{name:>20}: {value:.4f}")
    return results


def main(argv=None):
    """Probe the frozen stage-1 student on the labeled split."""
    parser = argparse.ArgumentParser(description="Linear probe of the KD student.")
    parser.add_argument("--config", required=True, help="Path to a YAML configuration file.")
    parser.add_argument("--version", type=int, default=None, help="Run version folder to use.")
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Stage-1 checkpoint to initialize from (default: stage-1 best/last).",
    )
    args = parser.parse_args(argv)

    config = load_config(args.config)
    if args.version is not None:
        config.setdefault("run", {})["version"] = args.version
    run_probe(config, ckpt_path=args.checkpoint)


if __name__ == "__main__":
    main()
