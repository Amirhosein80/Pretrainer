"""Head-only linear probe of a stage-1 best checkpoint.

The probe trains on the few-shot subset (``finetune_per_class``, overridable
with ``--shots``) and reports accuracy on the full validation split (the
official test split when the dataset has no validation split,
``val_is_test``). The test split is only scored by ``pipeline/test.py``.

Example
-------
uv run python pipeline/probe.py --config configs/kd_cub.yaml --version v002
"""

from __future__ import annotations

import argparse
import json

from pretrainer.data.datasets import build_pretrain_datamodule, build_train_transform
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


def run_probe(config: dict, version: str | None = None, shots: int | None = None) -> dict:
    """Train a linear probe on frozen stage-1 features and report validation accuracy."""
    set_seed(
        config["trainer"].get("seed", 42),
        deterministic=config["trainer"].get("deterministic", False),
    )
    probe_config = config["probe"]
    data_config = config["data"]
    if shots is not None:
        data_config["finetune_per_class"] = int(shots)

    eval_data = dict(data_config)
    eval_data["stage"] = "eval"
    datamodule = build_pretrain_datamodule(eval_data)
    datamodule.setup()

    probe_data = dict(data_config)
    probe_data["stage"] = "finetune"
    probe_datamodule = build_pretrain_datamodule(probe_data)
    probe_datamodule.train_transform = build_train_transform(data_config)
    probe_datamodule.setup()

    stage1_ckpt = best_checkpoint_path(config, version)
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
    trainer = build_trainer(
        config,
        stage="probe",
        checkpoint_directory=checkpoint_dir(config, version, "probe"),
        log_directory=log_dir(config, version, "probe"),
    )
    trainer.fit(module, datamodule=probe_datamodule)

    # The test split is reserved for pipeline/test.py; only validation is read
    # here (validation is the full test split only in the val_is_test case).
    shots_used = data_config.get("finetune_per_class")
    results = {
        "dataset": data_config["dataset"],
        "val_is_test": bool(datamodule.val_is_test),
        "shots": int(shots_used) if shots_used is not None else None,
        "probe_top1": evaluate_supervised(module, datamodule.val_dataloader())["test_acc"],
    }
    output_dir = stage_dir(config, version, "probe")
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "test_metrics.json").write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf-8"
    )
    record_protocol(config, version, **{
        key: results[key] for key in ("dataset", "val_is_test", "shots")
    })
    for name, value in results.items():
        print(f"{name:>20}: {value:.4f}" if isinstance(value, float) else f"{name:>20}: {value}")
    return results


def main(argv=None):
    """Probe the frozen stage-1 student on the labeled few-shot split."""
    parser = argparse.ArgumentParser(description="Linear probe of the KD student.")
    parser.add_argument("--config", required=True, help="Path to a YAML configuration file.")
    parser.add_argument(
        "--shots", type=int, default=None,
        help="Override data.finetune_per_class (images per class for the probe).",
    )
    parser.add_argument("--version", default=None, help="Run version to probe.")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    version = resolve_version(config["experiment"], args.version, interactive=True)
    logger.info("Run: %s", run_label(config, version))
    run_probe(config, version=version, shots=args.shots)


if __name__ == "__main__":
    main()
