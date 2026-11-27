"""Head-only linear probe of a stage-1 best checkpoint.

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
    resolve_version,
    run_label,
    set_seed,
    stage_dir,
)

logger = get_logger(__name__)


def run_probe(config: dict, version: str | None = None) -> dict:
    """Train a linear probe on frozen stage-1 features and report validation accuracy."""
    set_seed(
        config["trainer"].get("seed", 42),
        deterministic=config["trainer"].get("deterministic", False),
    )
    probe_config = config["probe"]
    data_config = config["data"]

    eval_data = dict(data_config)
    eval_data["per_class"] = None
    eval_data["stage"] = "eval"
    datamodule = build_pretrain_datamodule(eval_data)
    datamodule.setup()

    probe_data = dict(data_config)
    probe_data["per_class"] = None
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

    # The test split is reserved for pipeline/test.py; only validation is read here.
    results = {
        "probe_top1": evaluate_supervised(module, datamodule.val_dataloader())["test_acc"]
    }
    output_dir = stage_dir(config, version, "probe")
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "test_metrics.json").write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf-8"
    )
    for name, value in results.items():
        print(f"{name:>20}: {value:.4f}")
    return results


def main(argv=None):
    """Probe the frozen stage-1 student on the labeled split."""
    parser = argparse.ArgumentParser(description="Linear probe of the KD student.")
    parser.add_argument("--config", required=True, help="Path to a YAML configuration file.")
    parser.add_argument("--version", default=None, help="Run version to probe.")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    version = resolve_version(config["experiment"], args.version, interactive=True)
    logger.info("Run: %s", run_label(config, version))
    run_probe(config, version=version)


if __name__ == "__main__":
    main()
