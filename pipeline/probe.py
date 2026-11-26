"""Head-only linear probe of the stage-1 best checkpoint.

Example
-------
uv run python pipeline/probe.py --config configs/kd_cub.yaml
"""

from __future__ import annotations

import argparse

from pretrainer.data.datasets import build_pretrain_datamodule, build_train_transform
from pretrainer.engine.evaluate import evaluate_supervised
from pretrainer.engine.training import build_trainer, compile_module
from pretrainer.models import Student, SupervisedModule
from pretrainer.utils.config import load_config
from pretrainer.utils.run import best_checkpoint_path, get_logger, set_seed

logger = get_logger(__name__)


def run_probe(config: dict) -> dict:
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

    stage1_ckpt = best_checkpoint_path(config)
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
    trainer = build_trainer(config, stage="probe")
    trainer.fit(module, datamodule=probe_datamodule)

    # The test split is reserved for pipeline/test.py; only validation is read here.
    results = {
        "probe_top1": evaluate_supervised(module, datamodule.val_dataloader())["test_acc"]
    }
    for name, value in results.items():
        print(f"{name:>20}: {value:.4f}")
    return results


def main(argv=None):
    """Probe the frozen stage-1 student on the labeled split."""
    parser = argparse.ArgumentParser(description="Linear probe of the KD student.")
    parser.add_argument("--config", required=True, help="Path to a YAML configuration file.")
    args = parser.parse_args(argv)

    run_probe(load_config(args.config))


if __name__ == "__main__":
    main()
