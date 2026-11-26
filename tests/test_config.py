"""Tests for the YAML configuration loader."""

from pathlib import Path

import pytest
import yaml

from pretrainer.utils.config import apply_overrides, load_config


def test_load_config_returns_the_yaml_mapping(tmp_path):
    path = tmp_path / "config.yaml"
    values = {"data": {"batch_size": 8}, "knn_k": 20}
    path.write_text(yaml.safe_dump(values), encoding="utf-8")

    assert load_config(path) == values


def test_load_config_returns_empty_dict_for_an_empty_file(tmp_path):
    path = tmp_path / "empty.yaml"
    path.write_text("", encoding="utf-8")

    assert load_config(path) == {}


def test_load_config_rejects_a_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "missing.yaml")


def test_apply_overrides_sets_nested_values_and_types():
    config = {"model": {"pca": {"loss": "smooth_l1", "alpha": 0.5}}}
    apply_overrides(config, ["model.pca.loss=cosine", "model.pca.alpha=0.7"])
    assert config["model"]["pca"] == {"loss": "cosine", "alpha": 0.7}


def test_apply_overrides_creates_missing_sections():
    config = {}
    apply_overrides(config, ["model.pca.w_feature=2", "trainer.max_epochs=3"])
    assert config == {
        "model": {"pca": {"w_feature": 2}},
        "trainer": {"max_epochs": 3},
    }


def test_every_dataset_config_enables_pca():
    configs = Path(__file__).resolve().parents[1] / "configs"
    for name in ("cub", "dtd", "flowers102", "cifar100"):
        config = load_config(configs / f"kd_{name}.yaml")
        assert config["output_dir"] == f"runs/kd_{name}"
        assert config["model"]["teacher_model_id"] == "convnext_tiny.dinov3_lvd1689m"
        pca = config["model"]["pca"]
        assert pca["enabled"] is True
        assert pca["path"] == f"runs/kd_{name}/pca.pt"
        assert pca["k"] == 512
        assert pca["feature"] == "cls"
        assert pca["fit_split"] in {"bank", "train"}
        assert pca["loss"] in {"smooth_l1", "cosine", "smooth_l1+cosine"}
        assert 0.0 <= pca["whitening_alpha"] <= 1.0
        assert pca["whitening_epsilon"] > 0.0
        assert "swa" not in config and "ema" not in config
        assert "swa" not in config["finetune"] and "ema" not in config["finetune"]
