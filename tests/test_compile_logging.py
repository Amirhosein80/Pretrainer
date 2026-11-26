"""Regression tests for compile-safe logging and Inductor settings."""

from types import SimpleNamespace

import torch
import torch._dynamo
import torch._inductor.config as inductor_config

from pretrainer.engine.training import compile_module
from pretrainer.models.base import CompiledLightningModule
from pretrainer.models.kd import KDPretrainModule
from pretrainer.models.supervised import SupervisedModule


def test_lightning_modules_disable_dynamo_for_metric_logging():
    for module_cls in (KDPretrainModule, SupervisedModule):
        assert issubclass(module_cls, CompiledLightningModule)
        assert getattr(module_cls.log, "_torchdynamo_disable", False)


def _patch_low_sm_gpu(monkeypatch, sm_count=58):
    monkeypatch.setattr(torch._dynamo.config, "suppress_errors", False, raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda index: SimpleNamespace(multi_processor_count=sm_count),
    )


def test_compile_module_disables_max_autotune_on_low_sm_gpu(monkeypatch):
    _patch_low_sm_gpu(monkeypatch)
    monkeypatch.setattr(inductor_config, "max_autotune", True)
    monkeypatch.setattr(inductor_config, "max_autotune_gemm", True)
    monkeypatch.setattr(torch, "compile", lambda module, **kwargs: module)

    compile_module(torch.nn.Linear(2, 2), {"enabled": True, "backend": "inductor"})

    assert inductor_config.max_autotune is False
    assert inductor_config.max_autotune_gemm is False


def test_compile_module_downgrades_max_autotune_mode_on_low_sm_gpu(monkeypatch):
    _patch_low_sm_gpu(monkeypatch)
    calls = {}

    def fake_compile(module, **kwargs):
        calls.update(kwargs)
        return module

    monkeypatch.setattr(torch, "compile", fake_compile)

    result = compile_module(
        torch.nn.Linear(2, 2),
        {"enabled": True, "backend": "inductor", "mode": "max-autotune"},
    )

    assert result is not None
    assert "mode" not in calls
    assert calls["backend"] == "inductor"


def test_compile_module_keeps_max_autotune_mode_on_capable_gpu(monkeypatch):
    _patch_low_sm_gpu(monkeypatch, sm_count=80)
    monkeypatch.setattr(inductor_config, "max_autotune", True)
    monkeypatch.setattr(inductor_config, "max_autotune_gemm", True)
    calls = {}

    def fake_compile(module, **kwargs):
        calls.update(kwargs)
        return module

    monkeypatch.setattr(torch, "compile", fake_compile)

    compile_module(
        torch.nn.Linear(2, 2),
        {"enabled": True, "backend": "inductor", "mode": "max-autotune"},
    )

    assert calls["mode"] == "max-autotune"
    assert inductor_config.max_autotune is True
    assert inductor_config.max_autotune_gemm is True
