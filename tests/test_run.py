"""Tests for reproducibility helpers."""

import torch

from pretrainer.utils.run import set_seed


def test_set_seed_enables_benchmark_when_determinism_is_not_requested(monkeypatch):
    monkeypatch.setattr(torch.backends.cudnn, "benchmark", False)
    monkeypatch.setattr(torch.backends.cudnn, "deterministic", True)

    set_seed(7)

    assert torch.backends.cudnn.benchmark is True
    assert torch.backends.cudnn.deterministic is False


def test_set_seed_disables_benchmark_for_deterministic_execution(monkeypatch):
    monkeypatch.setattr(torch.backends.cudnn, "benchmark", True)
    monkeypatch.setattr(torch.backends.cudnn, "deterministic", False)

    set_seed(7, deterministic=True)

    assert torch.backends.cudnn.benchmark is False
    assert torch.backends.cudnn.deterministic is True
