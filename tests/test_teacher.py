"""Tests for the frozen DINOv3 teacher wrappers (offline, stubbed timm)."""

import torch
import torch.nn as nn

import pretrainer.models.teacher as teacher_module
from pretrainer.models.teacher import DEFAULT_TEACHER_MODEL, DINOv3FeatureExtractor


class FakeConvNext(nn.Module):
    """Minimal ConvNeXt stand-in with the real stage shapes."""

    def __init__(self):
        super().__init__()
        self.num_features = 768
        self.feature_info = [
            {"num_chs": 96, "reduction": 4},
            {"num_chs": 192, "reduction": 8},
            {"num_chs": 384, "reduction": 16},
            {"num_chs": 768, "reduction": 32},
        ]
        self.head = nn.Module()
        self.head.norm = nn.Identity()
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward_intermediates(self, x, indices, output_fmt, intermediates_only):
        batch = x.shape[0]
        assert tuple(indices) == (2, 3)
        stage2 = torch.full((batch, 384, 14, 14), 7.0)
        final = torch.full((batch, 768, 7, 7), 3.0)
        return final, [stage2, final]


def test_default_teacher_is_convnext_tiny_dinov3():
    assert DEFAULT_TEACHER_MODEL == "convnext_tiny.dinov3_lvd1689m"


def test_convnext_teacher_loads_timm_hub_weights(monkeypatch):
    calls = {}
    fake = FakeConvNext()

    def fake_create_model(name, **kwargs):
        calls["model_name"] = name
        return fake

    monkeypatch.setattr(teacher_module.timm, "create_model", fake_create_model)
    monkeypatch.setattr(
        teacher_module,
        "hf_hub_download",
        lambda **kwargs: calls.update(kwargs) or "cached/model.safetensors",
    )
    monkeypatch.setattr(
        teacher_module,
        "load_checkpoint",
        lambda model, path, **kwargs: calls.setdefault("checkpoint", path),
    )

    teacher = DINOv3FeatureExtractor("convnext_tiny.dinov3_lvd1689m")

    assert calls["model_name"] == "convnext_tiny"
    assert calls["repo_id"] == "timm/convnext_tiny.dinov3_lvd1689m"
    assert calls["filename"] == "model.safetensors"
    assert calls["checkpoint"] == "cached/model.safetensors"
    assert teacher.num_features == 768
    assert teacher.patch_channels == 384
    assert not any(parameter.requires_grad for parameter in teacher.parameters())


def test_convnext_teacher_uses_stride16_stage_for_patch_tokens(monkeypatch):
    fake = FakeConvNext()
    monkeypatch.setattr(teacher_module.timm, "create_model", lambda *a, **k: fake)
    monkeypatch.setattr(teacher_module, "hf_hub_download", lambda **k: "ckpt")
    monkeypatch.setattr(teacher_module, "load_checkpoint", lambda *a, **k: None)

    teacher = DINOv3FeatureExtractor("convnext_tiny.dinov3_lvd1689m")
    cls, patches = teacher(torch.randn(2, 3, 224, 224))

    # Pooled final stage (constant 3) and stride-16 stage (constant 7), with
    # no interpolation: 14x14 = 196 tokens at 224px.
    assert cls.shape == (2, 768)
    torch.testing.assert_close(cls, torch.full((2, 768), 3.0))
    assert patches.shape == (2, 196, 384)
    torch.testing.assert_close(patches, torch.full((2, 196, 384), 7.0))
