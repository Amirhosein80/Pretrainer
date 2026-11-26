"""Tests for the PCA feature-distillation losses."""

import pytest
import torch
import torch.nn.functional as F

from pretrainer.models.losses import DistillLoss

MODES = ("smooth_l1", "cosine", "smooth_l1+cosine")


@pytest.mark.parametrize("mode", MODES)
def test_identical_features_give_a_zero_loss(mode):
    torch.manual_seed(0)
    teacher = torch.randn(6, 5)
    loss_fn = DistillLoss(feature_mode=mode)
    parts, loss = loss_fn.feature_loss(teacher.clone(), teacher)
    assert loss == pytest.approx(0.0, abs=1e-6)
    assert all(torch.isfinite(value) for value in parts.values())


@pytest.mark.parametrize("mode", MODES)
def test_losses_are_finite_and_non_negative(mode):
    torch.manual_seed(1)
    student = torch.randn(8, 5)
    teacher = torch.randn(8, 5)
    loss_fn = DistillLoss(feature_mode=mode)
    parts, loss = loss_fn.feature_loss(student, teacher)
    assert torch.isfinite(loss)
    assert loss.item() >= 0.0
    assert set(parts) == {"smooth_l1", "cosine"}


def test_combined_loss_matches_the_formula():
    torch.manual_seed(2)
    student = torch.randn(10, 4)
    teacher = torch.randn(10, 4)
    alpha = 0.3

    loss_fn = DistillLoss(feature_mode="smooth_l1+cosine", feature_alpha=alpha)
    parts, loss = loss_fn.feature_loss(student, teacher)

    smooth_l1 = F.smooth_l1_loss(student, teacher, beta=1.0)
    cosine = 1.0 - F.cosine_similarity(student, teacher, dim=-1).mean()
    expected = alpha * smooth_l1 + (1.0 - alpha) * cosine
    torch.testing.assert_close(loss, expected, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(parts["smooth_l1"], smooth_l1)
    torch.testing.assert_close(parts["cosine"], cosine)


def test_selected_mode_returns_its_own_component():
    torch.manual_seed(3)
    student = torch.randn(7, 4)
    teacher = torch.randn(7, 4)

    _, sl1_loss = DistillLoss(feature_mode="smooth_l1").feature_loss(student, teacher)
    _, cos_loss = DistillLoss(feature_mode="cosine").feature_loss(student, teacher)

    torch.testing.assert_close(sl1_loss, F.smooth_l1_loss(student, teacher, beta=1.0))
    torch.testing.assert_close(
        cos_loss, 1.0 - F.cosine_similarity(student, teacher, dim=-1).mean()
    )


def test_cosine_is_stable_for_zero_vectors():
    student = torch.zeros(3, 4)
    teacher = torch.randn(3, 4)

    loss_fn = DistillLoss(feature_mode="cosine")
    parts, loss = loss_fn.feature_loss(student, teacher)

    assert torch.isfinite(loss)
    assert loss == pytest.approx(1.0, abs=1e-6)
    assert torch.isfinite(parts["smooth_l1"])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"w_gram": -1.0},
        {"w_rkd_d": float("nan")},
        {"feature_alpha": 1.2},
        {"gram_mode": "bad"},
        {"feature_mode": "bad"},
        {"max_triplets": 0},
    ],
)
def test_invalid_loss_configuration_is_rejected(kwargs):
    with pytest.raises(ValueError):
        DistillLoss(**kwargs)


def test_all_losses_disabled_returns_a_zero_tensor():
    student_cls, student_patch = torch.randn(4, 6), torch.randn(4, 5, 3)
    teacher_cls, teacher_patch = torch.randn(4, 8), torch.randn(4, 5, 9)
    loss_fn = DistillLoss(w_gram=0.0, w_rkd_d=0.0, w_rkd_a=0.0)

    parts, total = loss_fn(student_cls, student_patch, teacher_cls, teacher_patch)

    assert parts == {}
    assert isinstance(total, torch.Tensor)
    assert total.item() == pytest.approx(0.0)
