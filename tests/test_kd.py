"""Tests for relational distillation losses, the KD module, and evaluation."""

from types import SimpleNamespace

import pytorch_lightning as pl
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from pretrainer.engine.evaluate import (
    collect_all,
    evaluate_module,
    evaluate_supervised,
    knn_transfer,
    linear_probe_accuracy,
    patch_gram_cosine,
)
from pretrainer.models import KDPretrainModule
from pretrainer.models.losses import DistillLoss, gram_loss
from pretrainer.models.pca import PCATransform
from pretrainer.models import Student


class FakeTeacher(nn.Module):
    """Tiny stand-in for DINOv3: returns ``(cls [B, D], patch [B, N, D])``."""

    def __init__(self, num_tokens=4, dim=8, seed=0):
        super().__init__()
        self.num_tokens = num_tokens
        self.dim = dim
        self.generator = torch.Generator().manual_seed(seed)
        # A frozen parameter makes the checkpoint-stripping test meaningful.
        self.dummy = nn.Linear(2, 2)

    def forward(self, x):
        batch = x.shape[0]
        cls = torch.randn(batch, self.dim, generator=self.generator)
        patch = torch.randn(batch, self.num_tokens, self.dim, generator=self.generator)
        return cls, patch


class FakeStudent(nn.Module):
    """Tiny stand-in returning ``(cls [B, 6], patch [B, 4, 6])``."""

    last_feature_dim = 6

    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(3, self.last_feature_dim)

    def forward(self, x):
        pooled = F.adaptive_avg_pool2d(x, (2, 2)).flatten(2).transpose(1, 2)
        return self.proj(pooled.mean(1)), self.proj(pooled)


def build_module(**overrides):
    pca_save_path = overrides.pop("pca_save_path", None)
    kwargs = dict(
        lr=1e-3,
        weight_decay=1e-4,
        warmup_epochs=0,
        max_epochs=1,
        teacher=FakeTeacher(),
        student=FakeStudent(),
        pca_save_path=pca_save_path,
    )
    kwargs.update(overrides)
    return KDPretrainModule(**kwargs)


def make_batch(batch_size=2, size=16):
    return torch.randn(batch_size, 3, size, size)


def fit_module_pca(module, loader=None):
    """Run ``on_fit_start`` with a stub trainer/datamodule (no real fit needed)."""
    datamodule = TinyDataModule()
    if loader is not None:
        datamodule.bank_dataloader = lambda: loader
        datamodule.train_dataloader = lambda: loader
    module._trainer = SimpleNamespace(
        datamodule=datamodule, estimated_stepping_batches=10
    )
    module._device = torch.device("cpu")
    module.on_fit_start()
    return module


class ConstantTeacher(nn.Module):
    """Teacher stub with a fixed CLS vector, for deterministic refit checks."""

    dim = 8

    def __init__(self, value: float):
        super().__init__()
        self.value = value

    def forward(self, x):
        batch = x.shape[0]
        cls = torch.full((batch, self.dim), self.value)
        patches = torch.zeros(batch, 4, self.dim)
        return cls, patches


def test_real_student_matches_the_dino_patch_grid():
    student = Student()
    cls, tokens = student(torch.randn(2, 3, 256, 256))
    assert cls.shape == (2, 512)
    assert tokens.shape == (2, 256, 256)  # 16x16, like DINOv3 patch-16
    assert student.last_feature_dim == 512
    assert student.token_dim == 256


def test_module_forwards_gram_mode():
    module = build_module(gram_mode="smooth_l1")
    assert module.loss_fn.gram_mode == "smooth_l1"


# --------------------------------------------------------------------- losses


@pytest.mark.parametrize("mode", ["cosine", "smooth_l1"])
def test_gram_loss_is_zero_for_identical_gram_matrices(mode):
    tokens = torch.randn(3, 5, 7)
    assert gram_loss(tokens, tokens.clone(), mode=mode) == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("mode", ["cosine", "smooth_l1"])
def test_gram_loss_is_dimension_agnostic_and_finite(mode):
    teacher = torch.randn(4, 5, 9)
    student = torch.randn(4, 5, 3)
    loss = gram_loss(student, teacher, mode=mode)
    assert 0.0 <= loss.item() <= 2.0
    assert torch.isfinite(loss)


def test_distill_loss_forwards_the_gram_mode():
    student_cls, student_patch = torch.randn(4, 6), torch.randn(4, 5, 3)
    teacher_cls, teacher_patch = torch.randn(4, 8), torch.randn(4, 5, 9)
    loss_fn = DistillLoss(w_rkd_d=0.0, w_rkd_a=0.0, gram_mode="smooth_l1")
    parts, _ = loss_fn(student_cls, student_patch, teacher_cls, teacher_patch)
    torch.testing.assert_close(
        parts["gram"], gram_loss(student_patch, teacher_patch, mode="smooth_l1")
    )


def test_rkd_distance_loss_is_zero_for_identical_relations():
    torch.manual_seed(0)
    teacher = torch.randn(6, 4)
    assert DistillLoss()._rkd_distance(teacher.clone(), teacher) == pytest.approx(0.0, abs=1e-5)


def test_rkd_distance_loss_is_scale_invariant():
    torch.manual_seed(0)
    teacher = torch.randn(6, 4)
    student = teacher * 7.0 + 3.0  # different scale/offset, same relations
    assert DistillLoss()._rkd_distance(student, teacher) == pytest.approx(0.0, abs=1e-5)


def test_rkd_distance_loss_reacts_to_changed_relations():
    torch.manual_seed(0)
    teacher = torch.randn(6, 4)
    student = torch.randn(6, 4)
    assert DistillLoss()._rkd_distance(student, teacher) > 0.0


def test_rkd_angle_loss_matches_scaled_embeddings():
    torch.manual_seed(0)
    teacher = torch.randn(6, 4)
    student = teacher * 3.0 + 5.0  # translation + scale leave angles intact
    assert DistillLoss()._rkd_angle(student, teacher) == pytest.approx(0.0, abs=1e-5)


def test_rkd_angle_loss_matches_official_all_triplets_formula():
    torch.manual_seed(0)
    student = torch.randn(6, 4)
    teacher = torch.randn(6, 3)

    # lenscloth/RKD metric/loss.py: RKdAngle.forward
    td = teacher.unsqueeze(0) - teacher.unsqueeze(1)
    t_angle = torch.bmm(
        F.normalize(td, p=2, dim=2), F.normalize(td, p=2, dim=2).transpose(1, 2)
    ).reshape(-1)
    sd = student.unsqueeze(0) - student.unsqueeze(1)
    s_angle = torch.bmm(
        F.normalize(sd, p=2, dim=2), F.normalize(sd, p=2, dim=2).transpose(1, 2)
    ).reshape(-1)
    expected = F.smooth_l1_loss(s_angle, t_angle, reduction="mean")

    torch.testing.assert_close(DistillLoss()._rkd_angle(student, teacher), expected, atol=1e-6, rtol=1e-6)


def test_distill_loss_weights_can_disable_terms():
    student_cls, student_patch = torch.randn(4, 6), torch.randn(4, 5, 3)
    teacher_cls, teacher_patch = torch.randn(4, 8), torch.randn(4, 5, 9)
    loss_fn = DistillLoss(w_gram=1.0, w_rkd_d=0.0, w_rkd_a=0.0)
    parts, total = loss_fn(student_cls, student_patch, teacher_cls, teacher_patch)
    assert set(parts) == {"gram"}
    assert total == parts["gram"]


# ------------------------------------------------------------------ kd module


def test_forward_returns_student_and_teacher_cls_and_patch_tokens():
    module = build_module()
    images = make_batch()

    (cls_s, patch_s), (cls_t, patch_t) = module(images)

    assert cls_s.shape == (2, 6)
    assert patch_s.shape == (2, 4, 6)
    assert cls_t.shape == (2, 8)
    assert patch_t.shape == (2, 4, 8)
    assert cls_s.requires_grad and patch_s.requires_grad
    assert not cls_t.requires_grad and not patch_t.requires_grad


def test_training_step_uses_clean_images_without_mixing():
    module = build_module()
    images = make_batch()
    recorded = []
    student_forward = module.student.forward

    def recording_student(x):
        recorded.append(x.detach().clone())
        return student_forward(x)

    module.student.forward = recording_student
    loss = module.training_step((images,), 0)

    assert torch.isfinite(loss)
    torch.testing.assert_close(recorded[0], images)


def test_validation_and_test_steps_are_finite():
    module = build_module()
    images = make_batch()
    assert torch.isfinite(module.validation_step((images,), 0))
    assert torch.isfinite(module.test_step((images,), 0))


def test_optimizer_groups_exclude_the_teacher_and_cover_trainable_weights():
    module = build_module()
    optimizer = module.configure_optimizers()["optimizer"]
    trainable = {id(p) for _, p in module.named_parameters() if p.requires_grad}
    grouped = {id(p) for group in optimizer.param_groups for p in group["params"]}
    assert grouped == trainable


def test_fit_logs_all_three_loss_components(tmp_path):
    module = build_module()
    trainer = pl.Trainer(
        max_epochs=1,
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_progress_bar=False,
        enable_checkpointing=False,
        enable_model_summary=False,
        log_every_n_steps=1,
        num_sanity_val_steps=0,
    )
    trainer.fit(module, datamodule=TinyDataModule())

    logged = trainer.callback_metrics
    assert "train_loss" in logged and "val_loss" in logged
    assert {"train_gram_loss", "train_rkd_d_loss", "train_rkd_a_loss"} <= set(logged)


def test_load_checkpoint_ignores_frozen_teacher_weights(tmp_path):
    module = build_module()
    path = tmp_path / "last.ckpt"
    stripped = {k: v for k, v in module.state_dict().items() if not k.startswith("teacher.")}
    torch.save(stripped, path)
    saved = torch.load(path, weights_only=True)
    assert not any(key.startswith("teacher.") for key in saved)

    other = build_module()
    other.load_checkpoint(path)
    torch.testing.assert_close(other.student.proj.weight, module.student.proj.weight)


def test_load_state_dict_ignores_frozen_pca_keys():
    """Real checkpoints carry fitted pca.* buffers; a fresh module must load them."""
    module = build_module()
    state = dict(module.state_dict())  # includes teacher.* by design
    state.update(
        {
            "pca.mean": torch.randn(6),
            "pca.components": torch.randn(6, 6),
            "pca.singular_values": torch.randn(6),
            "pca.eigenvalues": torch.randn(6),
            "pca.whitening_scale": torch.randn(6),
        }
    )
    other = build_module()
    assert other.pca is None  # fresh evaluation/resume modules have no fitted PCA

    result = other.load_state_dict(state, strict=True)

    assert result.missing_keys == []
    assert result.unexpected_keys == []
    torch.testing.assert_close(other.student.proj.weight, module.student.proj.weight)


def test_strict_loading_still_rejects_unexpected_keys_beyond_frozen_ones():
    state = {k: v for k, v in build_module().state_dict().items() if not k.startswith("teacher.")}
    state["pca.mean"] = torch.zeros(6)
    state["loss_fn.bogus"] = torch.zeros(1)

    with pytest.raises(RuntimeError, match="Unexpected student keys"):
        build_module().load_state_dict(state, strict=True)


def test_strict_loading_accepts_student_only_and_ignores_teacher_keys():
    module = build_module()
    state = dict(module.state_dict())  # includes teacher.* by design
    other = build_module()

    result = other.load_state_dict(state, strict=True)

    assert result.missing_keys == []
    assert result.unexpected_keys == []
    torch.testing.assert_close(other.student.proj.weight, module.student.proj.weight)


def test_strict_loading_rejects_missing_student_parameter():
    state = {k: v for k, v in build_module().state_dict().items() if not k.startswith("teacher.")}
    del state["student.proj.weight"]

    with pytest.raises(RuntimeError, match="Missing student keys"):
        build_module().load_state_dict(state, strict=True)


def test_strict_loading_rejects_unexpected_student_parameter():
    state = {k: v for k, v in build_module().state_dict().items() if not k.startswith("teacher.")}
    state["student.extra"] = torch.zeros(1)

    with pytest.raises(RuntimeError, match="Unexpected student keys"):
        build_module().load_state_dict(state, strict=True)


def test_non_strict_loading_reports_only_student_incompatibilities():
    state = {k: v for k, v in build_module().state_dict().items() if not k.startswith("teacher.")}
    del state["student.proj.bias"]
    state["student.extra"] = torch.zeros(1)

    result = build_module().load_state_dict(state, strict=False)

    assert result.missing_keys == ["student.proj.bias"]
    assert result.unexpected_keys == ["student.extra"]
    assert not any(key.startswith("teacher.") for key in result.missing_keys)


# ---------------------------------------------------------------- pca branch


def test_pca_is_not_installed_before_fit_starts(tmp_path):
    module = build_module(pca={}, pca_save_path=str(tmp_path / "pca.pt"))
    assert module.pca is None
    assert not (tmp_path / "pca.pt").exists()


def test_module_without_pca_config_never_fits_it(tmp_path):
    module = build_module()
    module._device = torch.device("cpu")
    module.on_fit_start()
    assert module.pca is None
    assert not (tmp_path / "pca.pt").exists()


def test_pca_is_disabled_when_enabled_is_false(tmp_path):
    module = build_module(pca={"enabled": False}, pca_save_path=str(tmp_path / "pca.pt"))
    fit_module_pca(module)
    assert module.pca is None
    assert not (tmp_path / "pca.pt").exists()


def test_invalid_feature_weight_is_rejected(tmp_path):
    module = build_module(
        pca={"w_feature": -1.0}, pca_save_path=str(tmp_path / "pca.pt")
    )
    with pytest.raises(ValueError, match="w_feature"):
        fit_module_pca(module)


def test_pca_branch_applies_configurable_whitening(tmp_path):
    module = build_module(
        pca={
            "loss": "smooth_l1",
            "whitening_alpha": 0.7,
            "whitening_epsilon": 1.0e-3,
        },
        pca_save_path=str(tmp_path / "pca.pt"),
    )
    fit_module_pca(module)
    teacher_cls, _ = module._encode_target(make_batch())

    assert module.pca.whitening_alpha == pytest.approx(0.7)
    plain = (teacher_cls - module.pca.mean) @ module.pca.components
    expected = plain * module.pca.whitening_scale
    torch.testing.assert_close(module.pca(teacher_cls), expected)


def test_pca_is_refit_on_every_fit_and_overwrites_the_artifact(tmp_path):
    path = tmp_path / "pca.pt"
    module = build_module(
        teacher=ConstantTeacher(1.0), pca={}, pca_save_path=str(path)
    )
    loader = DataLoader(TinyPairDataset(), batch_size=4)

    fit_module_pca(module, loader=loader)
    first = PCATransform.load(path).mean.clone()
    torch.testing.assert_close(first, torch.full_like(first, 1.0))

    module.teacher = ConstantTeacher(5.0)
    fit_module_pca(module, loader=loader)
    second = PCATransform.load(path).mean
    torch.testing.assert_close(second, torch.full_like(second, 5.0))
    assert not torch.equal(first, second)


def test_pca_branch_projects_the_teacher_to_the_student_shape(tmp_path):
    module = build_module(pca={}, pca_save_path=str(tmp_path / "pca.pt"))
    fit_module_pca(module)
    images = make_batch()

    student_cls, student_patch = module.student(images)
    teacher_cls, teacher_patch = module._encode_target(images)
    _, parts = module._step_loss(
        student_cls, student_patch, teacher_cls, teacher_patch
    )

    assert module.pca(teacher_cls).shape == student_cls.shape
    assert {"feature", "feat_smooth_l1", "feat_cosine"} <= set(parts)
    assert all(torch.isfinite(value) for value in parts.values())


def test_pca_branch_trains_the_student_and_keeps_pca_frozen(tmp_path):
    module = build_module(pca={"loss": "smooth_l1"}, pca_save_path=str(tmp_path / "pca.pt"))
    fit_module_pca(module)
    before = {name: value.clone() for name, value in module.pca.state_dict().items()}
    student_before = module.student.proj.weight.detach().clone()

    images = make_batch()
    student_cls, student_patch = module.student(images)
    teacher_cls, teacher_patch = module._encode_target(images)
    loss, _ = module._step_loss(
        student_cls, student_patch, teacher_cls, teacher_patch
    )
    loss.backward()

    grads = [parameter.grad for parameter in module.student.parameters()]
    assert all(grad is not None for grad in grads)
    assert any(grad.abs().sum() > 0 for grad in grads)
    assert all(parameter.grad is None for parameter in module.teacher.parameters())

    optimizer = module.configure_optimizers()["optimizer"]
    optimizer.step()
    for name, value in module.pca.state_dict().items():
        torch.testing.assert_close(value, before[name])
    assert not torch.equal(module.student.proj.weight, student_before)
    assert not any(parameter.requires_grad for parameter in module.pca.parameters())


def test_pca_branch_logs_every_feature_component(tmp_path):
    module = build_module(pca={"loss": "smooth_l1+cosine"}, pca_save_path=str(tmp_path / "pca.pt"))
    trainer = pl.Trainer(
        max_epochs=1,
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_progress_bar=False,
        enable_checkpointing=False,
        enable_model_summary=False,
        log_every_n_steps=1,
        num_sanity_val_steps=0,
    )
    trainer.fit(module, datamodule=TinyDataModule())

    logged = trainer.callback_metrics
    assert {
        "train_feat_smooth_l1_loss",
        "train_feat_cosine_loss",
        "train_feature_loss",
    } <= set(logged)


# ------------------------------------------------------------------ dataset


class TinyPairDataset(Dataset):
    """A handful of fixed noise images with paired labels."""

    def __init__(self, length=8):
        generator = torch.Generator().manual_seed(0)
        self.images = torch.randn(length, 3, 16, 16, generator=generator)
        self.labels = torch.arange(length) % 2

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        return self.images[index], self.labels[index]


class TinyDataModule(pl.LightningDataModule):
    """Minimal datamodule exposing the full labeled bank."""

    def __init__(self, batch_size=4):
        super().__init__()
        self.batch_size = batch_size
        self.num_classes = 2
        self.dataset = TinyPairDataset()

    def _loader(self):
        return DataLoader(self.dataset, batch_size=self.batch_size, shuffle=False)

    def train_dataloader(self):
        return self._loader()

    def val_dataloader(self):
        return self._loader()

    def test_dataloader(self):
        return self._loader()

    def reference_dataloader(self):
        return self._loader()

    def bank_dataloader(self):
        return self._loader()


# -------------------------------------------------------------- diagnostics


def test_collect_all_pools_student_and_teacher_cls_features():
    torch.manual_seed(0)
    module = build_module()
    loader = DataLoader(TinyPairDataset(), batch_size=4, shuffle=False)

    student, teacher, labels = collect_all(module, loader)

    assert student.shape == (8, 6)
    assert teacher.shape == (8, 8)
    assert labels.shape == (8,)


def test_patch_gram_cosine_returns_bounded_values():
    torch.manual_seed(0)
    module = build_module()
    loader = DataLoader(TinyPairDataset(), batch_size=4, shuffle=False)

    cls_cos, gram_cos = patch_gram_cosine(module, loader)
    assert -1.0 <= cls_cos <= 1.0
    assert 0.0 <= gram_cos <= 1.0


def test_knn_transfer_uses_the_external_bank():
    torch.manual_seed(0)
    bank = torch.cat([torch.randn(20, 8) + 3.0, torch.randn(20, 8) - 3.0])
    queries = torch.cat([torch.randn(5, 8) + 3.0, torch.randn(5, 8) - 3.0])
    bank_labels = torch.tensor([0] * 20 + [1] * 20)
    query_labels = torch.tensor([0] * 5 + [1] * 5)

    assert knn_transfer(bank, bank_labels, queries, query_labels, k=5) == 1.0


def test_linear_probe_accuracy_learns_separable_features():
    torch.manual_seed(0)
    train = torch.cat([torch.randn(40, 8) + 3.0, torch.randn(40, 8) - 3.0])
    test = torch.cat([torch.randn(10, 8) + 3.0, torch.randn(10, 8) - 3.0])
    train_labels = torch.tensor([0] * 40 + [1] * 40)
    test_labels = torch.tensor([0] * 10 + [1] * 10)

    assert linear_probe_accuracy(train, train_labels, test, test_labels) == pytest.approx(1.0)


def test_evaluate_module_reports_the_full_bank_and_teacher_ceiling():
    torch.manual_seed(0)
    module = build_module()
    metrics = evaluate_module(
        module, TinyDataModule(batch_size=4), split="val", probe_steps=25
    )

    assert metrics["num_images"] == 8
    for name in ("student", "teacher_raw"):
        assert 0.0 <= metrics[f"probe_full_{name}"] <= 1.0
        assert 0.0 <= metrics[f"knn_full_{name}"] <= 1.0
    assert -1.0 <= metrics["cls_cos"] <= 1.0
    assert "patch_gram_cos" in metrics


def test_evaluate_supervised_reports_loss_accuracy_and_num_images():
    torch.manual_seed(0)
    module = nn.Sequential(nn.Flatten(), nn.Linear(3 * 16 * 16, 2))
    module.device = torch.device("cpu")
    loader = DataLoader(TinyPairDataset(), batch_size=4)

    metrics = evaluate_supervised(module, loader)

    assert set(metrics) == {"num_images", "test_loss", "test_acc"}
    assert metrics["num_images"] == 8
    assert metrics["test_loss"] > 0.0
    assert 0.0 <= metrics["test_acc"] <= 1.0
    assert module.training is True  # original mode restored


def test_evaluate_supervised_uses_the_full_loader_and_restores_training_mode():
    torch.manual_seed(0)
    module = nn.Sequential(nn.Flatten(), nn.Linear(3 * 16 * 16, 2))
    module.device = torch.device("cpu")
    module.train()
    loader = DataLoader(TinyPairDataset(), batch_size=4)

    metrics = evaluate_supervised(module, loader)

    assert metrics["num_images"] == 8
    assert module.training is True


class ConstantRelationModule(nn.Module):
    """Return fixed feature shapes; relation values are injected by monkeypatch."""

    device = torch.device("cpu")

    def forward(self, x):
        batch = x.shape[0]
        zeros = torch.zeros(batch, 2)
        patches = torch.zeros(batch, 3, 2)
        return (zeros, patches), (zeros.clone(), patches.clone())


def test_patch_gram_cosine_weights_batches_by_sample_count(monkeypatch):
    module = ConstantRelationModule()
    loader = [
        (torch.randn(4, 3, 8, 8), torch.zeros(4)),
        (torch.randn(2, 3, 8, 8), torch.zeros(2)),
    ]

    def fake_cosine(x, y, dim):
        return torch.full((x.shape[0],), 1.0 if x.shape[0] == 4 else 0.0)

    monkeypatch.setattr("pretrainer.engine.evaluate.F.cosine_similarity", fake_cosine)
    monkeypatch.setattr(
        "pretrainer.engine.evaluate.gram_loss",
        lambda s, t: torch.tensor(0.0 if s.shape[0] == 4 else 1.0),
    )

    cls_cos, gram_cos = patch_gram_cosine(module, loader)

    assert cls_cos == pytest.approx(4 / 6)
    assert gram_cos == pytest.approx(4 / 6)  # 1 - gram_loss: 1.0, then 0.0


def test_evaluate_supervised_restores_training_mode_on_exception():
    class Exploding(nn.Module):
        device = torch.device("cpu")

        def forward(self, x):
            raise RuntimeError("boom")

    module = Exploding()
    module.train()
    loader = [(torch.randn(2, 3, 8, 8), torch.zeros(2))]

    with pytest.raises(RuntimeError, match="boom"):
        evaluate_supervised(module, loader)

    assert module.training is True
