"""Tests for the SVD/PCA teacher transform."""

import pytest
import torch

from pretrainer.models.pca import (
    PCATransform,
    collect_cls_features,
)


def _aligned(expected: torch.Tensor, actual: torch.Tensor) -> torch.Tensor:
    """Flip expected columns so each matches the (sign-fixed) actual column."""
    aligned = expected.clone()
    for column in range(expected.shape[1]):
        if torch.dot(aligned[:, column], actual[:, column]) < 0:
            aligned[:, column] = -aligned[:, column]
    return aligned


def test_fit_pca_matches_the_mathematical_expression():
    torch.manual_seed(0)
    features = torch.randn(80, 12)
    k = 5

    pca = PCATransform.fit(features, k)

    mean = features.mean(dim=0)
    centered = features - mean
    _, singular_values, vh = torch.linalg.svd(centered, full_matrices=False)
    # torch.linalg.svd returns Vh = V^T, so V_k = Vh[:k].T (not Vh[:k]).
    v_k = vh[:k].T

    torch.testing.assert_close(pca.mean, mean, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(
        pca.components, _aligned(v_k, pca.components), atol=1e-4, rtol=1e-4
    )
    torch.testing.assert_close(
        pca(features), centered @ pca.components, atol=1e-4, rtol=1e-4
    )
    torch.testing.assert_close(
        pca.singular_values, singular_values[:k], atol=1e-4, rtol=1e-4
    )


def test_components_are_orthonormal_and_sorted_by_variance():
    torch.manual_seed(1)
    pca = PCATransform.fit(torch.randn(120, 16), k=6)

    gram = pca.components.T @ pca.components
    torch.testing.assert_close(gram, torch.eye(6), atol=1e-5, rtol=1e-5)
    assert torch.all(pca.singular_values[:-1] >= pca.singular_values[1:])


def test_projection_is_centered():
    torch.manual_seed(2)
    pca = PCATransform.fit(torch.randn(60, 10), k=4)

    # Projecting the training mean yields the zero vector.
    assert torch.allclose(pca(pca.mean), torch.zeros(4), atol=1e-6)


def test_pca_has_no_trainable_parameters_and_frozen_buffers():
    pca = PCATransform.fit(torch.randn(40, 8), k=3)

    assert list(pca.parameters()) == []
    assert all(not buffer.requires_grad for buffer in pca.buffers())


def test_projection_handles_token_tensors():
    torch.manual_seed(3)
    pca = PCATransform.fit(torch.randn(50, 12), k=4)
    tokens = torch.randn(2, 7, 12)

    projected = pca(tokens)

    assert projected.shape == (2, 7, 4)
    torch.testing.assert_close(
        projected, (tokens - pca.mean) @ pca.components, atol=1e-5, rtol=1e-5
    )


def test_save_and_load_roundtrip(tmp_path):
    pca = PCATransform.fit(torch.randn(64, 10), k=5, whitening_alpha=0.5)
    path = pca.save(tmp_path / "pca.pt")

    loaded = PCATransform.load(path)

    assert loaded.k == 5
    assert loaded.input_dim == 10
    assert loaded.feature == "cls"
    assert loaded.whitening_alpha == pytest.approx(0.5)
    torch.testing.assert_close(loaded.mean, pca.mean)
    torch.testing.assert_close(loaded.components, pca.components)
    torch.testing.assert_close(loaded.singular_values, pca.singular_values)
    torch.testing.assert_close(loaded.eigenvalues, pca.eigenvalues)
    torch.testing.assert_close(loaded.whitening_scale, pca.whitening_scale)
    torch.testing.assert_close(loaded.explained_variance_ratio, pca.explained_variance_ratio)


def test_whitening_matches_the_damped_formula():
    torch.manual_seed(4)
    features = torch.randn(80, 10)
    k = 4
    alpha, eps = 0.6, 1.0e-3
    pca = PCATransform.fit(features, k, whitening_alpha=alpha, whitening_epsilon=eps)

    centered = features - pca.mean
    # lambda_i = S_i^2 / (N-1), the eigenvalue of the unbiased covariance.
    _, singular_values, _ = torch.linalg.svd(centered.double(), full_matrices=False)
    eigenvalues = singular_values[:k].pow(2) / (features.shape[0] - 1)
    z_t = centered @ pca.components  # projection is checked separately above
    expected = z_t * (eigenvalues.float() + eps).pow(-alpha / 2)

    torch.testing.assert_close(pca(features), expected, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(
        pca.whitening_scale, (pca.eigenvalues + eps).pow(-alpha / 2)
    )


def test_whitening_alpha_zero_is_the_plain_pca_projection():
    torch.manual_seed(5)
    features = torch.randn(60, 9)
    pca = PCATransform.fit(features, k=4)

    plain = (features - pca.mean) @ pca.components
    torch.testing.assert_close(pca(features), plain)
    torch.testing.assert_close(pca.whitening_scale, torch.ones(4))


def test_whitening_alpha_one_unitizes_component_variances():
    torch.manual_seed(6)
    features = torch.randn(200, 8)
    pca = PCATransform.fit(features, k=4, whitening_alpha=1.0)

    variances = pca(features).var(dim=0, unbiased=True)
    assert variances.mean() == pytest.approx(1.0, abs=5e-2)


def test_set_whitening_can_be_changed_without_refitting(tmp_path):
    torch.manual_seed(7)
    pca = PCATransform.fit(torch.randn(60, 8), k=3)
    sample = torch.randn(4, 8)
    before = pca(sample)

    pca.set_whitening(0.5)

    assert pca.whitening_alpha == pytest.approx(0.5)
    assert all(not buffer.requires_grad for buffer in pca.buffers())
    assert not torch.allclose(before, pca(sample), atol=1e-6)
    path = pca.save(tmp_path / "pca.pt")
    assert PCATransform.load(path).whitening_alpha == pytest.approx(0.5)


def test_pca_load_rejects_a_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        PCATransform.load(tmp_path / "absent.pt")


@pytest.mark.parametrize("features", [torch.empty(0, 8), torch.randn(1, 8)])
def test_fit_rejects_empty_or_single_sample_banks(features):
    with pytest.raises(ValueError, match="at least two"):
        PCATransform.fit(features)


@pytest.mark.parametrize("k", [0, -1, 9])
def test_fit_rejects_invalid_component_counts(k):
    with pytest.raises(ValueError, match="component count"):
        PCATransform.fit(torch.randn(20, 8), k=k)


@pytest.mark.parametrize("alpha,epsilon", [(-0.1, 1e-6), (1.2, 1e-6), (0.5, 0.0)])
def test_whitening_validation_rejects_invalid_values(alpha, epsilon):
    pca = PCATransform.fit(torch.randn(20, 8), k=4)
    with pytest.raises(ValueError, match="whitening"):
        pca.set_whitening(alpha, epsilon)


# --------------------------------------------------------------- teacher helpers


class _StubTeacher:
    """Callable teacher stub returning a fixed CLS and dummy patch tokens."""

    def __init__(self, value=2.0):
        self.value = value

    def __call__(self, images):
        batch = images.shape[0]
        return (
            torch.full((batch, 6), self.value),
            torch.zeros(batch, 4, 6),
        )


def test_collect_cls_features_stacks_teacher_outputs():
    loader = [(torch.randn(3, 3, 8, 8),), (torch.randn(2, 3, 8, 8),)]
    features = collect_cls_features(_StubTeacher(3.0), loader)
    assert features.shape == (5, 6)
    torch.testing.assert_close(features, torch.full((5, 6), 3.0))
