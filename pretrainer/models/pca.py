"""Frozen SVD/PCA transform of teacher features with optional damped whitening.

``Z = (F - mean) @ V_k @ diag((lambda_i + eps)^(-alpha / 2))``.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn


class PCATransform(nn.Module):
    """``Z = (F - mean) @ V_k`` with an optional frozen whitening factor."""

    def __init__(
        self,
        mean,
        components,
        singular_values,
        feature="cls",
        eigenvalues=None,
        whitening_alpha=0.0,
        whitening_epsilon=1.0e-6,
    ):
        super().__init__()
        mean = torch.as_tensor(mean, dtype=torch.float32).flatten()
        components = torch.as_tensor(components, dtype=torch.float32)
        singular_values = torch.as_tensor(singular_values, dtype=torch.float32).flatten()

        if eigenvalues is None:
            eigenvalues = singular_values.pow(2)
        eigenvalues = torch.as_tensor(eigenvalues, dtype=torch.float32).flatten()

        self.register_buffer("mean", mean)
        self.register_buffer("components", components)
        self.register_buffer("singular_values", singular_values)
        self.register_buffer("eigenvalues", eigenvalues)
        self.k = int(components.shape[1])
        self.input_dim = int(mean.numel())
        self.feature = str(feature)
        self.whitening_alpha = 0.0
        self.whitening_epsilon = float(whitening_epsilon)
        self.register_buffer("whitening_scale", torch.ones(self.k))
        self.set_whitening(whitening_alpha)

    @classmethod
    def fit(
        cls,
        features,
        k=None,
        feature="cls",
        dtype=torch.float64,
        whitening_alpha=0.0,
        whitening_epsilon=1.0e-6,
    ):
        """Fit ``(mean, V_k)`` on teacher features via SVD (float64 by default)."""
        data = torch.as_tensor(features, dtype=dtype)
        data = data.reshape(-1, data.shape[-1])
        n_samples, n_features = data.shape
        if n_samples < 2:
            raise ValueError("PCA needs at least two feature samples.")
        k = n_features if k is None else int(k)
        if k <= 0 or k > n_features:
            raise ValueError(
                f"PCA component count must be in [1, {n_features}], got {k}."
            )

        mean = data.mean(dim=0)
        # torch.linalg.svd returns Vh = V^T, so V_k = Vh[:k].T.
        _, singular_values, vh = torch.linalg.svd(data - mean, full_matrices=False)
        components = vh[:k].T.contiguous()

        # SVD component signs are arbitrary; make each column's largest
        # magnitude entry positive so the fit is reproducible.
        if components.numel() > 0:
            index = components.abs().argmax(dim=0)
            columns = torch.arange(components.shape[1], device=components.device)
            signs = torch.sign(components[index, columns])
            signs = torch.where(signs == 0, torch.ones_like(signs), signs)
            components = components * signs

        pca = cls(
            mean.float(),
            components.float(),
            singular_values[:k].float(),
            feature=feature,
            eigenvalues=(singular_values[:k].pow(2) / max(n_samples - 1, 1)).float(),
            whitening_alpha=whitening_alpha,
            whitening_epsilon=whitening_epsilon,
        )
        total = singular_values.pow(2).sum()
        pca.explained_variance_ratio = (
            (singular_values[:k].pow(2) / total).float()
            if total > 0
            else torch.zeros(pca.k)
        )
        return pca

    @torch.no_grad()
    def set_whitening(self, alpha, epsilon=None):
        """Set the frozen ``(lambda_i + eps)^(-alpha / 2)`` scaling."""
        alpha = float(alpha)
        epsilon = self.whitening_epsilon if epsilon is None else float(epsilon)
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"whitening_alpha must be in [0, 1], got {alpha}.")
        if not epsilon > 0:
            raise ValueError(f"whitening_epsilon must be positive, got {epsilon}.")
        self.whitening_alpha = alpha
        self.whitening_epsilon = epsilon

        # clamp_min keeps the denominator positive if round-off made an
        # eigenvalue slightly negative; the epsilon floor is already > 0.
        variance = (self.eigenvalues + self.whitening_epsilon).clamp_min(
            self.whitening_epsilon
        )
        self.whitening_scale.copy_(variance.pow(-0.5 * self.whitening_alpha))

    def forward(self, features):
        """Project ``[..., C]`` features to ``[..., k]`` (float32 math)."""
        projected = (features.float() - self.mean.to(features.device)) @ self.components.to(
            features.device
        )
        if self.whitening_alpha > 0.0:
            projected = projected * self.whitening_scale.to(projected.device)
        return projected

    def save(self, path):
        """Save the transform buffers and metadata to ``path``."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "mean": self.mean.detach().cpu(),
                "components": self.components.detach().cpu(),
                "singular_values": self.singular_values.detach().cpu(),
                "eigenvalues": self.eigenvalues.detach().cpu(),
                "whitening_alpha": float(self.whitening_alpha),
                "whitening_epsilon": float(self.whitening_epsilon),
                "k": int(self.k),
                "input_dim": int(self.input_dim),
                "feature": self.feature,
                "explained_variance_ratio": getattr(
                    self, "explained_variance_ratio", None
                ),
            },
            path,
        )
        return path

    @classmethod
    def load(cls, path):
        """Load a transform written by :meth:`save`."""
        payload = torch.load(path, map_location="cpu", weights_only=False)
        pca = cls(
            payload["mean"],
            payload["components"],
            payload["singular_values"],
            feature=str(payload.get("feature", "cls")),
            eigenvalues=payload.get("eigenvalues"),
            whitening_alpha=float(payload.get("whitening_alpha", 0.0)),
            whitening_epsilon=float(payload.get("whitening_epsilon", 1.0e-6)),
        )
        ratio = payload.get("explained_variance_ratio")
        if ratio is not None:
            pca.explained_variance_ratio = torch.as_tensor(ratio, dtype=torch.float32)
        return pca


def collect_cls_features(teacher, loader, device=None):
    """Stack the frozen teacher's CLS embeddings for every batch in ``loader``."""
    features = []
    with torch.no_grad():
        for batch in loader:
            images = batch[0] if isinstance(batch, (list, tuple)) else batch
            if device is not None:
                images = images.to(device)
            cls, _ = teacher(images)
            features.append(cls.float().cpu())
    return torch.cat(features, dim=0)
