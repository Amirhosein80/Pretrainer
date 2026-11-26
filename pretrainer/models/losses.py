"""Gram-matrix, RKD and PCA feature-distillation losses."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

_EPS = 1e-6
_GRAM_MODES = {"cosine", "smooth_l1"}
_FEATURE_MODES = {"smooth_l1", "cosine", "smooth_l1+cosine"}


def _check_weight(value, name):
    """Return a finite, non-negative loss weight."""
    weight = float(value)
    if not math.isfinite(weight) or weight < 0:
        raise ValueError(f"{name} must be finite and non-negative, got {value}.")
    return weight


def gram_loss(student_tokens, teacher_tokens, mode="cosine"):
    """Compare patch-token Gram matrices ``G = normalize(x) @ normalize(x).T``."""
    s = F.normalize(student_tokens.float(), dim=-1)
    t = F.normalize(teacher_tokens.float().to(s.device), dim=-1, eps=_EPS)
    flat_s = (s @ s.transpose(1, 2)).flatten(1)
    flat_t = (t @ t.transpose(1, 2)).flatten(1)

    if mode == "smooth_l1":
        return F.smooth_l1_loss(
            F.normalize(flat_s, dim=1), F.normalize(flat_t, dim=1), beta=1.0
        )
    return 1.0 - F.cosine_similarity(flat_s, flat_t, dim=1).mean()


class DistillLoss(nn.Module):
    """Weighted sum of Gram, RKD-D, RKD-A and optional PCA feature losses."""

    def __init__(
        self,
        w_gram=1.0,
        w_rkd_d=1.0,
        w_rkd_a=1.0,
        gram_mode="cosine",
        max_triplets=None,
        feature_mode="smooth_l1+cosine",
        feature_alpha=0.5,
    ):
        super().__init__()
        self.w_gram = _check_weight(w_gram, "w_gram")
        self.w_rkd_d = _check_weight(w_rkd_d, "w_rkd_d")
        self.w_rkd_a = _check_weight(w_rkd_a, "w_rkd_a")
        if gram_mode not in _GRAM_MODES:
            raise ValueError(f"Unknown gram_mode {gram_mode!r}; use {sorted(_GRAM_MODES)}.")
        if feature_mode not in _FEATURE_MODES:
            raise ValueError(
                f"Unknown feature_mode {feature_mode!r}; use {sorted(_FEATURE_MODES)}."
            )
        self.gram_mode = gram_mode
        self.max_triplets = None if max_triplets is None else int(max_triplets)
        if self.max_triplets is not None and self.max_triplets <= 0:
            raise ValueError(f"max_triplets must be positive, got {max_triplets}.")
        self.feature_mode = feature_mode
        self.feature_alpha = float(feature_alpha)
        if not 0.0 <= self.feature_alpha <= 1.0:
            raise ValueError(
                f"feature_alpha must be in [0, 1], got {self.feature_alpha}."
            )

    def _rkd_distance(self, student_cls, teacher_cls):
        """Distance-wise RKD: Huber on pairwise distances, each scaled by its mean."""
        s = student_cls.float().reshape(student_cls.shape[0], -1)
        t = teacher_cls.float().reshape(teacher_cls.shape[0], -1).to(s.device)
        dist_s = torch.cdist(s, s)
        dist_t = torch.cdist(t, t)

        off_diagonal = ~torch.eye(s.shape[0], dtype=torch.bool, device=s.device)
        mu_s = dist_s[off_diagonal].mean().clamp_min(_EPS)
        mu_t = dist_t[off_diagonal].mean().clamp_min(_EPS)
        loss = F.huber_loss(dist_t / mu_t, dist_s / mu_s, reduction="none", delta=1.0)
        return loss[off_diagonal].mean()

    def _pairwise_angles(self, x):
        """Cosine of the angle at ``j`` for every triplet ``(i, j, k)``."""
        diff = x[:, None, :] - x[None, :, :]
        unit = F.normalize(diff, dim=-1, eps=_EPS)
        return torch.einsum("ijd,kjd->ijk", unit, unit)

    def _rkd_angle(self, student_cls, teacher_cls):
        """Angle-wise RKD: Huber on all triplet cosines (optionally subsampled)."""
        s = student_cls.float().reshape(student_cls.shape[0], -1)
        t = teacher_cls.float().reshape(teacher_cls.shape[0], -1).to(s.device)

        angle_s = self._pairwise_angles(s).reshape(-1)
        angle_t = self._pairwise_angles(t).reshape(-1)
        if (
            self.max_triplets is not None
            and 0 < self.max_triplets < angle_s.numel()
        ):
            chosen = torch.randperm(angle_s.numel(), device=s.device)[
                : self.max_triplets
            ]
            angle_s, angle_t = angle_s[chosen], angle_t[chosen]
        return F.huber_loss(angle_t, angle_s, reduction="mean", delta=1.0)

    def feature_loss(self, student_features, teacher_features):
        """Regress student embeddings onto PCA-projected teacher embeddings.

        Returns ``(parts, loss)`` with the detached SmoothL1 and cosine components.
        """
        s = student_features.float().reshape(student_features.shape[0], -1)
        t = teacher_features.float().reshape(teacher_features.shape[0], -1).to(s.device)

        smooth_l1 = F.smooth_l1_loss(s, t, beta=1.0)
        cosine = 1.0 - F.cosine_similarity(s, t, dim=-1, eps=_EPS).mean()

        if self.feature_mode == "smooth_l1":
            loss = smooth_l1
        elif self.feature_mode == "cosine":
            loss = cosine
        else:
            loss = self.feature_alpha * smooth_l1 + (1.0 - self.feature_alpha) * cosine

        parts = {"smooth_l1": smooth_l1.detach(), "cosine": cosine.detach()}
        return parts, loss

    def forward(self, student_cls, student_patch, teacher_cls, teacher_patch):
        parts = {}
        if self.w_gram > 0:
            parts["gram"] = self.w_gram * gram_loss(
                student_patch, teacher_patch, self.gram_mode
            )

        # RKD needs at least a pair / a triplet; tiny batches skip those terms.
        batch = student_cls.shape[0]
        if self.w_rkd_d > 0 and batch >= 2:
            parts["rkd_d"] = self.w_rkd_d * self._rkd_distance(student_cls, teacher_cls)
        if self.w_rkd_a > 0 and batch >= 3:
            parts["rkd_a"] = self.w_rkd_a * self._rkd_angle(student_cls, teacher_cls)
        if not parts:
            return parts, student_cls.new_zeros((), dtype=student_cls.dtype)
        return parts, sum(parts.values())
