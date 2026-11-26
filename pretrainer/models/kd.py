"""Label-free relational distillation of a frozen DINOv3 teacher into a student.

The objective is ``w_gram * L_gram + w_rkd_d * L_RKD-D + w_rkd_a * L_RKD-A``,
optionally plus a PCA feature loss on the teacher CLS embedding. The teacher is
always frozen and stripped from checkpoints.
"""

from __future__ import annotations

import torch

from pretrainer.models.base import CompiledLightningModule
from pretrainer.models.losses import DistillLoss
from pretrainer.models.pca import PCATransform, collect_cls_features
from pretrainer.models.student import Student
from pretrainer.models.teacher import DEFAULT_TEACHER_MODEL, DINOv3FeatureExtractor
from pretrainer.utils.run import get_logger

logger = get_logger(__name__)


class KDPretrainModule(CompiledLightningModule):
    """Frozen DINOv3 teacher -> CSPDarknet-small student relational distillation."""

    def __init__(
        self,
        lr=1e-3,
        weight_decay=0.05,
        warmup_epochs=10,
        max_epochs=100,
        w_gram=1.0,
        w_rkd_d=1.0,
        w_rkd_a=1.0,
        gram_mode="cosine",
        max_triplets=None,
        teacher_model_id=DEFAULT_TEACHER_MODEL,
        teacher_device="cpu",
        teacher=None,
        student=None,
        pca=None,
    ):
        super().__init__()
        self.save_hyperparameters(ignore=["teacher", "student"])

        self.lr = lr
        self.weight_decay = float(weight_decay)
        self.warmup_epochs = int(warmup_epochs)
        self.max_epochs = int(max_epochs)

        self.teacher = (
            teacher
            if teacher is not None
            else DINOv3FeatureExtractor(model_name=teacher_model_id, device=teacher_device)
        )
        self.student = student if student is not None else Student()
        self.teacher.eval()
        self.teacher.requires_grad_(False)
        self.student.train()

        self.loss_fn = DistillLoss(
            w_gram=w_gram,
            w_rkd_d=w_rkd_d,
            w_rkd_a=w_rkd_a,
            gram_mode=gram_mode,
            max_triplets=max_triplets,
        )

        # Installed by ``on_fit_start``; inactive until then.
        self.pca = None
        self.w_feature = 0.0

    # ------------------------------------------------------------- pca setup

    def on_fit_start(self):
        """Refit the teacher PCA from the datamodule and freeze it."""
        pca_config = self.hparams.get("pca")
        if pca_config is None or not pca_config.get("enabled", True):
            return

        config = dict(pca_config)
        student_dim = self.student.last_feature_dim
        k = int(config.get("k") or student_dim)

        datamodule = self.trainer.datamodule
        if str(config.get("fit_split", "bank")) == "bank" and hasattr(
            datamodule, "bank_dataloader"
        ):
            loader = datamodule.bank_dataloader()
        else:
            loader = datamodule.train_dataloader()

        features = collect_cls_features(self.teacher, loader, device=str(self.device))
        pca = PCATransform.fit(
            features,
            k=k,
            feature=config.get("feature", "cls"),
            whitening_alpha=float(config.get("whitening_alpha", 0.0)),
            whitening_epsilon=float(config.get("whitening_epsilon", 1.0e-6)),
        )

        # Teacher and PCA basis are frozen; only the student trains.
        self.teacher.requires_grad_(False)
        pca.eval().requires_grad_(False)
        self.pca = pca.to(self.device)
        self.w_feature = float(config.get("w_feature", 1.0))
        self.loss_fn.feature_mode = config.get("loss", "smooth_l1+cosine")
        self.loss_fn.feature_alpha = float(config.get("alpha", 0.5))

        path = config.get("path") or "pca.pt"
        pca.save(path)
        ratio = getattr(pca, "explained_variance_ratio", None)
        explained = float(ratio.sum()) if ratio is not None else float("nan")
        logger.info(
            "Fit PCA on %d teacher CLS features: %d -> %d dims "
            "(explained variance %.4f), loss=%s, alpha=%.2f, w_feature=%.3f, "
            "whitening_alpha=%.2f; saved to %s",
            features.shape[0],
            pca.input_dim,
            pca.k,
            explained,
            self.loss_fn.feature_mode,
            self.loss_fn.feature_alpha,
            self.w_feature,
            pca.whitening_alpha,
            path,
        )

    # ------------------------------------------------------------------ forward

    def train(self, mode=True):
        """Keep the frozen teacher and PCA transform in eval mode."""
        super().train(mode)
        self.teacher.eval()
        if self.pca is not None:
            self.pca.eval()
        return self

    @torch.no_grad()
    def _encode_target(self, x):
        """Frozen teacher -> ``(cls_token, patch_tokens)``, detached via clone."""
        cls_t, patch_t = self.teacher(x)
        return cls_t.clone(), patch_t.clone()

    def forward(self, x):
        """Return ``((student_cls, student_patch), (teacher_cls, teacher_patch))``."""
        return self.student(x), self._encode_target(x)

    def _step_loss(self, student_cls, student_patch, teacher_cls, teacher_patch):
        parts, total = self.loss_fn(student_cls, student_patch, teacher_cls, teacher_patch)

        if self.pca is not None:
            components, feature_loss = self.loss_fn.feature_loss(
                student_cls,
                self.pca(teacher_cls),
            )
            for name, value in components.items():
                parts[f"feat_{name}"] = value
            parts["feature"] = self.w_feature * feature_loss
            total = total + parts["feature"]
        return total, parts

    # ------------------------------------------------------------------ hooks

    @torch.no_grad()
    def load_checkpoint(self, checkpoint_path):
        """Load a KD checkpoint into this module (handles compile/DDP prefixes)."""
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        state_dict = checkpoint.get("state_dict", checkpoint)

        cleaned = {}
        for key, value in state_dict.items():
            key = key.replace("._orig_mod.", ".")
            for prefix in ("_orig_mod.", "module."):
                key = key.removeprefix(prefix)
            cleaned[key] = value

        self.load_state_dict(cleaned)

    def on_save_checkpoint(self, checkpoint):
        """Drop the frozen teacher weights; they are rebuilt from pretrained."""
        state_dict = checkpoint.get("state_dict", {})
        for key in list(state_dict):
            stripped = key
            for prefix in ("_orig_mod.", "module."):
                stripped = stripped.removeprefix(prefix)
            if stripped.startswith("teacher."):
                del state_dict[key]

    def load_state_dict(self, state_dict, strict=True, **kwargs):
        """Load student weights; teacher weights are rebuilt, not stored."""
        return super().load_state_dict(state_dict, strict=False, **kwargs)

    # ------------------------------------------------------------------- steps

    def _shared_step(self, batch, stage):
        x = batch[0]
        teacher_cls, teacher_patch = self._encode_target(x)
        student_cls, student_patch = self.student(x)
        loss, parts = self._step_loss(student_cls, student_patch, teacher_cls, teacher_patch)
        self.log(f"{stage}_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        for name, value in parts.items():
            self.log(f"{stage}/{name}_loss", value, on_step=False, on_epoch=True)
        return loss

    def training_step(self, batch, batch_idx):
        return self._shared_step(batch, "train")

    def validation_step(self, batch, batch_idx):
        return self._shared_step(batch, "val")

    def test_step(self, batch, batch_idx):
        return self._shared_step(batch, "test")

    # --------------------------------------------------------------- optimizer

    def configure_optimizers(self):
        decay, no_decay = [], []
        for name, parameter in self.named_parameters():
            if not parameter.requires_grad or name.startswith("teacher."):
                continue
            if parameter.ndim <= 1 or name.endswith(".bias"):
                no_decay.append(parameter)
            else:
                decay.append(parameter)

        groups = [
            {"params": decay, "weight_decay": self.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]
        return self._optimizer_and_scheduler(groups, self.lr, self.lr * 0.01)
