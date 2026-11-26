"""Model architectures and Lightning modules for relational distillation."""

from __future__ import annotations

import math
import re

import timm
import torch
import torch._dynamo
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.v2 as v2
from huggingface_hub import hf_hub_download
from pytorch_lightning import LightningModule
from timm.models import load_checkpoint
from torch.nn.modules.module import _IncompatibleKeys
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

from pretrainer.models.losses import DistillLoss
from pretrainer.models.pca import PCATransform, collect_cls_features
from pretrainer.utils.run import get_logger

__all__ = [
    "CompiledLightningModule",
    "Student",
    "DINOv3FeatureExtractor",
    "KDPretrainModule",
    "SupervisedModule",
    "DEFAULT_STUDENT_MODEL",
    "DEFAULT_TEACHER_MODEL",
]

logger = get_logger(__name__)

DEFAULT_STUDENT_MODEL = "cs3darknet_s"
DEFAULT_TEACHER_MODEL = "convnext_tiny.dinov3_lvd1689m"
_TEACHER_SUFFIX = ".dinov3_lvd1689m"
_PATCH_STAGE = 2  # stride 16, 384 channels for ConvNeXt-Tiny


# --------------------------------------------------------------------- base


class CompiledLightningModule(LightningModule):
    """LightningModule with eager metric logging and epoch-level accumulators."""

    def __init__(self):
        super().__init__()
        self._metric_sums = {}
        self._metric_counts = {}

    @torch._dynamo.disable
    def log(self, name, value, *args, **kwargs):
        return super().log(name, value, *args, **kwargs)

    def _reset_metrics(self):
        self._metric_sums = {}
        self._metric_counts = {}

    def _reset_prefix(self, prefix):
        for name in list(self._metric_sums):
            if name.startswith(prefix):
                del self._metric_sums[name]
                del self._metric_counts[name]

    def _accumulate(self, name, value, batch_size):
        number = float(value.detach().cpu()) if torch.is_tensor(value) else float(value)
        self._metric_sums[name] = self._metric_sums.get(name, 0.0) + number * batch_size
        self._metric_counts[name] = self._metric_counts.get(name, 0) + batch_size

    def _log_epoch_metrics(self):
        for name, total in self._metric_sums.items():
            self.log(
                name,
                total / max(self._metric_counts[name], 1),
                on_step=False,
                on_epoch=True,
            )
        optimizer = self.optimizers()
        if optimizer is not None:
            self.log(
                "learning_rate",
                optimizer.param_groups[0]["lr"],
                on_step=False,
                on_epoch=True,
            )

    def _optimizer_and_scheduler(self, param_groups, base_lr, eta_min):
        """AdamW with optional step-based linear warmup followed by cosine decay."""
        groups = [group for group in param_groups if group["params"]]
        optimizer = AdamW(groups, lr=base_lr)

        max_epochs = int(self.max_epochs)
        warmup_epochs = int(self.warmup_epochs)

        trainer = getattr(self, "_trainer", None)
        total_steps = int(getattr(trainer, "estimated_stepping_batches", 0) or 0)
        if total_steps <= 0:
            datamodule = getattr(trainer, "datamodule", None)
            steps_per_epoch = (
                max(1, len(datamodule.train_dataloader())) if datamodule else 1
            )
            total_steps = max(1, steps_per_epoch * max_epochs)

        warmup_steps = max(
            0, min(total_steps, round(total_steps * warmup_epochs / max_epochs))
        )
        if warmup_steps == 0:
            scheduler = CosineAnnealingLR(
                optimizer, T_max=max(1, total_steps), eta_min=eta_min
            )
        else:
            warmup = LinearLR(
                optimizer,
                start_factor=0.01,
                end_factor=1.0,
                total_iters=warmup_steps,
            )
            cosine = CosineAnnealingLR(
                optimizer, T_max=max(1, total_steps - warmup_steps), eta_min=eta_min
            )
            scheduler = SequentialLR(
                optimizer, schedulers=[warmup, cosine], milestones=[warmup_steps]
            )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }


# ------------------------------------------------------------------- student


class Student(nn.Module):
    """CSPDarknet-small feature extractor returning pooled and token embeddings."""

    def __init__(self) -> None:
        super().__init__()
        self.model = timm.create_model(
            DEFAULT_STUDENT_MODEL,
            pretrained=False,
            num_classes=0,
            features_only=True,
        )
        self.avg = nn.AdaptiveAvgPool2d(1)
        self.last_feature_dim = self.model.feature_info.channels()[-1]
        self.token_dim = self.model.feature_info.channels()[-2]

    def forward(self, input: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(cls_token [B, 512], tokens [B, 196, 256])`` at 224px."""
        feats = self.model(input)
        cls_token = self.avg(feats[-1]).squeeze(-1).squeeze(-1)
        tokens = feats[-2].flatten(2).permute(0, 2, 1)
        return cls_token, tokens

    @staticmethod
    def load_stage1_state(path):
        """Return the ``student.*`` weights (without compile/DDP prefixes)."""
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        state_dict = checkpoint.get("state_dict", checkpoint)

        out = {}
        for key, value in state_dict.items():
            if key.startswith("student."):
                name = key.removeprefix("student.")
                for prefix in ("_orig_mod.", "module."):
                    name = name.removeprefix(prefix)
                out[name] = value
        if not out:
            raise RuntimeError(f"No 'student.*' keys found in {path}.")
        return out


# ------------------------------------------------------------------- teacher


class DINOv3FeatureExtractor(nn.Module):
    """Frozen ConvNeXt-Tiny DINOv3 teacher returning CLS and patch embeddings."""

    def __init__(self, model_name=DEFAULT_TEACHER_MODEL, device="cpu"):
        super().__init__()
        self.device = device
        model_name = str(model_name)
        base_name = model_name.removesuffix(_TEACHER_SUFFIX)
        repo_id = (
            f"timm/{model_name}"
            if model_name != base_name
            else f"timm/{base_name}{_TEACHER_SUFFIX}"
        )
        model = timm.create_model(base_name, pretrained=False, num_classes=0)
        checkpoint_path = hf_hub_download(repo_id=repo_id, filename="model.safetensors")
        load_checkpoint(model, checkpoint_path, device="cpu", strict=True)
        self.model = model
        self.model.to(device).eval()
        self.model.requires_grad_(False)
        self.num_features = int(self.model.num_features)
        self.patch_channels = int(self.model.feature_info[_PATCH_STAGE]["num_chs"])

    @torch.inference_mode()
    def forward(self, images):
        self.device = next(self.model.parameters()).device
        images = images.to(self.device)

        final, intermediates = self.model.forward_intermediates(
            images,
            indices=(_PATCH_STAGE, 3),
            output_fmt="NCHW",
            intermediates_only=False,
        )
        cls_tokens = self.model.head.norm(F.adaptive_avg_pool2d(final, 1)).flatten(1)
        patch_tokens = intermediates[0].flatten(2).transpose(1, 2)
        return cls_tokens, patch_tokens


# --------------------------------------------------------------- distillation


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
        self.pca = None
        self.w_feature = 0.0

    def on_fit_start(self):
        """Refit the teacher PCA from the datamodule and freeze it."""
        pca_config = self.hparams.get("pca")
        if pca_config is None or not pca_config.get("enabled", True):
            return

        config = dict(pca_config)
        k = int(config.get("k") or self.student.last_feature_dim)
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
        self.teacher.requires_grad_(False)
        pca.eval().requires_grad_(False)
        self.pca = pca.to(self.device)
        self.w_feature = float(config.get("w_feature", 1.0))
        if not math.isfinite(self.w_feature) or self.w_feature < 0:
            raise ValueError(
                f"pca.w_feature must be finite and non-negative, got {self.w_feature}."
            )
        self.loss_fn.feature_mode = config.get("loss", "smooth_l1+cosine")
        self.loss_fn.feature_alpha = float(config.get("alpha", 0.5))

        path = config.get("path") or "pca.pt"
        pca.save(path)
        ratio = getattr(pca, "explained_variance_ratio", None)
        explained = float(ratio.sum()) if ratio is not None else float("nan")
        logger.info(
            "Fit PCA on %d teacher CLS features: %d -> %d dims "
            "(explained variance %.4f), loss=%s, alpha=%.2f, w_feature=%.3f",
            features.shape[0],
            pca.input_dim,
            pca.k,
            explained,
            self.loss_fn.feature_mode,
            self.loss_fn.feature_alpha,
            self.w_feature,
        )

    def train(self, mode=True):
        """Keep the frozen teacher and PCA transform in eval mode."""
        super().train(mode)
        self.teacher.eval()
        if self.pca is not None:
            self.pca.eval()
        return self

    @torch.no_grad()
    def _encode_target(self, x):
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

    @staticmethod
    def _clean_key(key):
        key = key.replace("._orig_mod.", ".")
        for prefix in ("_orig_mod.", "module."):
            key = key.removeprefix(prefix)
        return key

    @classmethod
    def _clean_state_keys(cls, state_dict):
        return {cls._clean_key(key): value for key, value in state_dict.items()}

    def load_checkpoint(self, checkpoint_path):
        """Load a KD checkpoint with strict student-loading semantics."""
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        state_dict = checkpoint.get("state_dict", checkpoint)
        return self.load_state_dict(state_dict)

    def on_save_checkpoint(self, checkpoint):
        """Drop frozen teacher weights; they are rebuilt from pretrained weights."""
        state_dict = checkpoint.get("state_dict", {})
        for key in list(state_dict):
            if self._clean_key(key).startswith("teacher."):
                del state_dict[key]

    def load_state_dict(self, state_dict, strict=True, **kwargs):
        """Load student weights; strictness applies only to student parameters."""
        cleaned = self._clean_state_keys(state_dict)
        student_state = {
            key: value for key, value in cleaned.items() if not key.startswith("teacher.")
        }
        expected = {
            key: value
            for key, value in self.state_dict().items()
            if not key.startswith("teacher.")
        }
        missing = sorted(set(expected) - set(student_state))
        unexpected = sorted(set(student_state) - set(expected))
        if strict and (missing or unexpected):
            raise RuntimeError(
                f"Missing student keys: {missing}\nUnexpected student keys: {unexpected}"
            )

        result = super().load_state_dict(student_state, strict=False, **kwargs)
        missing = [key for key in result.missing_keys if not key.startswith("teacher.")]
        unexpected = [
            key for key in result.unexpected_keys if not key.startswith("teacher.")
        ]
        return _IncompatibleKeys(missing, unexpected)

    def on_train_epoch_start(self):
        self._reset_metrics()

    def on_validation_epoch_start(self):
        if not self.trainer.sanity_checking:
            self._reset_prefix("val_")

    def on_validation_epoch_end(self):
        if not self.trainer.sanity_checking:
            self._log_epoch_metrics()

    def _shared_step(self, batch, stage):
        x = batch[0]
        teacher_cls, teacher_patch = self._encode_target(x)
        student_cls, student_patch = self.student(x)
        loss, parts = self._step_loss(student_cls, student_patch, teacher_cls, teacher_patch)
        trainer = getattr(self, "_trainer", None)
        if trainer is not None and trainer.sanity_checking:
            return loss

        size = x.shape[0]
        self._accumulate(f"{stage}_loss", loss, size)
        for name, value in parts.items():
            self._accumulate(f"{stage}_{name}_loss", value, size)
        return loss

    def training_step(self, batch, batch_idx):
        return self._shared_step(batch, "train")

    def validation_step(self, batch, batch_idx):
        return self._shared_step(batch, "val")

    def test_step(self, batch, batch_idx):
        return self._shared_step(batch, "test")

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


# ---------------------------------------------------------------- supervised


class SupervisedModule(CompiledLightningModule):
    """Finetune the student end-to-end or probe it with a frozen backbone."""

    def __init__(self, student, num_classes, cfg, mode="finetune"):
        super().__init__()
        self.save_hyperparameters(ignore=["student"])

        self.student = student
        self.mode = mode
        self.num_classes = int(num_classes)
        self.backbone_dim = student.last_feature_dim
        self.head = nn.Sequential(
            nn.LayerNorm(self.backbone_dim),
            nn.Linear(self.backbone_dim, num_classes),
        )

        self.lr_head = float(cfg.get("lr_head", 1e-3))
        self.backbone_lr_mult = float(cfg.get("backbone_lr_mult", 0.1))
        self.max_epochs = int(cfg.get("max_epochs", 30))
        self.warmup_epochs = int(cfg.get("warmup_epochs", 2))
        self.weight_decay = float(cfg.get("weight_decay", 0.05))
        default_smoothing = 0.1 if mode == "finetune" else 0.0
        self.label_smoothing = float(cfg.get("label_smoothing", default_smoothing))
        self.dropout_p = float(cfg.get("dropout", 0.0))
        self.mixup_alpha = float(cfg.get("mixup_alpha", 0.0))
        self.mix_prob = float(cfg.get("mix_prob", 1.0))
        self.layer_decay = float(cfg.get("layer_decay", 1.0))
        self.freeze_backbone = mode == "probe" or bool(cfg.get("freeze_backbone", False))

        if self.mixup_alpha > 0 and self.mix_prob > 0:
            self.mixup = v2.RandomApply(
                [v2.MixUp(alpha=self.mixup_alpha, num_classes=self.num_classes)],
                p=self.mix_prob,
            )
        else:
            self.mixup = None
        if self.freeze_backbone:
            self.student.requires_grad_(False)
            self.student.eval()

    def train(self, mode=True):
        """Keep a frozen backbone in eval mode."""
        super().train(mode)
        if self.freeze_backbone:
            self.student.eval()
        return self

    def forward(self, x):
        """Pooled student embedding -> dropout -> classification head -> logits."""
        if self.freeze_backbone:
            with torch.no_grad():
                cls_token, tokens = self.student(x)
        else:
            cls_token, tokens = self.student(x)
        pooled = cls_token if cls_token.ndim == 2 else tokens.mean(1)
        if self.dropout_p > 0:
            pooled = F.dropout(pooled, p=self.dropout_p, training=self.training)
        return self.head(pooled)

    def on_train_epoch_start(self):
        self._reset_metrics()

    def on_validation_epoch_start(self):
        if not self.trainer.sanity_checking:
            self._reset_prefix("val_")

    def on_validation_epoch_end(self):
        if not self.trainer.sanity_checking:
            self._log_epoch_metrics()

    def _shared_step(self, batch):
        """Return loss and accuracy against the labels used by the loss."""
        x, y = batch
        y_target = y
        if self.training and self.mixup is not None:
            x, y_target = self.mixup(x, y)
        logits = self(x)
        loss = F.cross_entropy(logits, y_target, label_smoothing=self.label_smoothing)
        target_labels = y_target.argmax(-1) if y_target.ndim > 1 else y_target
        accuracy = (logits.argmax(-1) == target_labels).float().mean()
        return loss, accuracy

    def training_step(self, batch, batch_idx):
        loss, accuracy = self._shared_step(batch)
        trainer = getattr(self, "_trainer", None)
        if trainer is not None and trainer.sanity_checking:
            return loss
        metric = (
            "train_mixed_acc"
            if self.training and self.mixup is not None
            else "train_acc"
        )
        size = batch[0].shape[0]
        self._accumulate("train_loss", loss, size)
        self._accumulate(metric, accuracy, size)
        return loss

    def validation_step(self, batch, batch_idx):
        loss, accuracy = self._shared_step(batch)
        trainer = getattr(self, "_trainer", None)
        if trainer is not None and trainer.sanity_checking:
            return loss
        size = batch[0].shape[0]
        self._accumulate("val_loss", loss, size)
        self._accumulate("val_acc", accuracy, size)
        return loss

    def test_step(self, batch, batch_idx):
        loss, accuracy = self._shared_step(batch)
        self.log("test_loss", loss, on_step=False, on_epoch=True)
        self.log("test_acc", accuracy, on_step=False, on_epoch=True)
        return loss

    def _backbone_groups(self, backbone_params):
        """Split backbone params into decay/no-decay groups with layer-wise LRs."""
        layers = {}
        for name, parameter in backbone_params:
            rest = name.split("student.", 1)[-1]
            match = re.search(r"(?:layer|stage|stages|block|blocks)[._]?(\d+)", rest)
            stage = int(match.group(1)) if match else 0
            bucket = layers.setdefault(stage, {"decay": [], "no_decay": []})
            no_decay = parameter.ndim <= 1 or name.endswith(".bias")
            bucket["no_decay" if no_decay else "decay"].append(parameter)

        base_lr = self.lr_head * self.backbone_lr_mult
        if not layers or self.layer_decay == 1.0:
            return [
                {
                    "params": [p for b in layers.values() for p in b["decay"]],
                    "lr": base_lr,
                    "weight_decay": self.weight_decay,
                },
                {
                    "params": [p for b in layers.values() for p in b["no_decay"]],
                    "lr": base_lr,
                    "weight_decay": 0.0,
                },
            ]

        num_layers = max(layers) + 1
        groups = []
        for stage in sorted(layers):
            stage_lr = base_lr * self.layer_decay ** (num_layers - 1 - stage)
            if layers[stage]["decay"]:
                groups.append(
                    {
                        "params": layers[stage]["decay"],
                        "lr": stage_lr,
                        "weight_decay": self.weight_decay,
                    }
                )
            if layers[stage]["no_decay"]:
                groups.append(
                    {
                        "params": layers[stage]["no_decay"],
                        "lr": stage_lr,
                        "weight_decay": 0.0,
                    }
                )
        return groups

    def configure_optimizers(self):
        head_decay, head_no_decay = [], []
        backbone_params = []
        for name, parameter in self.named_parameters():
            if not parameter.requires_grad:
                continue
            if name.startswith("student."):
                backbone_params.append((name, parameter))
            elif parameter.ndim <= 1 or name.endswith(".bias"):
                head_no_decay.append(parameter)
            else:
                head_decay.append(parameter)

        groups = [
            {"params": head_decay, "lr": self.lr_head, "weight_decay": self.weight_decay},
            {"params": head_no_decay, "lr": self.lr_head, "weight_decay": 0.0},
            *self._backbone_groups(backbone_params),
        ]
        return self._optimizer_and_scheduler(
            groups, self.lr_head, self.lr_head * 0.01
        )
