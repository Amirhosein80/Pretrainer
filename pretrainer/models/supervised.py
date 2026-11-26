"""Stage-2 supervised classification on the distilled student."""

from __future__ import annotations

import re

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.v2 as v2

from pretrainer.models.base import CompiledLightningModule


class SupervisedModule(CompiledLightningModule):
    """Finetune the student end-to-end or probe it with a frozen backbone.

    ``mode="finetune"`` trains the head and backbone with discriminative
    learning rates; ``mode="probe"`` freezes the backbone and trains the head
    only. Head, MixUp, loss and logging are shared.
    """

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

    def _shared_step(self, batch):
        x, y = batch
        y_target = y
        if self.training and self.mixup is not None:
            x, y_target = self.mixup(x, y)
        logits = self(x)
        loss = F.cross_entropy(logits, y_target, label_smoothing=self.label_smoothing)
        accuracy = (logits.argmax(-1) == y).float().mean()
        return loss, accuracy

    def training_step(self, batch, batch_idx):
        loss, accuracy = self._shared_step(batch)
        self.log("train_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("train_acc", accuracy, on_step=False, on_epoch=True)
        return loss

    def validation_step(self, batch, batch_idx):
        loss, accuracy = self._shared_step(batch)
        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val_acc", accuracy, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def test_step(self, batch, batch_idx):
        loss, accuracy = self._shared_step(batch)
        self.log("test_loss", loss, on_step=False, on_epoch=True)
        self.log("test_acc", accuracy, on_step=False, on_epoch=True)
        return loss

    # --------------------------------------------------------------- optimizer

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
