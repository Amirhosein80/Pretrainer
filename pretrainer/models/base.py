"""Shared LightningModule base and optimizer/scheduler builder."""

from __future__ import annotations

import torch._dynamo
from pytorch_lightning import LightningModule
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

__all__ = ["CompiledLightningModule"]


class CompiledLightningModule(LightningModule):
    """LightningModule whose metric logging stays outside the compiled graph.

    ``self.log()`` specializes on metric names, so compiling the whole module
    would recompile once per distinct name. Logging therefore runs eagerly.
    """

    @torch._dynamo.disable
    def log(self, name, value, *args, **kwargs):
        return super().log(name, value, *args, **kwargs)

    def _optimizer_and_scheduler(self, param_groups, base_lr, eta_min):
        """AdamW plus a step-based linear warmup and cosine decay.

        The step count is read from the attached trainer, falling back to one
        epoch of batches.
        """
        optimizer = AdamW(
            [group for group in param_groups if group["params"]], lr=base_lr
        )

        trainer = getattr(self, "_trainer", None)
        total_steps = int(getattr(trainer, "estimated_stepping_batches", 0) or 0)
        if total_steps <= 0:
            datamodule = getattr(trainer, "datamodule", None)
            steps_per_epoch = (
                max(1, len(datamodule.train_dataloader())) if datamodule else 1
            )
            total_steps = max(1, steps_per_epoch * self.max_epochs)

        warmup_steps = max(
            1, round(total_steps * self.warmup_epochs / max(1, self.max_epochs))
        )
        warmup = LinearLR(
            optimizer, start_factor=0.01, end_factor=1.0, total_iters=warmup_steps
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
