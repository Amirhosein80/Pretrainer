"""CSPDarknet-small student used for relational patch-level distillation."""

from __future__ import annotations

import timm
import torch
import torch.nn as nn

__all__ = ["Student", "DEFAULT_STUDENT_MODEL"]

DEFAULT_STUDENT_MODEL = "cs3darknet_s"


class Student(nn.Module):
    """CSPDarknet-s feature extractor returning pooled and token embeddings.

    ``cs3darknet_s`` is the report's small CSPDarknet backbone (~2.8M params).
    BatchNorm layers are kept as-is.

    The last stage (stride 32, 512 channels) is pooled into the image embedding
    and the penultimate stage (stride 16, 256 channels) yields the patch tokens:
    14x14 = 196 tokens at 224px, matching the ConvNeXt DINOv3 teacher's
    stride-16 stage grid without any interpolation.
    """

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
        """Return the ``student.*`` weights (without compile/DDP prefixes) from stage 1."""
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
