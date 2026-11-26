"""Frozen ConvNeXt DINOv3 teacher.

timm does not register the DINOv3 ConvNeXt weights, so they are loaded from
timm's public Hub repo into the regular ``convnext_tiny`` architecture. The
pooled and normalized last stage is the image embedding; the stride-16 stage
provides the patch tokens (196 at 224px) that match the student's grid.
"""

from __future__ import annotations

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from timm.models import load_checkpoint


DEFAULT_TEACHER_MODEL = "convnext_tiny.dinov3_lvd1689m"
_SUFFIX = ".dinov3_lvd1689m"
_PATCH_STAGE = 2  # stride 16, 384 channels for ConvNeXt-Tiny



class DINOv3FeatureExtractor(nn.Module):
    """Frozen teacher returning ``(cls [B, C], patches [B, N, D])``."""

    def __init__(self, model_name=DEFAULT_TEACHER_MODEL, device="cpu"):
        super().__init__()
        self.device = device
        model_name = str(model_name)
        base_name = model_name.removesuffix(_SUFFIX)
        repo_id = (
            f"timm/{model_name}"
            if model_name != base_name
            else f"timm/{base_name}{_SUFFIX}"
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
        # Keep the stored device in sync with Lightning's device placement.
        self.device = next(self.model.parameters()).device
        images = images.to(self.device)

        final, intermediates = self.model.forward_intermediates(
            images,
            indices=(_PATCH_STAGE, 3),
            output_fmt="NCHW",
            intermediates_only=False,
        )
        # DINOv3 ConvNeXt pools the final feature map, then applies its LayerNorm.
        cls_tokens = self.model.head.norm(F.adaptive_avg_pool2d(final, 1)).flatten(1)
        patch_tokens = intermediates[0].flatten(2).transpose(1, 2)
        return cls_tokens, patch_tokens
