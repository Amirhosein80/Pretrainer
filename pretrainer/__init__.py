"""Relational knowledge distillation with PyTorch Lightning.

The package implements patch-token Gram, RKD and PCA-feature distillation from
a frozen ConvNeXt-Tiny DINOv3 teacher into a CSPDarknet-small student. See
:mod:`pretrainer.models.models` for the Lightning modules and
:mod:`pretrainer.engine.training` for the training entry point.
"""

__version__ = "3.0.2"
