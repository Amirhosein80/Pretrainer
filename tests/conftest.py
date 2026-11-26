"""Shared pytest fixtures."""

from pathlib import Path

import pytest
from PIL import Image


@pytest.fixture
def make_image_folder():
    """Return a helper that writes a class-per-folder image dataset."""

    def _make(
        root: Path,
        *,
        num_classes: int = 3,
        images_per_class: int = 4,
        size: int = 64,
    ) -> Path:
        for class_index in range(num_classes):
            folder = root / f"class_{class_index}"
            folder.mkdir(parents=True, exist_ok=True)
            for image_index in range(images_per_class):
                # Noise images give the random crops something to work with.
                image = Image.effect_noise((size, size), 64).convert("RGB")
                image.save(folder / f"{image_index}.png")
        return root

    return _make
