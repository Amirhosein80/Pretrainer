"""Transforms, split construction, and the data modules for every stage.

Data protocol (identical for pretrain, finetune, probe, evaluate and test):

- Validation and test are always the complete official splits -- never
  subsampled and never carved out of the training data.
  * DTD and Flowers102: validation is the official ``val`` split, test is the
    official ``test`` split (DTD keeps its ``partition`` option).
  * CUB-200-2011 and CIFAR-100 have no official validation split, so
    validation is the full official test split (identical indices to test).
    This is exposed as ``val_is_test = True`` and announced once at setup with
    a warning.
- Stage-1 pretraining (KD) trains on the full official train split: no
  subsampling and nothing removed for validation. Checkpoint selection and
  early stopping monitor ``val_loss`` on the validation split above.
- PCA fitting and the kNN / linear-probe feature bank (``bank_dataloader``)
  use the full official train split with the deterministic eval transform;
  validation and test images are never in the bank.
- Stage 2 (finetune / probe) is few-shot when ``finetune_per_class`` is a
  positive integer: the labeled training set is a reproducible stratified
  subset of the full official train split with ``finetune_per_class`` images
  per class, seeded by ``subset_seed`` (the draw uses ``subset_seed + 1``
  internally so it never collides with the other seeded operations). With
  ``finetune_per_class: null`` stage 2 trains on the full official train
  split. Stage-2 checkpoint selection uses the full
  validation split; the test split is only scored by ``pipeline/test.py``
  and the final reporting (or as validation when ``val_is_test``).

Every data module exposes ``train_dataset`` (full official train for
pretraining, the few-shot subset for ``stage="finetune"``),
``full_train_dataset``, ``val_dataset``, ``test_dataset``,
``bank_dataloader()``, ``num_classes``, ``val_is_test`` plus the index lists
``official_train_indices``, ``val_indices``, ``test_indices`` and
``few_shot_indices``.
"""

from __future__ import annotations

import random
from collections import Counter
from pathlib import Path

import pytorch_lightning as pl
import torch
import torchvision.transforms.v2 as v2
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import CIFAR100, DTD, Flowers102, ImageFolder

from pretrainer.utils.run import get_logger

logger = get_logger(__name__)


def stratified_subset(labels, per_class, seed=123):
    """Indices with at most ``per_class`` reproducibly sampled items per class.

    ``per_class=None`` (or non-positive) keeps every index; the result is sorted.
    """
    if not per_class or per_class <= 0:
        return list(range(len(labels)))

    by_class = {}
    for index, label in enumerate(labels):
        by_class.setdefault(int(label), []).append(index)

    rng = random.Random(seed)
    kept = []
    for class_indices in by_class.values():
        if len(class_indices) <= per_class:
            kept.extend(class_indices)
        else:
            kept.extend(rng.sample(class_indices, per_class))
    return sorted(kept)


def dataset_labels(dataset):
    """Best-effort integer labels for a dataset."""
    for attribute in ("targets", "_labels"):
        labels = getattr(dataset, attribute, None)
        if labels is not None:
            return [int(label) for label in labels]
    for attribute in ("samples", "imgs"):
        samples = getattr(dataset, attribute, None)
        if samples is not None:
            return [int(label) for _, label in samples]
    return [int(dataset[index][1]) for index in range(len(dataset))]


def finetune_subset(labels, indices, per_class, seed):
    """Return a reproducible few-shot subset of the official train indices.

    Draws ``per_class`` items per class from ``indices`` (the full official
    train split) with ``seed + 1`` so the few-shot draw never collides with
    the other seeded operations. A class with fewer than ``per_class`` images
    keeps all of them; every shortfall is reported in a single warning.
    """
    per_class = int(per_class) if per_class is not None else 0
    if per_class <= 0:
        raise ValueError(
            f"finetune_per_class must be a positive integer, got {per_class!r}."
        )
    selected = stratified_subset(
        [labels[index] for index in indices], per_class, seed=seed + 1
    )
    kept = [indices[index] for index in selected]

    counts = Counter(labels[index] for index in kept)
    short = sorted(
        class_label for class_label, count in counts.items() if count < per_class
    )
    if short:
        logger.warning(
            "Few-shot subset: %d class(es) have fewer than %d images; "
            "using all available images for them.",
            len(short),
            per_class,
        )
    return kept


def build_train_transform(config):
    """Return the shared SEED-style training augmentation."""
    image_size = int(config["image_size"])
    mean = list(config["mean"])
    std = list(config["std"])

    jitter = tuple(config.get("color_jitter", (0.4, 0.4, 0.4, 0.1)))
    blur_kernel = max(3, round(23 * image_size / 224))
    blur_kernel += 1 - blur_kernel % 2

    layers = [
        v2.RandomResizedCrop(
            image_size,
            scale=tuple(config.get("crop_scale", (0.2, 1.0))),
            interpolation=v2.InterpolationMode.BICUBIC,
        ),
        v2.RandomHorizontalFlip(p=float(config.get("horizontal_flip_p", 0.5))),
        v2.RandomApply(
            [
                v2.ColorJitter(
                    brightness=jitter[0],
                    contrast=jitter[1],
                    saturation=jitter[2],
                    hue=jitter[3],
                )
            ],
            p=float(config.get("color_jitter_p", 0.5)),
        ),
        v2.RandomGrayscale(p=float(config.get("grayscale_p", 0.2))),
        v2.RandomApply(
            [
                v2.GaussianBlur(
                    kernel_size=blur_kernel,
                    sigma=tuple(config.get("gaussian_blur_sigma", (0.1, 2.0))),
                )
            ],
            p=float(config.get("gaussian_blur_p", 0.5)),
        ),
    ]

    layers += [
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean, std),
    ]
    return v2.Compose(layers)


def build_eval_transform(config):
    """Return the deterministic resize + center-crop evaluation transform."""
    image_size = int(config["image_size"])
    return v2.Compose(
        [
            v2.Resize(image_size + 32, interpolation=v2.InterpolationMode.BICUBIC),
            v2.CenterCrop(image_size),
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(list(config["mean"]), list(config["std"])),
        ]
    )


class BasePretrainDataModule(pl.LightningDataModule):
    """Shared loaders; stage 2 trains few-shot (or full train without a cap),
    val/test/bank never subset."""

    def _resolve_few_shot(self, labels, official_train_indices, seed):
        """Return the few-shot subset indices for the finetune stage.

        Without a ``finetune_per_class`` cap the full official train split
        is used; non-finetune stages return an empty list.
        """
        per_class = self.config.get("finetune_per_class")
        if per_class is None:
            if self.config.get("stage") == "finetune":
                logger.warning(
                    "No data.finetune_per_class cap: finetuning on the "
                    "full official train split."
                )
                return list(official_train_indices)
            return []
        return finetune_subset(labels, official_train_indices, per_class, seed)

    def _loader(self, dataset, shuffle, drop_last):
        return DataLoader(
            dataset,
            batch_size=self.config["batch_size"],
            shuffle=shuffle,
            num_workers=self.config["num_workers"],
            pin_memory=self.config["pin_memory"],
            drop_last=drop_last,
        )

    def train_dataloader(self):
        return self._loader(
            self.train_dataset, shuffle=True, drop_last=self.config["drop_last"]
        )

    def full_train_dataloader(self):
        """Augmented loader over the full official train split (no subset)."""
        return self._loader(
            self.full_train_dataset, shuffle=True, drop_last=self.config["drop_last"]
        )

    def val_dataloader(self):
        return self._loader(self.val_dataset, shuffle=False, drop_last=False)

    def test_dataloader(self):
        return self._loader(self.test_dataset, shuffle=False, drop_last=False)

    def bank_dataloader(self):
        """Full official train split with deterministic transform, for banks."""
        return self._loader(
            Subset(self._bank_dataset, self._bank_indices), shuffle=False, drop_last=False
        )


class TorchvisionDataModule(BasePretrainDataModule):
    """DTD / Flowers102 with the official ``val`` and ``test`` splits."""

    _DATASETS = {"dtd": 47, "flowers102": 102}

    def __init__(self, config, train_transform=None):
        super().__init__()
        self.config = config
        self.dataset_name = config["dataset"]
        self.num_classes = self._DATASETS[self.dataset_name]
        self.val_is_test = False
        self.train_transform = train_transform or build_train_transform(config)
        self.valid_transform = build_eval_transform(config)

    def _make_dataset(self, split, transform):
        kwargs = dict(
            root=self.config["root"],
            split=split,
            transform=transform,
            download=self.config.get("download", False),
        )
        if self.dataset_name == "dtd":
            kwargs["partition"] = self.config.get("partition", 1)
            return DTD(**kwargs)
        return Flowers102(**kwargs)

    def setup(self, stage=None):
        train_full = self._make_dataset("train", self.train_transform)
        eval_train = self._make_dataset("train", self.valid_transform)
        val_full = self._make_dataset("val", self.valid_transform)
        test_full = self._make_dataset("test", self.valid_transform)

        labels = dataset_labels(train_full)
        seed = self.config.get("subset_seed", 123)
        official_train = list(range(len(train_full)))
        few_shot_indices = self._resolve_few_shot(labels, official_train, seed)
        active_indices = (
            few_shot_indices if self.config.get("stage") == "finetune" else official_train
        )

        self.official_train_indices = official_train
        self.val_indices = list(range(len(val_full)))
        self.test_indices = list(range(len(test_full)))
        self.few_shot_indices = few_shot_indices
        self.train_dataset = Subset(train_full, active_indices)
        self.full_train_dataset = Subset(train_full, official_train)
        self.val_dataset = Subset(val_full, self.val_indices)
        self.test_dataset = Subset(test_full, self.test_indices)
        self._bank_dataset = eval_train
        self._bank_indices = official_train


class CUBDataModule(BasePretrainDataModule):
    """CUB-200-2011 with the official train/test split.

    CUB has no official validation split, so validation is the full official
    test split (``val_is_test=True``).
    """

    def __init__(self, config, train_transform=None):
        super().__init__()
        self.config = config
        self.train_transform = train_transform or build_train_transform(config)
        self.valid_transform = build_eval_transform(config)
        self.num_classes = None
        self.val_is_test = True

    def _split_indices(self, dataset):
        """Return ``(train_indices, test_indices)`` for the official CUB split."""
        root = Path(self.config["root"])
        split_dir = Path(self.config["train_test_split_file"]).parent
        with open(split_dir / "images.txt", "r", encoding="utf-8") as handle:
            id_to_path = {
                int(image_id): path
                for image_id, path in (line.split() for line in handle)
            }
        with open(
            self.config["train_test_split_file"], "r", encoding="utf-8"
        ) as handle:
            is_train = {
                int(image_id): flag == "1"
                for image_id, flag in (line.split() for line in handle)
            }
        path_to_id = {path: image_id for image_id, path in id_to_path.items()}

        train_indices, test_indices = [], []
        for index, (path, _target) in enumerate(dataset.samples):
            relative = Path(path).relative_to(root).as_posix()
            if is_train[path_to_id[relative]]:
                train_indices.append(index)
            else:
                test_indices.append(index)
        return train_indices, test_indices

    def setup(self, stage=None):
        train_full = ImageFolder(self.config["root"], transform=self.train_transform)
        eval_full = ImageFolder(self.config["root"], transform=self.valid_transform)
        official_train, official_test = self._split_indices(train_full)

        logger.warning(
            "No official validation split for cub: "
            "using the full test split as validation."
        )

        label_lookup = {index: train_full.targets[index] for index in official_train}
        seed = self.config.get("subset_seed", 123)
        few_shot_indices = self._resolve_few_shot(label_lookup, official_train, seed)
        active_indices = (
            few_shot_indices if self.config.get("stage") == "finetune" else official_train
        )

        self.official_train_indices = official_train
        self.test_indices = official_test
        self.val_indices = list(official_test)
        self.few_shot_indices = few_shot_indices
        self.train_dataset = Subset(train_full, active_indices)
        self.full_train_dataset = Subset(train_full, official_train)
        self.val_dataset = Subset(eval_full, self.val_indices)
        self.test_dataset = Subset(eval_full, official_test)
        self.num_classes = len(train_full.classes)
        self._bank_dataset = eval_full
        self._bank_indices = official_train


class CIFAR100DataModule(BasePretrainDataModule):
    """CIFAR-100 with the official train/test split.

    CIFAR-100 has no official validation split, so validation is the full
    official test split (``val_is_test=True``).
    """

    def __init__(self, config, train_transform=None):
        super().__init__()
        self.config = config
        self.train_transform = train_transform or build_train_transform(config)
        self.valid_transform = build_eval_transform(config)
        self.num_classes = 100
        self.val_is_test = True

    def _make_dataset(self, train, transform):
        return CIFAR100(
            root=self.config["root"],
            train=train,
            transform=transform,
            download=self.config.get("download", False),
        )

    def setup(self, stage=None):
        train_full = self._make_dataset(True, self.train_transform)
        eval_train_full = self._make_dataset(True, self.valid_transform)
        test_full = self._make_dataset(False, self.valid_transform)

        labels = [int(target) for target in train_full.targets]
        seed = self.config.get("subset_seed", 123)
        official_train = list(range(len(labels)))
        official_test = list(range(len(test_full)))

        logger.warning(
            "No official validation split for cifar100: "
            "using the full test split as validation."
        )

        few_shot_indices = self._resolve_few_shot(labels, official_train, seed)
        active_indices = (
            few_shot_indices if self.config.get("stage") == "finetune" else official_train
        )

        self.official_train_indices = official_train
        self.test_indices = official_test
        self.val_indices = list(official_test)
        self.few_shot_indices = few_shot_indices
        self.train_dataset = Subset(train_full, active_indices)
        self.full_train_dataset = Subset(train_full, official_train)
        self.val_dataset = Subset(test_full, self.val_indices)
        self.test_dataset = Subset(test_full, official_test)
        self._bank_dataset = eval_train_full
        self._bank_indices = official_train


_DATAMODULES = {
    "cifar100": CIFAR100DataModule,
    "cub": CUBDataModule,
    "dtd": TorchvisionDataModule,
    "flowers102": TorchvisionDataModule,
}


def build_pretrain_datamodule(data_config):
    """Return the data module selected by ``data_config["dataset"]``."""
    return _DATAMODULES[data_config.get("dataset", "cub")](data_config)
