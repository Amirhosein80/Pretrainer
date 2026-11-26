"""Transforms, split construction, and the pretraining data modules.

Training views may be subsampled. Validation and test views always use the
complete official validation/test split. Datasets without an official
validation split get one fixed, reproducible partition of the official train
split; that partition is removed from the training pool before subsampling.
"""

from __future__ import annotations

import random
from pathlib import Path

import pytorch_lightning as pl
import torch
import torchvision.transforms.v2 as v2
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import CIFAR100, DTD, Flowers102, ImageFolder


# Fixed validation construction sizes for datasets without official val splits.
VALIDATION_PER_CLASS = {
    "cub": 5,
    "cifar100": 50,
    "dtd": 8,
    "flowers102": 2,
}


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


def split_train_pool(labels, indices, dataset_name, seed):
    """Return disjoint ``(val_indices, pool_indices)`` from official train indices."""
    pool_labels = [labels[index] for index in indices]
    val_local = stratified_subset(
        pool_labels, VALIDATION_PER_CLASS[dataset_name], seed=seed
    )
    val_set = set(val_local)
    rest_local = [index for index in range(len(indices)) if index not in val_set]
    return (
        [indices[index] for index in val_local],
        [indices[index] for index in rest_local],
    )


def finetune_subset(labels, pool_indices, per_class, seed):
    """Return a reproducible training-only subset from the pretraining pool."""
    pool_labels = [labels[index] for index in pool_indices]
    kept = stratified_subset(pool_labels, per_class, seed=seed + 1)
    return [pool_indices[index] for index in kept]


def build_train_transform(config):
    """Return the shared SEED-style training augmentation."""
    image_size = int(config["image_size"])
    mean = list(config["mean"])
    std = list(config["std"])

    jitter = tuple(config.get("color_jitter", (0.4, 0.4, 0.4, 0.1)))
    blur_kernel = max(3, round(23 * image_size / 224))
    blur_kernel += 1 - blur_kernel % 2

    return v2.Compose(
        [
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
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean, std),
        ]
    )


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
    """Shared loaders; training uses subsets, val/test never do."""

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
        """Augmented loader over the full training pool (no subset)."""
        return self._loader(
            self.full_train_dataset, shuffle=True, drop_last=self.config["drop_last"]
        )

    def val_dataloader(self):
        return self._loader(self.val_dataset, shuffle=False, drop_last=False)

    def test_dataloader(self):
        return self._loader(self.test_dataset, shuffle=False, drop_last=False)

    def bank_dataloader(self):
        """Full training pool with deterministic transform, for feature banks."""
        return self._loader(
            Subset(self._bank_dataset, self._bank_indices), shuffle=False, drop_last=False
        )


class TorchvisionDataModule(BasePretrainDataModule):
    """DTD / Flowers102 with a fixed full validation partition."""

    _DATASETS = {"dtd": 47, "flowers102": 102}

    def __init__(self, config, train_transform=None):
        super().__init__()
        self.config = config
        self.dataset_name = config["dataset"]
        self.num_classes = self._DATASETS[self.dataset_name]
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
        test_full = self._make_dataset("test", self.valid_transform)

        labels = dataset_labels(train_full)
        seed = self.config.get("subset_seed", 123)
        official_train = list(range(len(train_full)))
        official_test = list(range(len(test_full)))
        val_indices, pool_indices = split_train_pool(
            labels, official_train, self.dataset_name, seed
        )
        finetune_indices = finetune_subset(
            labels, pool_indices, self.config.get("finetune_per_class"), seed
        )
        subset_indices = stratified_subset(
            [labels[index] for index in pool_indices],
            self.config.get("per_class"),
            seed=seed,
        )
        subset_indices = [pool_indices[index] for index in subset_indices]
        active_indices = (
            finetune_indices if self.config.get("stage") == "finetune" else subset_indices
        )

        self.official_train_indices = official_train
        self.test_indices = official_test
        self.val_indices = val_indices
        self.pool_indices = pool_indices
        self.subset_indices = subset_indices
        self.finetune_indices = finetune_indices
        self.train_dataset = Subset(train_full, active_indices)
        self.full_train_dataset = Subset(train_full, pool_indices)
        self.val_dataset = Subset(eval_train, val_indices)
        self.test_dataset = Subset(test_full, official_test)
        self._bank_dataset = eval_train
        self._bank_indices = pool_indices


class CUBDataModule(BasePretrainDataModule):
    """CUB-200-2011 with the official train/test split."""

    def __init__(self, config, train_transform=None):
        super().__init__()
        self.config = config
        self.train_transform = train_transform or build_train_transform(config)
        self.valid_transform = build_eval_transform(config)
        self.num_classes = None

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

        label_lookup = {index: train_full.targets[index] for index in official_train}
        seed = self.config.get("subset_seed", 123)
        val_indices, pool_indices = split_train_pool(
            label_lookup, official_train, "cub", seed
        )
        finetune_indices = finetune_subset(
            label_lookup, pool_indices, self.config.get("finetune_per_class"), seed
        )
        subset_indices = stratified_subset(
            [train_full.targets[index] for index in pool_indices],
            self.config.get("per_class"),
            seed=seed,
        )
        subset_indices = [pool_indices[index] for index in subset_indices]
        active_indices = (
            finetune_indices if self.config.get("stage") == "finetune" else subset_indices
        )

        self.official_train_indices = official_train
        self.test_indices = official_test
        self.val_indices = val_indices
        self.pool_indices = pool_indices
        self.subset_indices = subset_indices
        self.finetune_indices = finetune_indices
        self.train_dataset = Subset(train_full, active_indices)
        self.full_train_dataset = Subset(train_full, pool_indices)
        self.val_dataset = Subset(eval_full, val_indices)
        self.test_dataset = Subset(eval_full, official_test)
        self.num_classes = len(train_full.classes)
        self._bank_dataset = eval_full
        self._bank_indices = pool_indices


class CIFAR100DataModule(BasePretrainDataModule):
    """CIFAR-100 with a fixed full validation partition from official train."""

    def __init__(self, config, train_transform=None):
        super().__init__()
        self.config = config
        self.train_transform = train_transform or build_train_transform(config)
        self.valid_transform = build_eval_transform(config)
        self.num_classes = 100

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
        val_indices, pool_indices = split_train_pool(
            labels, official_train, "cifar100", seed
        )
        finetune_indices = finetune_subset(
            labels, pool_indices, self.config.get("finetune_per_class"), seed
        )
        subset_indices = stratified_subset(
            [labels[index] for index in pool_indices],
            self.config.get("per_class"),
            seed=seed,
        )
        subset_indices = [pool_indices[index] for index in subset_indices]
        active_indices = (
            finetune_indices if self.config.get("stage") == "finetune" else subset_indices
        )

        self.official_train_indices = official_train
        self.test_indices = official_test
        self.val_indices = val_indices
        self.pool_indices = pool_indices
        self.subset_indices = subset_indices
        self.finetune_indices = finetune_indices
        self.train_dataset = Subset(train_full, active_indices)
        self.full_train_dataset = Subset(train_full, pool_indices)
        self.val_dataset = Subset(eval_train_full, val_indices)
        self.test_dataset = Subset(test_full, official_test)
        self._bank_dataset = eval_train_full
        self._bank_indices = pool_indices


_DATAMODULES = {
    "cifar100": CIFAR100DataModule,
    "cub": CUBDataModule,
    "dtd": TorchvisionDataModule,
    "flowers102": TorchvisionDataModule,
}


def build_pretrain_datamodule(data_config):
    """Return the data module selected by ``data_config["dataset"]``."""
    return _DATAMODULES[data_config.get("dataset", "cub")](data_config)
