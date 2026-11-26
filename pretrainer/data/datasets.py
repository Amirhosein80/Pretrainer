"""Transforms, stratified subsetting, and the pretraining data modules."""

from __future__ import annotations

import random
from pathlib import Path

import pytorch_lightning as pl
import torch
import torchvision.transforms.v2 as v2
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import CIFAR100, DTD, Flowers102, ImageFolder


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


def protocol_splits(labels, indices, val_per_class, finetune_per_class, seed):
    """Return disjoint ``(val, pool, finetune)`` index lists from ``indices``.

    Validation is drawn first with ``seed``; the finetune subset is then drawn
    from the remaining pool with ``seed + 1``. Both are class-stratified.
    """
    pool_labels = [labels[index] for index in indices]
    val_local = stratified_subset(pool_labels, val_per_class, seed=seed)
    val_set = set(val_local)
    rest_local = [i for i in range(len(indices)) if i not in val_set]
    finetune_local = stratified_subset(
        [pool_labels[i] for i in rest_local], finetune_per_class, seed=seed + 1
    )
    return (
        [indices[i] for i in val_local],
        [indices[i] for i in rest_local],
        [indices[rest_local[i]] for i in finetune_local],
    )


def resolve_validation_splits(labels, indices, config, seed):
    """Return ``(val, pool, finetune)`` with an explicit validation policy.

    An independent validation split is the default when ``val_per_class`` is set.
    Reusing the training split as validation is only allowed when
    ``allow_train_as_val`` is explicitly enabled in the data configuration.
    """
    val_per_class = config.get("val_per_class")
    finetune_per_class = config.get("finetune_per_class")
    pool_labels = [labels[index] for index in indices]
    if val_per_class:
        return protocol_splits(labels, indices, val_per_class, finetune_per_class, seed)
    if not config.get("allow_train_as_val", False):
        raise ValueError(
            "Set data.val_per_class for an independent validation split, or set "
            "data.allow_train_as_val=true to reuse training images as validation."
        )
    finetune_local = stratified_subset(pool_labels, finetune_per_class, seed=seed + 1)
    shared = list(indices)
    return shared, shared, [indices[i] for i in finetune_local]


def build_train_transform(config):
    """Return the shared SEED-style training augmentation."""
    image_size = int(config["image_size"])
    mean = list(config["mean"])
    std = list(config["std"])

    jitter = tuple(config.get("color_jitter", (0.4, 0.4, 0.4, 0.1)))
    blur_kernel = max(3, round(23 * image_size / 224))
    blur_kernel += 1 - blur_kernel % 2  # force an odd kernel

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
    """Shared loaders; subclasses build the datasets in :meth:`setup`."""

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
        """Augmented loader over the full labeled train split (no subset)."""
        return self._loader(
            self.full_train_dataset, shuffle=True, drop_last=self.config["drop_last"]
        )

    def val_dataloader(self):
        return self._loader(self.val_dataset, shuffle=False, drop_last=False)

    def test_dataloader(self):
        return self._loader(self.test_dataset, shuffle=False, drop_last=False)

    def bank_dataloader(self):
        """Full labeled train split with the deterministic eval transform."""
        return self._loader(
            Subset(self._bank_dataset, self._bank_indices), shuffle=False, drop_last=False
        )


class TorchvisionDataModule(BasePretrainDataModule):
    """DTD / Flowers102 with an optional per-class training subset."""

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
        val_per_class = self.config.get("val_per_class")
        all_indices = list(range(len(train_full)))
        val_indices, pool_indices, finetune_indices = resolve_validation_splits(
            labels, all_indices, self.config, seed
        )
        self.val_indices = val_indices
        self.pool_indices = pool_indices
        self.finetune_indices = finetune_indices

        kept = stratified_subset(
            [labels[index] for index in pool_indices],
            self.config.get("per_class"), seed=seed,
        )
        self.subset_indices = [pool_indices[index] for index in kept]
        active_indices = (
            finetune_indices
            if self.config.get("stage") == "finetune"
            else self.subset_indices
        )
        subsetted = (
            self.config.get("per_class")
            or self.config.get("stage") == "finetune"
            or val_per_class
        )
        self.train_dataset = Subset(train_full, active_indices) if subsetted else train_full
        self.full_train_dataset = Subset(train_full, pool_indices)
        self.val_dataset = (
            Subset(eval_train, val_indices) if val_per_class else eval_train
        )
        self.test_dataset = test_full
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
        """Return ``(train_indices, test_indices)`` for the official CUB split.

        CUB IDs are 1-based and do not follow ImageFolder's sorted order, so
        samples are matched to the split file by relative path.
        """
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
        train_indices, test_indices = self._split_indices(train_full)

        label_lookup = {index: train_full.targets[index] for index in train_indices}
        seed = self.config.get("subset_seed", 123)
        val_per_class = self.config.get("val_per_class")
        val_indices, pool_indices, finetune_indices = resolve_validation_splits(
            label_lookup, train_indices, self.config, seed
        )
        self.val_indices = val_indices
        self.pool_indices = pool_indices
        self.finetune_indices = finetune_indices

        # Stage 1 pretraining uses the pool; stage 2 uses its disjoint subset.
        kept = stratified_subset(
            [train_full.targets[index] for index in pool_indices],
            self.config.get("per_class"),
            seed=seed,
        )
        self.subset_indices = [pool_indices[index] for index in kept]
        active_indices = (
            finetune_indices
            if self.config.get("stage") == "finetune"
            else self.subset_indices
        )
        self.train_dataset = Subset(train_full, active_indices)
        self.full_train_dataset = Subset(train_full, pool_indices)
        self.val_dataset = Subset(eval_full, val_indices)
        self.test_dataset = Subset(eval_full, test_indices)
        self.num_classes = len(train_full.classes)
        self._bank_dataset = eval_full
        self._bank_indices = pool_indices


class CIFAR100DataModule(BasePretrainDataModule):
    """CIFAR-100; ``val_per_class`` rows are held out of the 50k train split."""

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
        cifar_config = dict(self.config)
        if "val_per_class" not in cifar_config and not cifar_config.get("allow_train_as_val"):
            cifar_config["val_per_class"] = 100  # legacy CIFAR-100 default
        seed = cifar_config.get("subset_seed", 123)
        all_indices = list(range(len(labels)))
        val_indices, train_pool, finetune_indices = resolve_validation_splits(
            labels, all_indices, cifar_config, seed
        )

        # Only the training view is subsampled; bank/validation keep every image.
        kept = stratified_subset(
            [labels[index] for index in train_pool],
            cifar_config.get("per_class"),
            seed=seed,
        )
        self.subset_indices = [train_pool[index] for index in kept]
        self.finetune_indices = finetune_indices
        self.val_indices = val_indices
        self.pool_indices = train_pool
        active_indices = (
            self.finetune_indices
            if self.config.get("stage") == "finetune"
            else self.subset_indices
        )
        self.train_dataset = Subset(train_full, active_indices)
        self.full_train_dataset = Subset(train_full, train_pool)
        self.val_dataset = Subset(eval_train_full, val_indices)
        self.test_dataset = test_full
        self._bank_dataset = eval_train_full
        self._bank_indices = train_pool


_DATAMODULES = {
    "cifar100": CIFAR100DataModule,
    "cub": CUBDataModule,
    "dtd": TorchvisionDataModule,
    "flowers102": TorchvisionDataModule,
}


def build_pretrain_datamodule(data_config):
    """Return the data module selected by ``data_config["dataset"]``."""
    return _DATAMODULES[data_config.get("dataset", "cub")](data_config)
