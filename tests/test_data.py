"""Tests for the data modules, transforms, and dataset factory."""

from pathlib import Path

import pytest
import torch
import torchvision.transforms.v2 as transforms
from PIL import Image
from torch.utils.data import Dataset

from pretrainer.data.datasets import (
    CIFAR100DataModule,
    CUBDataModule,
    TorchvisionDataModule,
    build_eval_transform,
    build_pretrain_datamodule,
    build_train_transform,
    dataset_labels,
    stratified_subset,
)
import pretrainer.data.datasets as datasets_module


def make_config(root, **overrides):
    """Build a small, CPU-friendly data configuration mapping."""
    values = {
        "root": str(root),
        "image_size": 32,
        "batch_size": 4,
        "num_workers": 0,
        "pin_memory": False,
        "drop_last": True,
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
        # Legacy configs reuse the full train split as validation explicitly.
        "allow_train_as_val": True,
    }
    values.update(overrides)
    return values


class FakeTorchvisionDataset(Dataset):
    """Stand-in for DTD/Flowers102 with deterministic noise images."""

    def __init__(self, root, split, transform=None, download=False, num_classes=4, images=40,
                 partition=1):
        self.split = split
        self.transform = transform
        self.samples = [(f"{root}/{split}-{i}.png", i % num_classes) for i in range(images)]
        self._labels = [label for _, label in self.samples]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        _path, label = self.samples[index]
        image = Image.effect_noise((32, 32), 64).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label


def make_cub_root(tmp_path, num_classes=2, images_per_class=8):
    """Write a tiny CUB-like folder with ``images.txt`` and a train/test split."""
    root = tmp_path / "CUB_200_2011"
    images = root / "images"
    lines, split_lines, image_id = [], [], 1
    for class_index in range(num_classes):
        folder = images / f"class_{class_index}"
        folder.mkdir(parents=True)
        for image_index in range(images_per_class):
            relative = f"{folder.name}/{image_index}.png"
            Image.effect_noise((32, 32), 64).convert("RGB").save(
                images / folder.name / f"{image_index}.png"
            )
            lines.append(f"{image_id} {relative}")
            split_lines.append(f"{image_id} {1 if image_index < 5 else 0}")
            image_id += 1
    (root / "images.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (root / "train_test_split.txt").write_text(
        "\n".join(split_lines) + "\n", encoding="utf-8"
    )
    return root


def make_cub_config(cub_root, **overrides):
    values = make_config(cub_root / "images")
    values["train_test_split_file"] = str(cub_root / "train_test_split.txt")
    values.update(overrides)
    return values


def make_cifar_config(tmp_path, **overrides):
    values = make_config(tmp_path, dataset="cifar100", val_per_class=2)
    values.update(overrides)
    return values


class FakeCIFAR100(Dataset):
    """Stand-in for ``torchvision.datasets.CIFAR100`` with deterministic noise."""

    def __init__(self, root, train=True, transform=None, download=False,
                 images=40, num_classes=4):
        self.train = train
        self.transform = transform
        self.targets = [index % num_classes for index in range(images)]

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        image = Image.effect_noise((32, 32), 64).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, self.targets[index]


# ------------------------------------------------------------------------ CUB


def test_cub_datamodule_uses_the_full_train_split_and_official_test_split(tmp_path):
    cub_root = make_cub_root(tmp_path)
    datamodule = CUBDataModule(make_cub_config(cub_root))
    datamodule.setup()

    assert len(datamodule.train_dataset) == 10  # 2 classes x 5 train images
    assert len(datamodule.val_dataset) == 10    # the full train split, eval transform
    assert len(datamodule.test_dataset) == 6    # official test split
    assert datamodule.num_classes == 2
    assert len(list(datamodule.bank_dataloader())) > 0


def test_cub_datamodule_respects_the_official_split(tmp_path):
    cub_root = make_cub_root(tmp_path)
    datamodule = CUBDataModule(make_cub_config(cub_root))
    datamodule.setup()

    train_labels = [datamodule.train_dataset.dataset.targets[i]
                    for i in datamodule.train_dataset.indices]
    assert train_labels.count(0) == 5 and train_labels.count(1) == 5
    val_indices = datamodule.val_dataset.indices
    val_labels = [datamodule.val_dataset.dataset.targets[i] for i in val_indices]
    assert val_indices == datamodule.train_dataset.indices
    assert val_labels.count(0) == 5 and val_labels.count(1) == 5
    images, labels = next(iter(datamodule.val_dataloader()))
    assert images.shape == (4, 3, 32, 32)
    assert labels.dtype == torch.long


# -------------------------------------------------------- DTD / Flowers102


def test_torchvision_datamodule_uses_the_full_train_split(monkeypatch, tmp_path):
    monkeypatch.setattr(datasets_module, "DTD", FakeTorchvisionDataset)
    config = make_config(tmp_path, dataset="dtd")
    datamodule = TorchvisionDataModule(config)
    datamodule.setup()

    assert datamodule.num_classes == 47
    assert len(datamodule.train_dataset) == 40
    assert datamodule.train_dataset.split == "train"
    assert datamodule.val_dataset.split == "train"
    assert datamodule.test_dataset.split == "test"
    assert len(list(datamodule.bank_dataloader())) > 0


def test_torchvision_datamodule_handles_flowers102(monkeypatch, tmp_path):
    monkeypatch.setattr(datasets_module, "Flowers102", FakeTorchvisionDataset)
    config = make_config(tmp_path, dataset="flowers102")
    datamodule = TorchvisionDataModule(config)
    datamodule.setup()

    assert datamodule.num_classes == 102
    assert len(datamodule.train_dataset) == 40
    assert datamodule.val_dataset.split == "train"
    assert datamodule.test_dataset.split == "test"


def test_factory_selects_the_right_datamodule(tmp_path):
    cub_root = make_cub_root(tmp_path)
    assert isinstance(
        build_pretrain_datamodule(make_cub_config(cub_root)), CUBDataModule
    )
    config = make_config(tmp_path, dataset="dtd")
    assert isinstance(build_pretrain_datamodule(config), TorchvisionDataModule)
    assert isinstance(
        build_pretrain_datamodule(make_cifar_config(tmp_path)), CIFAR100DataModule
    )


# ---------------------------------------------------------------- CIFAR-100


def test_cifar100_datamodule_holds_out_a_balanced_validation_split(monkeypatch, tmp_path):
    monkeypatch.setattr(datasets_module, "CIFAR100", FakeCIFAR100)
    datamodule = CIFAR100DataModule(make_cifar_config(tmp_path, val_per_class=2))
    datamodule.setup()

    assert datamodule.num_classes == 100
    assert len(datamodule.val_dataset) == 8  # 4 fake classes x 2 images
    assert len(datamodule.train_dataset) == 32
    assert len(datamodule.full_train_dataset) == 32
    assert len(datamodule.test_dataset) == 40
    assert set(datamodule.val_dataset.indices).isdisjoint(datamodule._bank_indices)

    labels = [
        datamodule.val_dataset.dataset.targets[index]
        for index in datamodule.val_dataset.indices
    ]
    assert all(labels.count(label) == 2 for label in set(labels))


def test_cifar100_per_class_caps_training_but_keeps_validation(monkeypatch, tmp_path):
    monkeypatch.setattr(datasets_module, "CIFAR100", FakeCIFAR100)
    datamodule = CIFAR100DataModule(
        make_cifar_config(tmp_path, per_class=3, val_per_class=2)
    )
    datamodule.setup()

    assert len(datamodule.train_dataset) == 12  # 4 classes x 3 images
    assert len(datamodule.full_train_dataset) == 32
    assert len(datamodule.val_dataset) == 8
    assert len(datamodule.bank_dataloader().dataset) == 32
    images, _ = next(iter(datamodule.val_dataloader()))
    assert images.shape[1:] == (3, 32, 32)


def test_cifar100_validation_split_is_reproducible(monkeypatch, tmp_path):
    monkeypatch.setattr(datasets_module, "CIFAR100", FakeCIFAR100)
    config = make_cifar_config(tmp_path, val_per_class=3, subset_seed=11)
    first, second = CIFAR100DataModule(config), CIFAR100DataModule(config)
    first.setup()
    second.setup()

    assert first.val_dataset.indices == second.val_dataset.indices
    assert first.subset_indices == second.subset_indices


# ------------------------------------------------------- stratified subsets


def test_stratified_subset_caps_each_class_and_is_reproducible():
    labels = [0] * 5 + [1] * 4 + [2] * 3
    first = stratified_subset(labels, 2, seed=7)
    second = stratified_subset(labels, 2, seed=7)

    assert first == second
    assert first == sorted(first)
    assert len(first) == 6
    for label in (0, 1, 2):
        assert sum(labels[index] == label for index in first) == 2


def test_stratified_subset_keeps_everything_for_none_or_nonpositive_cap():
    labels = [0, 0, 1, 1, 1]
    assert stratified_subset(labels, None) == list(range(len(labels)))
    assert stratified_subset(labels, 0) == list(range(len(labels)))
    assert stratified_subset(labels, -3) == list(range(len(labels)))


def test_stratified_subset_keeps_classes_smaller_than_the_cap():
    assert stratified_subset([0, 0, 1], 5, seed=1) == [0, 1, 2]


def test_dataset_labels_handles_samples_and_targets():
    class SamplesDataset:
        samples = [("a", 0), ("b", 1), ("c", 1)]

    class TargetsDataset:
        targets = [2, 3]

    assert dataset_labels(SamplesDataset()) == [0, 1, 1]
    assert dataset_labels(TargetsDataset()) == [2, 3]


def test_cub_datamodule_subsets_training_but_keeps_full_validation(tmp_path):
    cub_root = make_cub_root(tmp_path)
    config = make_cub_config(cub_root, per_class=2, subset_seed=7)
    datamodule = CUBDataModule(config)
    datamodule.setup()

    assert len(datamodule.train_dataset) == 4  # 2 classes x 2 images
    assert len(datamodule.full_train_dataset) == 10
    assert len(datamodule.val_dataset) == 10  # full train split, eval transform
    assert len(datamodule.test_dataset) == 6
    assert len(list(datamodule.full_train_dataloader())) == 2  # 10 images / batch 4, drop_last

    train_labels = [datamodule.train_dataset.dataset.targets[i]
                    for i in datamodule.train_dataset.indices]
    assert train_labels.count(0) == 2 and train_labels.count(1) == 2
    assert datamodule.val_dataset.indices == datamodule._bank_indices  # full train split


def test_cub_datamodule_subset_is_reproducible(tmp_path):
    cub_root = make_cub_root(tmp_path)
    config = make_cub_config(cub_root, per_class=2, subset_seed=17)
    first, second = CUBDataModule(config), CUBDataModule(config)
    first.setup()
    second.setup()

    assert first.subset_indices == second.subset_indices
    assert len(first.subset_indices) == 4
    assert len(first.train_dataset) == 4
    assert len(first.full_train_dataset) == 10


def test_cub_datamodule_without_per_class_keeps_the_full_split(tmp_path):
    cub_root = make_cub_root(tmp_path)
    datamodule = CUBDataModule(make_cub_config(cub_root, per_class=None))
    datamodule.setup()

    assert len(datamodule.train_dataset) == 10
    assert len(datamodule.full_train_dataset) == 10


def test_cub_finetune_stage_honors_finetune_per_class_without_val_split(tmp_path):
    cub_root = make_cub_root(tmp_path)
    config = make_cub_config(
        cub_root, finetune_per_class=2, subset_seed=7, stage="finetune"
    )
    datamodule = CUBDataModule(config)
    datamodule.setup()

    assert len(datamodule.train_dataset) == 4  # 2 classes x 2 images
    assert len(datamodule.full_train_dataset) == 10
    assert len(datamodule.val_dataset) == 10  # legacy validation remains full train


def test_cub_protocol_splits_are_disjoint_and_reproducible(tmp_path):
    cub_root = make_cub_root(tmp_path)
    config = make_cub_config(
        cub_root, val_per_class=1, finetune_per_class=2, subset_seed=9
    )
    first, second = CUBDataModule(config), CUBDataModule(config)
    first.setup()
    second.setup()

    assert first.val_indices == second.val_indices
    assert first.finetune_indices == second.finetune_indices
    assert set(first.val_indices).isdisjoint(first.finetune_indices)
    assert set(first.val_indices).isdisjoint(first.pool_indices)
    assert set(first.val_indices).isdisjoint(first._bank_indices)
    assert len(first.val_dataset) == 2  # two classes x one validation image
    assert len(first.train_dataset) == len(first.pool_indices)

    by_class = {}
    for index in first.val_indices:
        label = first.val_dataset.dataset.targets[index]
        by_class[label] = by_class.get(label, 0) + 1
    assert set(by_class.values()) == {1}


def test_cub_finetune_stage_uses_the_disjoint_finetune_subset(tmp_path):
    cub_root = make_cub_root(tmp_path)
    config = make_cub_config(
        cub_root, val_per_class=1, finetune_per_class=2, stage="finetune"
    )
    datamodule = CUBDataModule(config)
    datamodule.setup()

    assert datamodule.train_dataset.indices == datamodule.finetune_indices
    assert set(datamodule.train_dataset.indices).isdisjoint(datamodule.val_indices)
    assert set(datamodule.val_dataset.indices).isdisjoint(datamodule._bank_indices)


def test_missing_validation_policy_is_rejected(tmp_path):
    cub_root = make_cub_root(tmp_path)
    config = make_cub_config(cub_root)
    config.pop("allow_train_as_val")

    with pytest.raises(ValueError, match="val_per_class"):
        CUBDataModule(config).setup()


def test_shared_validation_requires_an_explicit_flag(tmp_path):
    cub_root = make_cub_root(tmp_path)
    config = make_cub_config(cub_root, allow_train_as_val=True, finetune_per_class=2)

    datamodule = CUBDataModule(config)
    datamodule.setup()

    assert datamodule.val_indices == datamodule.pool_indices
    assert datamodule.val_indices == datamodule._bank_indices
    assert set(datamodule.finetune_indices).issubset(set(datamodule.pool_indices))


def test_torchvision_protocol_splits_are_disjoint(monkeypatch, tmp_path):
    monkeypatch.setattr(datasets_module, "DTD", FakeTorchvisionDataset)
    config = make_config(
        tmp_path, dataset="dtd", val_per_class=1, finetune_per_class=2
    )
    datamodule = TorchvisionDataModule(config)
    datamodule.setup()

    assert set(datamodule.val_indices).isdisjoint(datamodule.pool_indices)
    assert set(datamodule.val_indices).isdisjoint(datamodule.finetune_indices)
    assert set(datamodule.finetune_indices).issubset(datamodule.pool_indices)
    assert set(datamodule.val_indices).isdisjoint(datamodule._bank_indices)


def test_torchvision_datamodule_subsets_training_but_keeps_full_validation(monkeypatch, tmp_path):
    monkeypatch.setattr(datasets_module, "DTD", FakeTorchvisionDataset)
    config = make_config(tmp_path, dataset="dtd", per_class=3, subset_seed=5)
    datamodule = TorchvisionDataModule(config)
    datamodule.setup()

    assert len(datamodule.train_dataset) == 12  # 4 classes x 3 images
    assert len(datamodule.full_train_dataset) == 40
    assert len(datamodule.val_dataset) == 40
    assert len(datamodule.bank_dataloader().dataset) == 40
    train_labels = [label for _, label in datamodule.train_dataset.dataset.samples]
    kept = [train_labels[index] for index in datamodule.subset_indices]
    assert all(kept.count(label) == 3 for label in set(kept))


# ------------------------------------------------------------------ transforms


def test_train_transform_uses_the_seed_augmentation_recipe():
    config = make_config(Path("/tmp"))
    transform = build_train_transform(config)
    classes = {type(layer) for layer in transform.transforms}
    assert transforms.RandomResizedCrop in classes
    assert transforms.RandomHorizontalFlip in classes
    assert transforms.RandomGrayscale in classes

    crop = next(l for l in transform.transforms if isinstance(l, transforms.RandomResizedCrop))
    assert crop.scale == (0.2, 1.0)
    grayscale = next(l for l in transform.transforms if isinstance(l, transforms.RandomGrayscale))
    assert grayscale.p == 0.2

    applied = [
        l.transforms[0] for l in transform.transforms if isinstance(l, transforms.RandomApply)
    ]
    jitter = next(l for l in applied if isinstance(l, transforms.ColorJitter))
    assert jitter.brightness == (0.6, 1.4)
    blur = next(l for l in applied if isinstance(l, transforms.GaussianBlur))
    assert blur.kernel_size == (3, 3)
    assert tuple(blur.sigma) == (0.1, 2.0)


def test_eval_transform_is_deterministic():
    transform = build_eval_transform(make_config(Path("/tmp")))
    classes = {type(layer) for layer in transform.transforms}
    assert transforms.Resize in classes
    assert transforms.CenterCrop in classes
