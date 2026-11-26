"""Tests for the split policy: train may be subset, val/test never are."""

from pathlib import Path

import pytest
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
    values = {
        "root": str(root),
        "image_size": 32,
        "batch_size": 4,
        "num_workers": 0,
        "pin_memory": False,
        "drop_last": True,
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
    }
    values.update(overrides)
    return values


class FakeTorchvisionDataset(Dataset):
    def __init__(self, root, split, transform=None, download=False, num_classes=4,
                 images=40, partition=1):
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


def make_cub_root(tmp_path, num_classes=2, images_per_class=20):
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
            split_lines.append(f"{image_id} {1 if image_index < 10 else 0}")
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


class FakeCIFAR100(Dataset):
    def __init__(self, root, train=True, transform=None, download=False,
                 images=400, num_classes=4):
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


def make_cifar_config(tmp_path, **overrides):
    values = make_config(tmp_path, dataset="cifar100")
    values.update(overrides)
    return values


def assert_disjoint(dm):
    train = set(dm.train_dataset.indices)
    val = set(dm.val_indices)
    assert train.isdisjoint(val)
    assert set(dm.pool_indices).isdisjoint(val)
    if dm.test_dataset.dataset is dm.val_dataset.dataset:
        test = set(dm.test_indices)
        assert train.isdisjoint(test)
        assert val.isdisjoint(test)
    else:
        # Torchvision/CIFAR test splits are separate dataset objects; positional
        # indices are not comparable across objects.
        assert dm.test_dataset.dataset is not dm.train_dataset.dataset


# ------------------------------------------------------------------------ CUB


def test_cub_full_validation_and_test_are_not_subsampled(tmp_path):
    dm = CUBDataModule(make_cub_config(make_cub_root(tmp_path)))
    dm.setup()

    assert len(dm.train_dataset) == 10   # pool after 5/class validation
    assert len(dm.val_dataset) == 10     # full constructed validation
    assert len(dm.test_dataset) == 20    # full official test
    assert_disjoint(dm)


def test_cub_training_subset_does_not_change_val_or_test(tmp_path):
    root = make_cub_root(tmp_path)
    full = CUBDataModule(make_cub_config(root))
    subset = CUBDataModule(make_cub_config(root, per_class=2))

    full.setup()
    subset.setup()

    assert len(full.train_dataset) == 10
    assert len(subset.train_dataset) == 4
    assert len(subset.val_dataset) == len(full.val_dataset) == 10
    assert len(subset.test_dataset) == len(full.test_dataset) == 20
    assert subset.val_indices == full.val_indices
    assert subset.test_indices == full.test_indices
    assert_disjoint(subset)


def test_cub_finetune_subset_is_training_only(tmp_path):
    config = make_cub_config(
        make_cub_root(tmp_path), finetune_per_class=2, stage="finetune"
    )
    dm = CUBDataModule(config)
    dm.setup()

    assert len(dm.train_dataset) == 4
    assert len(dm.val_dataset) == 10
    assert len(dm.test_dataset) == 20
    assert dm.train_dataset.indices == dm.finetune_indices
    assert_disjoint(dm)


def test_cub_training_subset_is_reproducible(tmp_path):
    root = make_cub_root(tmp_path)
    config = make_cub_config(root, per_class=2, subset_seed=17)
    first, second = CUBDataModule(config), CUBDataModule(config)
    first.setup()
    second.setup()

    assert first.subset_indices == second.subset_indices
    assert first.val_indices == second.val_indices
    assert first.test_indices == second.test_indices


# -------------------------------------------------------- DTD / Flowers102


@pytest.mark.parametrize(
    "dataset,val_size,train_size", [("dtd", 32, 8), ("flowers102", 8, 32)]
)
def test_torchvision_full_val_test_and_train_subset(
    monkeypatch, tmp_path, dataset, val_size, train_size
):
    monkeypatch.setattr(datasets_module, "DTD", FakeTorchvisionDataset)
    monkeypatch.setattr(datasets_module, "Flowers102", FakeTorchvisionDataset)
    dm = TorchvisionDataModule(make_config(tmp_path, dataset=dataset))
    dm.setup()

    assert len(dm.val_dataset) == val_size
    assert len(dm.train_dataset) == train_size
    assert len(dm.test_dataset) == 40
    assert dm.val_dataset.dataset.split == "train"
    assert dm.test_dataset.dataset.split == "test"
    assert_disjoint(dm)


def test_torchvision_training_subset_does_not_change_val_or_test(monkeypatch, tmp_path):
    monkeypatch.setattr(datasets_module, "DTD", FakeTorchvisionDataset)
    root_config = make_config(tmp_path, dataset="dtd")
    full, subset = TorchvisionDataModule(root_config), TorchvisionDataModule(
        make_config(tmp_path, dataset="dtd", per_class=2)
    )
    full.setup()
    subset.setup()

    assert len(subset.train_dataset) == 8
    assert len(subset.val_dataset) == len(full.val_dataset) == 32
    assert len(subset.test_dataset) == len(full.test_dataset) == 40
    assert_disjoint(subset)


# ---------------------------------------------------------------- CIFAR-100


def test_cifar_full_val_test_and_train_subset(monkeypatch, tmp_path):
    monkeypatch.setattr(datasets_module, "CIFAR100", FakeCIFAR100)
    dm = CIFAR100DataModule(make_cifar_config(tmp_path, per_class=10))
    dm.setup()

    assert len(dm.train_dataset) == 40
    assert len(dm.val_dataset) == 200
    assert len(dm.test_dataset) == 400
    assert_disjoint(dm)


def test_cifar_training_subset_does_not_change_val_or_test(monkeypatch, tmp_path):
    monkeypatch.setattr(datasets_module, "CIFAR100", FakeCIFAR100)
    full = CIFAR100DataModule(make_cifar_config(tmp_path))
    subset = CIFAR100DataModule(make_cifar_config(tmp_path, per_class=10))
    full.setup()
    subset.setup()

    assert len(full.train_dataset) == 200
    assert len(subset.train_dataset) == 40
    assert subset.val_indices == full.val_indices
    assert subset.test_indices == full.test_indices
    assert len(subset.val_dataset) == 200
    assert len(subset.test_dataset) == 400


def test_cifar_validation_split_is_reproducible(monkeypatch, tmp_path):
    monkeypatch.setattr(datasets_module, "CIFAR100", FakeCIFAR100)
    config = make_cifar_config(tmp_path, subset_seed=11, per_class=10)
    first, second = CIFAR100DataModule(config), CIFAR100DataModule(config)
    first.setup()
    second.setup()

    assert first.val_indices == second.val_indices
    assert first.subset_indices == second.subset_indices
    assert first.test_indices == second.test_indices


# ------------------------------------------------------- helper functions


def test_stratified_subset_caps_each_class_and_is_reproducible():
    labels = [0] * 5 + [1] * 4 + [2] * 3
    first = stratified_subset(labels, 2, seed=7)
    second = stratified_subset(labels, 2, seed=7)

    assert first == second == sorted(first)
    assert len(first) == 6
    for label in (0, 1, 2):
        assert sum(labels[index] == label for index in first) == 2


def test_stratified_subset_keeps_everything_for_none_or_nonpositive_cap():
    labels = [0, 0, 1, 1, 1]
    assert stratified_subset(labels, None) == list(range(len(labels)))
    assert stratified_subset(labels, 0) == list(range(len(labels)))
    assert stratified_subset(labels, -3) == list(range(len(labels)))


def test_dataset_labels_handles_samples_and_targets():
    class SamplesDataset:
        samples = [("a", 0), ("b", 1), ("c", 1)]

    class TargetsDataset:
        targets = [2, 3]

    assert dataset_labels(SamplesDataset()) == [0, 1, 1]
    assert dataset_labels(TargetsDataset()) == [2, 3]


def test_factory_selects_the_right_datamodule(monkeypatch, tmp_path):
    monkeypatch.setattr(datasets_module, "CIFAR100", FakeCIFAR100)
    cub_root = make_cub_root(tmp_path)
    assert isinstance(build_pretrain_datamodule(make_cub_config(cub_root)), CUBDataModule)
    assert isinstance(
        build_pretrain_datamodule(make_config(tmp_path, dataset="dtd")),
        TorchvisionDataModule,
    )
    assert isinstance(
        build_pretrain_datamodule(make_cifar_config(tmp_path)), CIFAR100DataModule
    )


def test_bank_loader_uses_training_pool_only(monkeypatch, tmp_path):
    monkeypatch.setattr(datasets_module, "CIFAR100", FakeCIFAR100)
    dm = CIFAR100DataModule(make_cifar_config(tmp_path, per_class=10))
    dm.setup()

    assert len(dm.bank_dataloader().dataset) == 200
    assert set(dm._bank_indices) == set(dm.pool_indices)
    assert set(dm._bank_indices).isdisjoint(dm.val_indices)
    assert dm.test_dataset.dataset is not dm._bank_dataset


# ------------------------------------------------------------------ transforms


def test_train_transform_uses_the_seed_augmentation_recipe():
    transform = build_train_transform(make_config(Path("/tmp")))
    classes = {type(layer) for layer in transform.transforms}
    assert transforms.RandomResizedCrop in classes
    assert transforms.RandomHorizontalFlip in classes
    assert transforms.RandomGrayscale in classes


def test_eval_transform_is_deterministic():
    transform = build_eval_transform(make_config(Path("/tmp")))
    classes = {type(layer) for layer in transform.transforms}
    assert transforms.Resize in classes
    assert transforms.CenterCrop in classes
