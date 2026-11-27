"""Tests for the data protocol.

Validation and test are always the complete official splits (validation is
the official test split when a dataset has none, ``val_is_test``); stage 1
pretrains on the full official train split; stage 2 is a reproducible
stratified few-shot subset of the official train split; the bank uses the
full official train split with the eval transform.
"""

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
    finetune_subset,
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
        "finetune_per_class": 2,
        "subset_seed": 123,
    }
    values.update(overrides)
    return values


class FakeTorchvisionDataset(Dataset):
    """Stand-in for DTD/Flowers102 with distinct official split sizes."""

    SIZES = {"train": 40, "val": 16, "test": 24}

    def __init__(self, root, split, transform=None, download=False, num_classes=4,
                 partition=1):
        self.split = split
        self.transform = transform
        count = self.SIZES[split]
        self.samples = [(f"{root}/{split}-{i}.png", i % num_classes) for i in range(count)]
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


def sample_paths(dataset, indices):
    return {dataset.samples[index][0] for index in indices}


def few_shot_counts(dm, labels):
    return {
        label: sum(labels[index] == label for index in dm.few_shot_indices)
        for label in set(labels[index] for index in dm.official_train_indices)
    }


def patch_torchvision(monkeypatch):
    monkeypatch.setattr(datasets_module, "DTD", FakeTorchvisionDataset)
    monkeypatch.setattr(datasets_module, "Flowers102", FakeTorchvisionDataset)


class _WarningRecorder:
    """Stand-in for the datasets logger that records warning messages."""

    def __init__(self):
        self.messages = []

    def warning(self, message, *args):
        self.messages.append(message % args if args else message)


@pytest.fixture
def dataset_warnings(monkeypatch):
    """Capture warnings logged by ``pretrainer.data.datasets``."""
    recorder = _WarningRecorder()
    monkeypatch.setattr(datasets_module, "logger", recorder)
    return recorder


def validation_warnings(recorder):
    return [
        message
        for message in recorder.messages
        if "full test split as validation" in message
    ]


# ------------------------------------------------------------------------ CUB


def test_cub_val_is_the_full_official_test_split(tmp_path):
    dm = CUBDataModule(make_cub_config(make_cub_root(tmp_path)))
    dm.setup()

    assert dm.val_is_test is True
    assert dm.val_indices == dm.test_indices
    assert len(dm.val_dataset) == len(dm.test_dataset) == 20
    assert dm.val_dataset.dataset is dm.test_dataset.dataset


def test_cub_pretraining_uses_the_full_official_train_split(tmp_path):
    dm = CUBDataModule(make_cub_config(make_cub_root(tmp_path)))
    dm.setup()

    assert len(dm.train_dataset) == 20  # full official train: no subsampling
    assert dm.train_dataset.indices == dm.official_train_indices
    assert len(dm.full_train_dataset) == 20
    assert set(dm.train_dataset.indices).isdisjoint(dm.test_indices)


def test_cub_setup_warns_that_validation_is_the_test_split(
    tmp_path, dataset_warnings
):
    CUBDataModule(make_cub_config(make_cub_root(tmp_path))).setup()

    warnings = validation_warnings(dataset_warnings)
    assert len(warnings) == 1
    assert "cub" in warnings[0]


def test_cub_few_shot_subset_is_exact_and_disjoint_from_val_test(tmp_path):
    config = make_cub_config(
        make_cub_root(tmp_path), finetune_per_class=3, stage="finetune"
    )
    dm = CUBDataModule(config)
    dm.setup()
    labels = {
        index: dm.train_dataset.dataset.targets[index]
        for index in dm.official_train_indices
    }

    assert len(dm.few_shot_indices) == 6  # 2 classes x 3 shots
    assert dm.train_dataset.indices == dm.few_shot_indices
    assert set(dm.few_shot_indices) <= set(dm.official_train_indices)
    assert set(counts := few_shot_counts(dm, labels).values()) == {3}
    assert set(dm.few_shot_indices).isdisjoint(dm.test_indices)
    assert set(dm.few_shot_indices).isdisjoint(dm.val_indices)


def test_cub_few_shot_subset_is_deterministic_and_seed_sensitive(tmp_path):
    root = make_cub_root(tmp_path)

    first = CUBDataModule(make_cub_config(root, finetune_per_class=3, subset_seed=17))
    first.setup()
    second = CUBDataModule(make_cub_config(root, finetune_per_class=3, subset_seed=17))
    second.setup()
    other = CUBDataModule(make_cub_config(root, finetune_per_class=3, subset_seed=18))
    other.setup()

    assert first.few_shot_indices == second.few_shot_indices
    assert other.few_shot_indices != first.few_shot_indices


def test_cub_few_shot_takes_all_images_when_a_class_is_short(
    tmp_path, dataset_warnings
):
    root = make_cub_root(tmp_path, num_classes=2, images_per_class=4)
    config = make_cub_config(root, finetune_per_class=5, stage="finetune")
    dm = CUBDataModule(config)
    dm.setup()

    assert dm.few_shot_indices == dm.official_train_indices
    shortfalls = [
        message for message in dataset_warnings.messages if "fewer than" in message
    ]
    assert len(shortfalls) == 1  # one warning for every shortfall


# -------------------------------------------------------- DTD / Flowers102


@pytest.mark.parametrize("dataset", ["dtd", "flowers102"])
def test_torchvision_val_comes_from_the_official_val_split(
    monkeypatch, tmp_path, dataset
):
    patch_torchvision(monkeypatch)
    dm = TorchvisionDataModule(make_config(tmp_path, dataset=dataset))
    dm.setup()

    assert dm.val_is_test is False
    assert dm.val_dataset.dataset.split == "val"
    assert dm.test_dataset.dataset.split == "test"
    assert dm.val_indices == list(range(16))  # full official val split
    assert dm.test_indices == list(range(24))  # full official test split
    assert len(dm.val_dataset) == 16
    assert len(dm.test_dataset) == 24


@pytest.mark.parametrize("dataset", ["dtd", "flowers102"])
def test_torchvision_train_val_test_are_pairwise_disjoint(
    monkeypatch, tmp_path, dataset
):
    patch_torchvision(monkeypatch)
    dm = TorchvisionDataModule(make_config(tmp_path, dataset=dataset))
    dm.setup()

    train_paths = sample_paths(dm.train_dataset.dataset, dm.train_dataset.indices)
    val_paths = sample_paths(dm.val_dataset.dataset, dm.val_dataset.indices)
    test_paths = sample_paths(dm.test_dataset.dataset, dm.test_dataset.indices)
    bank_paths = sample_paths(dm._bank_dataset, dm._bank_indices)

    assert not (train_paths & val_paths)
    assert not (train_paths & test_paths)
    assert not (val_paths & test_paths)
    assert not (bank_paths & val_paths)
    assert not (bank_paths & test_paths)


@pytest.mark.parametrize("dataset", ["dtd", "flowers102"])
def test_torchvision_pretrain_train_set_is_the_full_official_train(
    monkeypatch, tmp_path, dataset
):
    patch_torchvision(monkeypatch)
    dm = TorchvisionDataModule(make_config(tmp_path, dataset=dataset))
    dm.setup()

    assert dm.train_dataset.indices == dm.official_train_indices
    assert len(dm.train_dataset) == 40 == len(dm.full_train_dataset)
    # 4 classes x 2 shots
    assert len(dm.few_shot_indices) == 8


def test_torchvision_few_shot_stage_keeps_val_and_test_intact(
    monkeypatch, tmp_path
):
    patch_torchvision(monkeypatch)
    config = make_config(tmp_path, dataset="dtd", finetune_per_class=2,
                         stage="finetune")
    dm = TorchvisionDataModule(config)
    dm.setup()

    assert dm.train_dataset.indices == dm.few_shot_indices
    assert len(dm.train_dataset) == 8
    assert dm.val_indices == list(range(16))  # full official val, not subsampled
    assert dm.test_indices == list(range(24))  # full official test
    assert len(dm.val_dataset) == 16 and len(dm.test_dataset) == 24


# ---------------------------------------------------------------- CIFAR-100


def test_cifar_val_is_the_full_official_test_split(monkeypatch, tmp_path, dataset_warnings):
    monkeypatch.setattr(datasets_module, "CIFAR100", FakeCIFAR100)
    dm = CIFAR100DataModule(make_cifar_config(tmp_path))
    dm.setup()

    assert dm.val_is_test is True
    assert dm.val_indices == dm.test_indices == list(range(400))
    assert len(dm.val_dataset) == len(dm.test_dataset) == 400
    warnings = validation_warnings(dataset_warnings)
    assert len(warnings) == 1 and "cifar100" in warnings[0]


def test_cifar_pretraining_uses_the_full_official_train_split(monkeypatch, tmp_path):
    monkeypatch.setattr(datasets_module, "CIFAR100", FakeCIFAR100)
    dm = CIFAR100DataModule(make_cifar_config(tmp_path))
    dm.setup()

    assert dm.train_dataset.indices == dm.official_train_indices
    assert len(dm.train_dataset) == 400 == len(dm.full_train_dataset)
    # Train and test are separate split objects, so positional indices are
    # not comparable across them; different objects is the disjointness proof.
    assert dm.train_dataset.dataset is not dm.val_dataset.dataset


def test_cifar_few_shot_subset_is_exact_and_deterministic(monkeypatch, tmp_path):
    monkeypatch.setattr(datasets_module, "CIFAR100", FakeCIFAR100)
    config = make_cifar_config(tmp_path, finetune_per_class=10, stage="finetune")
    dm = CIFAR100DataModule(config)
    dm.setup()
    labels = {
        index: dm.train_dataset.dataset.targets[index]
        for index in dm.official_train_indices
    }

    assert dm.train_dataset.indices == dm.few_shot_indices
    assert len(dm.few_shot_indices) == 40
    assert set(few_shot_counts(dm, labels).values()) == {10}
    assert set(dm.few_shot_indices) <= set(dm.official_train_indices)

    repeat = CIFAR100DataModule(config)
    repeat.setup()
    assert repeat.few_shot_indices == dm.few_shot_indices


# --------------------------------------------------------------------- bank


def test_bank_uses_the_full_official_train_and_excludes_val_test(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(datasets_module, "CIFAR100", FakeCIFAR100)
    dm = CIFAR100DataModule(make_cifar_config(tmp_path))
    dm.setup()

    assert dm._bank_indices == dm.official_train_indices
    assert len(dm.bank_dataloader().dataset) == 400
    # The bank draws from the train split object, so it cannot contain the
    # validation/test images (which live in the test split object).
    assert dm._bank_dataset is not dm.val_dataset.dataset


def test_cub_bank_excludes_val_and_test(tmp_path):
    dm = CUBDataModule(make_cub_config(make_cub_root(tmp_path)))
    dm.setup()

    assert dm._bank_dataset is dm.val_dataset.dataset
    bank = set(dm._bank_indices)
    assert bank == set(dm.official_train_indices)
    assert bank.isdisjoint(dm.val_indices)
    assert bank.isdisjoint(dm.test_indices)


def test_bank_is_independent_of_the_training_stage(monkeypatch, tmp_path):
    monkeypatch.setattr(datasets_module, "CIFAR100", FakeCIFAR100)
    pretrain = CIFAR100DataModule(make_cifar_config(tmp_path))
    finetune = CIFAR100DataModule(
        make_cifar_config(tmp_path, finetune_per_class=3, stage="finetune")
    )
    pretrain.setup()
    finetune.setup()

    assert pretrain._bank_indices == finetune._bank_indices
    # The bank is the full official train; the few-shot subset is inside it.
    assert set(finetune.few_shot_indices) <= set(finetune._bank_indices)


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


def test_finetune_subset_draws_from_the_official_train_indices():
    labels = [class_label for class_label in range(3) for _ in range(10)]
    official_train = [0, 4, 7, 10, 14, 17, 20, 24, 27]  # sparse official indices

    kept = finetune_subset(labels, official_train, 2, seed=5)

    assert len(kept) == 6
    assert set(kept) <= set(official_train)
    assert kept == sorted(kept)
    for class_label in range(3):
        assert sum(labels[index] == class_label for index in kept) == 2
    assert finetune_subset(labels, official_train, 2, seed=5) == kept
    assert finetune_subset(labels, official_train, 2, seed=6) != kept


def test_finetune_subset_rejects_missing_or_nonpositive_caps():
    labels = [0, 1]
    for per_class in (None, 0, -2):
        with pytest.raises(ValueError, match="finetune_per_class"):
            finetune_subset(labels, list(range(len(labels))), per_class, seed=1)


def test_finetune_stage_with_null_cap_uses_the_full_train_split(tmp_path):
    """``finetune_per_class: null`` finetunes on the full official train split."""
    config = make_cub_config(
        make_cub_root(tmp_path), finetune_per_class=None, stage="finetune"
    )
    dm = CUBDataModule(config)
    dm.setup()

    assert dm.few_shot_indices == dm.official_train_indices
    assert len(dm.train_dataset) == len(dm.full_train_dataset)


def test_cifar_finetune_stage_with_null_cap_uses_the_full_train_split(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(datasets_module, "CIFAR100", FakeCIFAR100)
    config = make_cifar_config(tmp_path, finetune_per_class=None, stage="finetune")
    dm = CIFAR100DataModule(config)
    dm.setup()

    assert dm.train_dataset.indices == dm.official_train_indices
    assert len(dm.train_dataset) == 400 == len(dm.full_train_dataset)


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
