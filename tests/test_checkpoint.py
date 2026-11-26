"""Tests for the checkpoint path helpers."""

from pretrainer.utils.run import (
    checkpoint_dir,
    latest_run_version,
    next_run_version,
    resolve_checkpoint,
    resolve_version,
    run_dir,
)


def make_config(output_dir, **overrides):
    """Build a minimal configuration mapping with a merged output directory."""
    return {"output_dir": str(output_dir), "checkpoint": {"save_top_k": 1, **overrides}}


def test_checkpoint_dir_is_derived_from_the_output_dir(tmp_path):
    assert checkpoint_dir(make_config(tmp_path / "run")) == tmp_path / "run" / "checkpoints"


def test_resolve_checkpoint_prefers_last_ckpt(tmp_path):
    checkpoint_path = tmp_path / "checkpoints"
    checkpoint_path.mkdir()
    (checkpoint_path / "epoch=01.ckpt").touch()
    last = checkpoint_path / "last.ckpt"
    last.touch()

    assert resolve_checkpoint(make_config(tmp_path)) == last


def test_resolve_checkpoint_falls_back_to_the_newest_epoch_ckpt(tmp_path):
    checkpoint_path = tmp_path / "checkpoints"
    checkpoint_path.mkdir()
    (checkpoint_path / "epoch=01.ckpt").touch()
    (checkpoint_path / "epoch=02.ckpt").touch()

    assert resolve_checkpoint(make_config(tmp_path)) == checkpoint_path / "epoch=02.ckpt"


def test_resolve_checkpoint_prefers_the_newest_version(tmp_path):
    older = tmp_path / "version_1" / "checkpoints"
    newer = tmp_path / "version_3" / "checkpoints"
    older.mkdir(parents=True)
    newer.mkdir(parents=True)
    (older / "last.ckpt").touch()
    (newer / "epoch=02.ckpt").touch()

    assert resolve_checkpoint(make_config(tmp_path)) == newer / "epoch=02.ckpt"


def test_resolve_checkpoint_falls_back_to_legacy_layout(tmp_path):
    legacy = tmp_path / "checkpoints"
    legacy.mkdir()
    last = legacy / "last.ckpt"
    last.touch()

    assert resolve_checkpoint(make_config(tmp_path)) == last


def test_resolve_checkpoint_raises_without_checkpoints(tmp_path):
    import pytest

    with pytest.raises(FileNotFoundError, match="No checkpoint found"):
        resolve_checkpoint(make_config(tmp_path))


def test_run_version_allocation_and_reuse(tmp_path):
    assert next_run_version(tmp_path) == 0
    assert latest_run_version(tmp_path) == 0

    config = make_config(tmp_path)
    assert resolve_version(config, allocate=True) == 0
    assert run_dir(config, 0) == tmp_path / "version_0"

    (tmp_path / "version_0").mkdir()
    (tmp_path / "version_2").mkdir()
    assert next_run_version(tmp_path) == 3
    assert latest_run_version(tmp_path) == 2
    assert resolve_version(config) == 2


def test_explicit_version_overrides_allocation(tmp_path):
    config = {"output_dir": str(tmp_path), "run": {"version": 7}}

    assert resolve_version(config, allocate=True) == 7
    assert run_dir(config) == tmp_path / "version_7"
