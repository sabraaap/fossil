import os
from pathlib import Path

import pytest

from src.run_management import (
    build_wandb_run_name,
    dataset_size_label,
    effective_train_seeds,
    find_local_checkpoint,
)


@pytest.mark.parametrize(
    ("seed_count", "expected"),
    [(4096, 4096), (12288, 4096), (2048, 2048), (6144, 2048), (512, 512)],
)
def test_effective_train_seeds(seed_count: int, expected: int) -> None:
    assert effective_train_seeds(seed_count) == expected


@pytest.mark.parametrize(
    ("seed_count", "expected"),
    [(4096, None), (12288, None), (2048, "2k"), (6144, "2k"), (512, "512")],
)
def test_dataset_size_label(seed_count: int, expected: str | None) -> None:
    assert dataset_size_label(seed_count) == expected


def test_build_wandb_run_name() -> None:
    assert (
        build_wandb_run_name("baseline", "dt-base", 2048, "RQ_1_1") == "baseline-dt-base-2k-RQ_1_1"
    )


def test_build_wandb_run_name_requires_experiment_name() -> None:
    with pytest.raises(ValueError, match="experiment_name"):
        build_wandb_run_name("test", "", 4096, None)


def test_find_best_local_checkpoint(tmp_path: Path) -> None:
    checkpoint_dir = tmp_path / "run"
    checkpoint_dir.mkdir()
    worse = checkpoint_dir / "epoch=01-step=010-val_loss=1.5000.ckpt"
    best = checkpoint_dir / "epoch=02-step=020-val_loss=1.2500.ckpt"
    worse.touch()
    best.touch()
    (checkpoint_dir / "last.ckpt").touch()

    assert find_local_checkpoint(tmp_path, "run", use_best_model=True) == best


def test_find_latest_last_checkpoint(tmp_path: Path) -> None:
    checkpoint_dir = tmp_path / "run"
    checkpoint_dir.mkdir()
    old = checkpoint_dir / "last.ckpt"
    latest = checkpoint_dir / "last-v1.ckpt"
    old.touch()
    latest.touch()
    os.utime(old, (1, 1))
    os.utime(latest, (2, 2))

    assert find_local_checkpoint(tmp_path, "run", use_best_model=False) == latest


def test_find_local_checkpoint_returns_none_for_missing_run(tmp_path: Path) -> None:
    assert find_local_checkpoint(tmp_path, "missing", use_best_model=True) is None
