"""Naming and checkpoint helpers shared by training and evaluation entry points."""

import re
from pathlib import Path

CANONICAL_TRAIN_SEEDS = 4096
SEEDS_PER_K = 1024
MAX_WANDB_RUN_NAME_LENGTH = 100
_VALIDATION_LOSS = re.compile(
    r"val_loss(?:\(actions\))?=([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"
)


def effective_train_seeds(num_train_seeds: int) -> int:
    """Return the per-environment seed count used in historical run names."""
    if num_train_seeds <= 0:
        raise ValueError("num_train_seeds must be positive")
    if num_train_seeds > CANONICAL_TRAIN_SEEDS and num_train_seeds % 3 == 0:
        return num_train_seeds // 3
    return num_train_seeds


def dataset_size_label(num_train_seeds: int) -> str | None:
    """Format a stable run-name label, omitting the canonical 4096-seed case."""
    effective_seeds = effective_train_seeds(num_train_seeds)
    if effective_seeds == CANONICAL_TRAIN_SEEDS:
        return None
    if effective_seeds >= SEEDS_PER_K and effective_seeds % SEEDS_PER_K == 0:
        return f"{effective_seeds // SEEDS_PER_K}k"
    return str(effective_seeds)


def build_wandb_run_name(
    experiment_type: str,
    experiment_name: str,
    num_train_seeds: int,
    rq: str | None,
) -> str:
    """Build the common W&B run name used by training and evaluation."""
    if not experiment_name:
        raise ValueError("experiment_name must be set")

    parts = [experiment_type, experiment_name]
    size_label = dataset_size_label(num_train_seeds)
    if size_label is not None:
        parts.append(size_label)
    if rq is not None:
        parts.append(rq)

    run_name = "-".join(parts)
    if len(run_name) > MAX_WANDB_RUN_NAME_LENGTH:
        raise ValueError("W&B run name exceeds 100 characters")
    return run_name


def _validation_loss(checkpoint_path: Path) -> float | None:
    match = _VALIDATION_LOSS.search(checkpoint_path.name)
    return float(match.group(1)) if match is not None else None


def find_local_checkpoint(
    checkpoint_root: Path,
    wandb_run_name: str,
    *,
    use_best_model: bool,
) -> Path | None:
    """Select the latest last-checkpoint or the checkpoint with lowest validation loss."""
    checkpoint_dir = checkpoint_root / wandb_run_name
    if not checkpoint_dir.is_dir():
        return None

    if not use_best_model:
        last_checkpoints = list(checkpoint_dir.glob("last*.ckpt"))
        return max(last_checkpoints, key=lambda path: path.stat().st_mtime, default=None)

    candidates = [
        path for path in checkpoint_dir.glob("*.ckpt") if not path.name.startswith("last")
    ]
    if not candidates:
        return None

    candidates_with_loss = [
        (path, loss) for path in candidates if (loss := _validation_loss(path)) is not None
    ]
    if not candidates_with_loss:
        if len(candidates) == 1:
            return candidates[0]
        raise ValueError(
            f"Cannot choose the best checkpoint in {checkpoint_dir}: filenames do not contain val_loss"
        )

    return min(
        candidates_with_loss,
        key=lambda item: (item[1], -item[0].stat().st_mtime),
    )[0]
