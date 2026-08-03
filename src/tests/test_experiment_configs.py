import hashlib
from copy import deepcopy

import numpy as np
import pytest

from babyai_xgen.custom_levels import CustomLevel
from src.experiment_configs import train_configs
from src.experiment_registry import CONFIG_MAPPING, CONFIG_NAMES

PUBLISHED_CONFIG_NAMES = (
    "Default",
    "GoToSimilarDistsUniqueGoalStrictlyColorType",
    "GoToSimilarDistsUniqueGoalStrictlyOnlyColor",
    "PickupSimilarDistsUniqueGoalStrictlyColorType",
    "PickupSimilarDistsUniqueGoalStrictlyOnlyColor",
    "PutNextSimilarDistsUniqueGoalStrictlyColorType",
    "PutNextSimilarDistsUniqueGoalStrictlyOnlyColor",
    "GoToSimilarDistsUniqueGoalStrictlyLoc",
    "PickupSimilarDistsUniqueGoalStrictlyLoc",
    "PutNextSimilarDistsUniqueGoalStrictlyLoc",
    "PickupS12",
    "PickupEasySeqAnd",
    "PickupEasySeqBefore",
    "PickupEasySeqAfter",
    "Pickup",
    "PickupMaze1X2",
    "PickupMaze2X2",
    "PickupMaze1X2Blocked",
    "PickupMaze2X2Blocked",
    "PickupMaze1X2DoorsClosed",
    "PickupMaze2X2DoorsClosed",
    "PickupMaze1X2DoorsLocked",
    "PickupMaze2X2DoorsLocked",
    "GoToSimilarDistsUniqueGoalStrictlyColorTypeOOD",
    "GoToSimilarDistsUniqueGoalStrictlyOnlyColorOOD",
    "PickupSimilarDistsUniqueGoalStrictlyColorTypeOOD",
    "PickupSimilarDistsUniqueGoalStrictlyOnlyColorOOD",
    "PutNextSimilarDistsUniqueGoalStrictlyColorTypeOOD1",
    "PutNextSimilarDistsUniqueGoalStrictlyColorTypeOOD2",
    "PutNextSimilarDistsUniqueGoalStrictlyOnlyColorOOD1",
    "PutNextSimilarDistsUniqueGoalStrictlyOnlyColorOOD2",
    "GoToSimilarDistsUniqueGoalStrictlyLocOOD",
    "PickupSimilarDistsUniqueGoalStrictlyLocOOD",
    "PutNextSimilarDistsUniqueGoalStrictlyLocOOD",
    "PutNextSimilarDistsUniqueGoalStrictlyLocOOD2",
    "GoToEasySeqAndSimilarDistsUniqueGoalStrictlyLocMultipleLocs",
    "PickupEasySeqAndSimilarDistsUniqueGoalStrictlyLocMultipleLocs",
    "PutNextSimilarDistsUniqueGoalStrictlyLocMultipleLocs",
    "PutNextEasySeqAndSimilarDistsUniqueGoalStrictlyLocMultipleLocs",
    "PickupMediumSeqBefore",
    "PickupMediumSeqAfter",
    "PickupN16",
    "PickupMaze2X3",
    "PickupMaze3X3",
    "PickupMaze2X3Blocked",
    "PickupMaze3X3Blocked",
    "PickupMaze2X3DoorsClosed",
    "PickupMaze3X3DoorsClosed",
    "PickupMaze2X3DoorsLocked",
    "PickupMaze3X3DoorsLocked",
    "PickupMaze1X2DoorsLockedBlocked",
    "PickupMaze2X2DoorsLockedBlocked",
)


def _environment_fingerprint(config: dict, seed: int) -> str:
    env = CustomLevel(**deepcopy(config), render_mode="rgb_array")
    obs, _ = env.reset(seed=seed)
    digest = hashlib.sha256()

    metadata = (
        env.mission,
        tuple(env.agent_pos),
        int(env.agent_dir),
        int(env.max_steps),
        int(env.action_space.n),
    )
    for value in metadata:
        digest.update(repr(value).encode())
        digest.update(b"\0")

    for value in (env.grid.encode(), obs["image"]):
        array = np.ascontiguousarray(value)
        digest.update(str(array.shape).encode())
        digest.update(array.dtype.str.encode())
        digest.update(array.tobytes())

    return digest.hexdigest()


@pytest.mark.parametrize(
    ("name", "config"),
    [(name, config) for name, config in CONFIG_MAPPING.items() if name != "Default"],
)
def test_named_experiment_config_instantiates(name: str, config: dict) -> None:
    assert config["duplicate_goals"] is False, name
    env = CustomLevel(**deepcopy(config))
    env.reset(seed=0)
    assert env.mission


def test_published_task_ids_are_stable() -> None:
    assert tuple(CONFIG_NAMES) == PUBLISHED_CONFIG_NAMES


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        (
            train_configs.GoToSimilarDistsUniqueGoalStrictlyColorType,
            "a15f9978507277a965e4b869ba852585b56c405c53f8666adf4bd74a50451e40",
        ),
        (
            train_configs.PickupSimilarDistsUniqueGoalStrictlyColorType,
            "61e891d2f92e47c3fed9968fdb560e4cbcb1bde6191351de562772d3d131aa6b",
        ),
        (
            train_configs.PutNextSimilarDistsUniqueGoalStrictlyColorType,
            "3692a111625bd256b34c9af86abd5cf58fcdcc290680ce711b8fb11e842fad06",
        ),
    ],
)
def test_published_environment_contract(config: dict, expected: str) -> None:
    assert _environment_fingerprint(config, seed=0) == expected
