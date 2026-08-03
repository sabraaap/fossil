from typing import Literal

from src.experiment_configs import ood_configs, train_configs
from src.type_aliases import RQ, EnvSpec

CONFIG_OOD_MAPPING = {
    name: obj for name, obj in vars(ood_configs).items() if "__" not in name and name != "Dict"
}

CONFIG_TRAIN_MAPPING = {
    name: obj for name, obj in vars(train_configs).items() if "__" not in name and name != "Dict"
}

CONFIG_MAPPING = {"Default": {}, **CONFIG_TRAIN_MAPPING, **CONFIG_OOD_MAPPING}
CONFIG_NAMES = [
    "Default",
    *CONFIG_TRAIN_MAPPING,
    *CONFIG_OOD_MAPPING,
]
CONFIG_ID_LOOKUP = {task: i for i, task in enumerate(CONFIG_NAMES)}

RQ_CONFIG_NAMES: dict[RQ, dict[Literal["train", "test"], list[EnvSpec]]] = {
    "RQ_1_1": {
        "train": [
            "GoToSimilarDistsUniqueGoalStrictlyColorType",
            "PickupSimilarDistsUniqueGoalStrictlyColorType",
            "PutNextSimilarDistsUniqueGoalStrictlyColorType",
        ],
        "test": [
            "GoToSimilarDistsUniqueGoalStrictlyColorTypeOOD",
            "PickupSimilarDistsUniqueGoalStrictlyColorTypeOOD",
            "PutNextSimilarDistsUniqueGoalStrictlyColorTypeOOD1",
            "PutNextSimilarDistsUniqueGoalStrictlyColorTypeOOD2",
        ],
    },
    "RQ_1_2": {
        "train": [
            "GoToSimilarDistsUniqueGoalStrictlyOnlyColor",
            "PickupSimilarDistsUniqueGoalStrictlyOnlyColor",
            "PutNextSimilarDistsUniqueGoalStrictlyOnlyColor",
        ],
        "test": [
            "GoToSimilarDistsUniqueGoalStrictlyOnlyColorOOD",
            "PickupSimilarDistsUniqueGoalStrictlyOnlyColorOOD",
            "PutNextSimilarDistsUniqueGoalStrictlyOnlyColorOOD1",
            "PutNextSimilarDistsUniqueGoalStrictlyOnlyColorOOD2",
        ],
    },
    "RQ_2A": {
        "train": [
            "GoToSimilarDistsUniqueGoalStrictlyLoc",
            "PickupSimilarDistsUniqueGoalStrictlyLoc",
            "PutNextSimilarDistsUniqueGoalStrictlyLoc",
        ],
        "test": [
            # * Unseed location
            "GoToSimilarDistsUniqueGoalStrictlyLocOOD",
            "PickupSimilarDistsUniqueGoalStrictlyLocOOD",
            "PutNextSimilarDistsUniqueGoalStrictlyLocOOD",
            "PutNextSimilarDistsUniqueGoalStrictlyLocOOD2",
            # * Multiple locations
            "GoToEasySeqAndSimilarDistsUniqueGoalStrictlyLocMultipleLocs",
            "PickupEasySeqAndSimilarDistsUniqueGoalStrictlyLocMultipleLocs",
            "PutNextSimilarDistsUniqueGoalStrictlyLocMultipleLocs",
            "PutNextEasySeqAndSimilarDistsUniqueGoalStrictlyLocMultipleLocs",
        ],
    },
    "RQ_2B": {
        "train": [
            "PickupS12",
            "PickupEasySeqAnd",
            "PickupEasySeqBefore",
            "PickupEasySeqAfter",
        ],
        "test": [
            "PickupMediumSeqBefore",
            "PickupMediumSeqAfter",
        ],
    },
    "RQ_3": {
        "train": [
            "Pickup",
            # * max door per room: 1
            "PickupMaze1X2",
            "PickupMaze1X2Blocked",
            "PickupMaze1X2DoorsClosed",
            "PickupMaze1X2DoorsLocked",
            # * max door per room: 2
            "PickupMaze2X2",
            "PickupMaze2X2Blocked",
            "PickupMaze2X2DoorsClosed",
            "PickupMaze2X2DoorsLocked",
        ],
        "test": [
            # * Unseen density of distractors
            "PickupN16",
            # * Unseen number of max doors per room - 3
            "PickupMaze2X3",
            "PickupMaze2X3Blocked",
            "PickupMaze2X3DoorsClosed",
            "PickupMaze2X3DoorsLocked",
            # * Unseen number of max doors per room - 4
            "PickupMaze3X3",
            "PickupMaze3X3Blocked",
            "PickupMaze3X3DoorsClosed",
            "PickupMaze3X3DoorsLocked",
            # * Unseen combination of locked and blocked doors
            "PickupMaze1X2DoorsLockedBlocked",
            "PickupMaze2X2DoorsLockedBlocked",
        ],
    },
}
