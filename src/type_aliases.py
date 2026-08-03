from typing import Literal, TypeAlias

import numpy as np
import torch
from minigrid.core.world_object import Ball, Box, Door, Floor, Key, Wall
from minigrid.envs.babyai.core.verifier import (
    ActionInstr,
    GoToInstr,
    OpenInstr,
    PickupInstr,
    PutNextInstr,
    SeqInstr,
)

# Episode data
# ------------

Mission: TypeAlias = str
Step: TypeAlias = int
ImgObs: TypeAlias = np.ndarray | torch.Tensor
TFlag: TypeAlias = int
Reward: TypeAlias = float
Rtg: TypeAlias = float
Action: TypeAlias = int
Embedding: TypeAlias = np.ndarray | torch.Tensor
Mask: TypeAlias = np.ndarray | torch.Tensor | list[bool]

# BabyAI cells
# ------------

WorldObject: TypeAlias = Ball | Box | Door | Floor | Key | Wall
PortableObject: TypeAlias = Ball | Box | Key
Instruction: TypeAlias = (
    ActionInstr | GoToInstr | OpenInstr | PickupInstr | PutNextInstr | SeqInstr
)

# Mission strings
# ---------------
Article: TypeAlias = Literal["a", "the"]
Color: TypeAlias = Literal["blue", "green", "purple", "red", "yellow"]

# Feedback strings
# ----------------
CompletionLevel: TypeAlias = Literal["", "a part of "]

# BabyAI environments
# ----------------
EnvSpec: TypeAlias = Literal[
    "Default",
    # RQ_1_1
    "GoToSimilarDistsUniqueGoalStrictlyColorType",
    "PickupSimilarDistsUniqueGoalStrictlyColorType",
    "PutNextSimilarDistsUniqueGoalStrictlyColorType",
    "GoToSimilarDistsUniqueGoalStrictlyColorTypeOOD",
    "PickupSimilarDistsUniqueGoalStrictlyColorTypeOOD",
    "PutNextSimilarDistsUniqueGoalStrictlyColorTypeOOD1",
    "PutNextSimilarDistsUniqueGoalStrictlyColorTypeOOD2",
    # RQ_1_2
    "GoToSimilarDistsUniqueGoalStrictlyOnlyColor",
    "PickupSimilarDistsUniqueGoalStrictlyOnlyColor",
    "PutNextSimilarDistsUniqueGoalStrictlyOnlyColor",
    "GoToSimilarDistsUniqueGoalStrictlyOnlyColorOOD",
    "PickupSimilarDistsUniqueGoalStrictlyOnlyColorOOD",
    "PutNextSimilarDistsUniqueGoalStrictlyOnlyColorOOD1",
    "PutNextSimilarDistsUniqueGoalStrictlyOnlyColorOOD2",
    # RQ_2A
    "GoToSimilarDistsUniqueGoalStrictlyLoc",
    "PickupSimilarDistsUniqueGoalStrictlyLoc",
    "PutNextSimilarDistsUniqueGoalStrictlyLoc",
    "GoToSimilarDistsUniqueGoalStrictlyLocOOD",
    "PickupSimilarDistsUniqueGoalStrictlyLocOOD",
    "PutNextSimilarDistsUniqueGoalStrictlyLocOOD",
    "PutNextSimilarDistsUniqueGoalStrictlyLocOOD2",
    "GoToEasySeqAndSimilarDistsUniqueGoalStrictlyLocMultipleLocs",
    "PickupEasySeqAndSimilarDistsUniqueGoalStrictlyLocMultipleLocs",
    "PutNextSimilarDistsUniqueGoalStrictlyLocMultipleLocs",
    "PutNextEasySeqAndSimilarDistsUniqueGoalStrictlyLocMultipleLocs",
    # RQ_2B
    "PickupEasySeqAnd",
    "PickupEasySeqBefore",
    "PickupEasySeqAfter",
    "PickupMediumSeqBefore",
    "PickupMediumSeqAfter",
    # RQ_3
    "Pickup",
    "PickupMaze1X2",
    "PickupMaze2X2",
    "PickupMaze1X2Blocked",
    "PickupMaze2X2Blocked",
    "PickupMaze1X2DoorsClosed",
    "PickupMaze2X2DoorsClosed",
    "PickupMaze1X2DoorsLocked",
    "PickupMaze2X2DoorsLocked",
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
]

# Dataset processing
# ------------------

DatasetStage: TypeAlias = Literal["raw", "preprocessed", "subepisodes"]
GenerationMode: TypeAlias = Literal[
    "bot",
    "bot_random",
    "bot_random_2",
    "random_failure",
    "eval",
    "eval-top2",
    "eval-top3",
    "eval-0.7temp",
    "eval-0.8temp",
    "eval-0.9temp",
    "eval-1.0temp",
    "eval-1.1temp",
    "eval-topk2-0.7temp",
    "eval-topk2-0.8temp",
    "eval-topk2-0.9temp",
    "eval-topk2-1.0temp",
    "eval-topk2-1.1temp",
    "eval-topk3-0.7temp",
    "eval-topk3-0.8temp",
    "eval-topk3-0.9temp",
    "eval-topk3-1.0temp",
    "eval-topk3-1.1temp",
]

# Experiments
# -----------
ExperimentType: TypeAlias = Literal["test", "ablation", "baseline", "variant", "overfit", "sweep"]
RQ: TypeAlias = Literal[
    "RQ_1_1",
    "RQ_1_2",
    "RQ_2A",
    "RQ_2B",
    "RQ_3"
]

# Algorithms
# ----------
TransformerAlgorithm: TypeAlias = Literal["dt", "bc"]
RLAlgorithm: TypeAlias = Literal["a2c", "ppo"]

# Other
# -----
Device: TypeAlias = Literal["cpu", "gpu", "cuda", "mps"]
FeedbackModel: TypeAlias = Literal["gemini25"]
