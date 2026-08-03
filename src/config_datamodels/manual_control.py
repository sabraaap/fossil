from typing import Literal

from src.type_aliases import EnvSpec
from src.utils import PydanticBaseModel


class ManualControlConfig(PydanticBaseModel):
    env_spec: EnvSpec
    seed: int | None
    record: bool
    speed: float
    save_log: bool
    intermediate_rewards: bool | Literal["subgoal_success", "action_failure"]
    random_feedback: bool | Literal["english", "lorem"]
    random_prob: float
