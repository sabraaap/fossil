from typing import Literal

from src.type_aliases import RQ, EnvSpec
from src.utils import PydanticBaseModel


class PreprocessConfig(PydanticBaseModel):
    # Data params
    # -------------
    env_spec: EnvSpec
    num_train_seeds: int
    eps_per_seed: int
    max_shard_size: str
    context: int | bool
    delete_local_after_upload: bool

    # Preprocessing params
    # --------------------
    text_encoder_type: Literal["sentence-transformer-pretrained", "t5-pretrained"]
    image_encoder_type: Literal[
        "cnn-scratch",
        "dinov2cls-pretrained",
        "dinov2patches-pretrained",
        "resnet-pretrained",
    ]

    # Model params
    # ------------
    hidden_size: int
    rq: RQ | None = None
