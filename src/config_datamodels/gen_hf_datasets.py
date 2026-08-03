from src.type_aliases import RQ, EnvSpec
from src.utils import PydanticBaseModel


class HFDatasetConfig(PydanticBaseModel):
    # Data params
    # -----------
    env_spec: EnvSpec
    num_train_seeds: int
    eps_per_seed: int
    val_split: float
    max_shard_size: str
    context: int | bool
    delete_local_after_upload: bool

    # Model params
    # ------------
    rq: RQ | None
