from src.type_aliases import RQ, EnvSpec
from src.utils import PydanticBaseModel


class GenEpisodesConfig(PydanticBaseModel):
    # Data params
    # -----------
    env_spec: EnvSpec
    num_train_seeds: int
    eps_per_seed: int
    record_video: bool
    overwrite_existing_dirs: bool

    # Model params
    # ------------
    rq: RQ | None

    # Evaluation params
    # -----------------
    done_success_verification: bool
