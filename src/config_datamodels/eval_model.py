from typing import Literal

from src.type_aliases import RQ, EnvSpec, ExperimentType, TransformerAlgorithm
from src.utils import PydanticBaseModel


class TransformerEvalModelConfig(PydanticBaseModel):
    # Logging params
    # ---------------
    wandb_logger: bool
    log_model: Literal["all"] | bool
    save_last: bool
    save_best: bool
    log_interval: int
    save_interval: int
    experiment_type: ExperimentType
    experiment_name: str

    # Data params
    # --------------
    env_spec: EnvSpec
    num_train_seeds: int
    overwrite_existing_dirs: bool
    delete_local_after_upload: bool
    val_split: float
    max_shard_size: str
    context: int
    overfit: bool

    # Preprocessing params
    # -------------------
    text_encoder_type: Literal["sentence-transformer-pretrained", "t5-pretrained"]
    image_encoder_type: Literal[
        "cnn-scratch",
        "dinov2cls-pretrained",
        "dinov2patches-pretrained",
        "resnet-pretrained",
    ]

    # Model params
    # ------------
    decoder_type: Literal["standard-dt", "llama", "gpt2"]
    use_flash_attention: bool
    use_rtgs: bool
    use_intermediate_rewards: bool | Literal["action_failure", "subgoal_success", "all"]
    discount_rewards: bool
    discount_rtgs: bool
    use_rule_feedback: bool
    use_task_feedback: bool
    use_instructions: bool
    decoder_embed_positions: bool
    obs_conditioning_order: Literal["image_first", "feedback_first"]
    project_images_llava_style: bool
    hidden_size: int
    n_layer: int
    n_head: int
    rq: RQ | None

    # Training
    # --------
    algo: TransformerAlgorithm

    # Evaluation params
    # -----------------
    num_test_seeds: int
    target_return: float
    test_with_mission: bool
    test_with_repeat_mission: bool
    test_with_rule_feedback: bool
    test_with_task_feedback: bool
    test_with_instructions: bool
    temperature: float | None
    topk: int | None
    use_best_model: bool
    random_feedback: bool | Literal["english", "lorem"]
    replace_only: bool
    random_prob: float
    sticky_action_prob: float
    random_action_prob: float
    strict_success_verification: bool
    done_success_verification: bool
    attempts: int
    save_episode_data: bool


class NonNeuralEvalModelConfig(PydanticBaseModel):
    # Data params
    # --------------
    env_spec: EnvSpec
    num_train_seeds: int

    # Model params
    # ------------
    rq: RQ | None

    # Evaluation params
    # -----------------
    num_test_seeds: int
