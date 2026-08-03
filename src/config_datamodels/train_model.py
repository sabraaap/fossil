from typing import Literal

from src.type_aliases import RQ, EnvSpec, ExperimentType, TransformerAlgorithm
from src.utils import PydanticBaseModel


class TransformerTrainingConfig(PydanticBaseModel):
    # Logging params
    # ---------------
    wandb_logger: bool
    log_model: Literal["all"] | bool
    save_last: bool
    save_best: bool
    log_interval: int
    val_interval: float
    save_interval: int
    experiment_type: ExperimentType
    experiment_name: str

    # Data params
    # --------------
    env_spec: EnvSpec
    num_train_seeds: int
    eps_per_seed: int
    context: int | bool
    overfit: bool
    test: bool
    include_failed_eps: bool
    only_bot: bool
    no_bot: bool
    only_some_rand: bool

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
    use_mission: bool
    repeat_mission: bool
    use_rtgs: bool
    use_intermediate_rewards: bool | Literal["action_failure", "subgoal_success", "all"]
    discount_rewards: bool
    normalise_rewards: bool
    discount_rtgs: bool
    use_rule_feedback: bool
    use_task_feedback: bool
    use_instructions: bool
    use_image_loss: bool
    image_loss_similarity_based: bool
    use_feedback_loss: bool
    feedback_loss_similarity_based: bool
    use_reward_loss: bool
    reward_loss_ordinal: bool
    reward_loss_two_hot: bool
    learn_coeffs_multi_loss: bool
    decoder_embed_positions: bool
    obs_conditioning_order: Literal["img_obs_first", "feedback_first"]
    project_images_llava_style: bool
    hidden_size: int
    n_layer: int
    n_head: int
    rq: RQ | None

    # Training
    # --------
    algo: TransformerAlgorithm
    epochs: int
    batch_size: int
    lr: float
    lr_warmup: bool
    warmup_ratio: float
    lr_decay: bool
    weight_decay: float
    gradient_clip_val: float
    output_attentions: bool

    # Evaluation
    # ----------
    done_success_verification: bool
