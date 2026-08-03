import time
from functools import partial
from typing import TYPE_CHECKING, cast

import hydra
import loguru
import torch
from dotenv import load_dotenv
from lightning import Trainer, seed_everything
from lightning.pytorch.callbacks import (
    EarlyStopping,
    LearningRateMonitor,
    ModelCheckpoint,
)
from lightning.pytorch.loggers import WandbLogger
from omegaconf import DictConfig
from transformers.utils import is_flash_attn_2_available

from src.config_datamodels.train_model import TransformerTrainingConfig
from src.datamodules import EpisodeDataModule
from src.encoders import image_encoders, text_encoders
from src.experiment_registry import RQ_CONFIG_NAMES
from src.hf_datasets import download_hf_dataset
from src.run_management import build_wandb_run_name
from src.settings import settings
from src.transformer_models import TransformerPolicy, decoder_configs, decoders
from src.type_aliases import EnvSpec
from src.utils import (
    DEVICE as device,
    get_max_episode_steps,
    get_num_actions,
    get_obs_space,
    make_lr_scheduler,
    maybe_convert_str_None,
)

if TYPE_CHECKING:
    from collections.abc import Callable

load_dotenv()


@hydra.main(
    version_base=None,
    config_path="../../config/hydra",
    config_name="transformer_config",
)
def train_transformer_model(cfg: DictConfig) -> None:
    seed_everything(settings.global_seed, workers=True)

    torch.set_float32_matmul_precision("high")

    cfg = maybe_convert_str_None(cfg)
    config = TransformerTrainingConfig(
        **cfg.logging,
        **cfg.data,
        **cfg.preprocessing,
        **cfg.training,
        **cfg.model,
        **cfg.evaluation,
    )

    # Checks
    # ------

    assert not (config.overfit and config.test), "Cannot overfit and test at the same time"

    assert not (
        config.use_instructions and config.use_rule_feedback
    ), "Instructions should not be used in conjunction with feedback"
    assert not (
        config.use_instructions and config.use_task_feedback
    ), "Instructions should not be used in conjunction with feedback"

    if config.use_intermediate_rewards in ["subgoal_success", "all"]:
        assert (
            config.use_task_feedback
            or config.experiment_type == "baseline"
            or config.use_instructions
        ), "Only variants trained on task feedback or baselines can be trained on the dense rewards corresponding to subgoal successes"

    if (
        config.use_intermediate_rewards == "action_failure"
        and config.experiment_type != "baseline"
    ):
        assert config.use_rule_feedback, "Only models trained on rule feedback can be trained on the dense rewards corresponding to action failures"

    if config.use_intermediate_rewards == "all" and config.experiment_type != "baseline":
        assert (
            config.use_task_feedback and config.use_rule_feedback
        ), "Only models trained on both feedback types can be trained on the dense rewards corresponding to both feedback types"

    if config.use_feedback_loss:
        assert (
            config.use_rule_feedback or config.use_task_feedback
        ), "Feedback loss can only be used if feedback is used"

    if config.use_reward_loss:
        assert config.use_rtgs, "Reward loss can only be used in return-conditioned models"

    # Device
    # ------

    loguru.logger.info(f"Device: {device}")

    # Data
    # ----

    if config.overfit:
        loguru.logger.warning("Overfitting mode is enabled.")

    if config.test:
        loguru.logger.warning("Test mode is enabled.")

    dataset_constructor_base = partial(
        download_hf_dataset,
        num_train_seeds=config.num_train_seeds,
        eps_per_seed=config.eps_per_seed,
        dataset_stage="preprocessed",
        context_length=config.context,
        text_encoder_type=config.text_encoder_type,
        image_encoder_type=config.image_encoder_type,
        token=settings.hf_token,
    )

    dataset_constructors: list[Callable] = []
    if config.rq is None:
        env_specs = cast(list[str], [config.env_spec])
    else:
        env_specs = RQ_CONFIG_NAMES[config.rq]["train"]

    is_variant = config.use_rule_feedback or config.use_task_feedback

    generation_modes = ["bot", "bot_random", "bot_random_2", "random_failure"]
    for env_spec in env_specs:
        for generation_mode in generation_modes:
            # * For the BC models, we only train on successful episodes
            if config.algo == "bc" and "failure" in generation_mode:
                continue
            # * For DT models, we optionally only train on successful episodes
            if not config.include_failed_eps and "failure" in generation_mode:
                continue
            # * Optionally, we can train only on the fully bot-generated episodes for the BC models
            if config.only_bot and ("random" in generation_mode or "failure" in generation_mode):
                continue
            # * Optionally, we only include the bot-random episodes with fewer random actions
            if config.only_some_rand and "random_2" in generation_mode:
                continue
            # * For DT models, we optionally do not train on bot-only generated episodes
            if config.no_bot and generation_mode == "bot":
                continue
            # * When overfitting, we use the bot-random episodes for the BC variants and the DT baselines and variants
            if config.overfit:
                if config.algo == "bc" and not is_variant and generation_mode != "bot":
                    continue
                if config.algo == "bc" and is_variant and generation_mode != "bot_random":
                    continue
                if config.algo == "dt" and generation_mode != "bot_random":
                    continue

            dataset_constructors.append(
                partial(
                    dataset_constructor_base,
                    env_spec=env_spec,
                    generation_mode=generation_mode,
                )
            )

    loguru.logger.info(f"Training on {len(dataset_constructors)} datasets.")

    if not config.discount_rewards and config.normalise_rewards:
        loguru.logger.warning(
            "Normalising only applies to discounted rewards. Ignoring normalisation."
        )
        config.normalise_rewards = False

    dm = EpisodeDataModule(
        dataset_constructors,
        config.batch_size,
        config.overfit,
        config.test,
        config.discount_rewards,
        config.normalise_rewards,
        config.discount_rtgs,
    )

    # WandB logging
    # -------------

    wandb_run_name = build_wandb_run_name(
        config.experiment_type,
        config.experiment_name,
        config.num_train_seeds,
        config.rq,
    )

    wandb_run_id = wandb_run_name + f"-{settings.global_seed}"

    if config.wandb_logger:
        wandb_logger = WandbLogger(
            id=wandb_run_id,
            name=wandb_run_name,
            project=settings.wandb_project,
            log_model=config.log_model,
            resume="allow",
            save_dir=settings.save_dir,
        )

        loguru.logger.info(
            f"Wandb run name: {wandb_run_name}. {'Not logging model checkpoints' if not wandb_logger._log_model else ('Logging model checkpoints at end' if wandb_logger._log_model else 'Logging all model checkpoints')}."
        )
        # * We add hyperparameters for tracking explicitly rather than inferring in the model
        wandb_logger.experiment.config.update(
            {
                "env_spec": config.env_spec if not config.rq else config.rq,
                "batch_size": config.batch_size,
                "epochs": config.epochs,
                "context": config.context or None,
                "text_encoder": config.text_encoder_type,
                "image_encoder": config.image_encoder_type,
                "decoder": config.decoder_type,
                "use_mission": "no"
                if not config.use_mission
                else ("at_every_step" if config.repeat_mission else "at_start"),
                "use_rtgs": "no" if not config.use_rtgs else "yes",
                "use_intermediate_rewards": config.use_intermediate_rewards
                if config.use_intermediate_rewards
                else "no",
                "discounting_rewards": "yes - normalised"
                if config.discount_rewards and config.normalise_rewards
                else ("yes" if config.discount_rewards and not config.normalise_rewards else "no"),
                "discounting_returns": "yes" if config.discount_rtgs else "no",
                "use_feedback": "rule+task"
                if config.use_rule_feedback and config.use_task_feedback
                else ("rule" if config.use_rule_feedback else "task"),
                "use_instructions": "no" if not config.use_instructions else "yes",
                "use_obs_loss": "yes" if config.use_image_loss else "no",
                "use_feedback_loss": "yes" if config.use_feedback_loss else "no",
                "use_reward_loss": "yes" if config.use_reward_loss else "no",
                "decoder_embed_positions": "yes" if config.decoder_embed_positions else "no",
                "architecture": f"{config.n_layer}x{config.hidden_size}, {config.n_head} heads",
                "optimizer_lr": config.lr,
                "optimizer_weight_decay": config.weight_decay,
                "seed": settings.global_seed,
            },
            allow_val_change=True,
        )

    loguru.logger.info(f"Created WandB experiment run with run_id: {wandb_logger.experiment.id}")

    checkpoint_callback = ModelCheckpoint(
        dirpath=f"{settings.wandb_checkpoint_dir}/{wandb_run_name}",
        filename="{epoch:02d}-{step:03d}-{val_loss:02.4f}",
        monitor="val_loss(actions)",
        mode="min",
        auto_insert_metric_name=True,
        save_top_k=int(config.save_best),
        save_last=config.save_last,
    )

    # * We stop training early after the validation loss has not improved for 2 epochs
    early_stopping_callback = EarlyStopping(
        min_delta=0.01,
        monitor="val_loss(actions)",
        mode="min",
        # * We set the patience to the number of steps equivalent to 2 epochs
        patience=int(1 / config.val_interval * 2),
        verbose=True,
        check_finite=True,
    )

    # * LR scheduler monitor callback
    lr_monitor_callback = LearningRateMonitor(log_weight_decay=True)

    # Flash Attention
    # ---------------

    use_flash_attention = (
        is_flash_attn_2_available()
        and config.use_flash_attention
        and config.decoder_type != "standard-dt"
    )

    if use_flash_attention:
        loguru.logger.info("Flash attention is available and will be used.")
    else:
        loguru.logger.info(
            f"Not using flash attention as {('not available' if not is_flash_attn_2_available() else ('not supported by model backbone' if config.decoder_type == 'standard-dt' else 'not enabled'))}."
        )

    # Trainer
    # --------

    trainer = Trainer(
        accelerator=device.type,
        num_nodes=settings.num_nodes,
        logger=wandb_logger if config.wandb_logger else False,
        max_epochs=config.epochs,
        log_every_n_steps=config.log_interval,
        val_check_interval=config.val_interval,
        gradient_clip_val=config.gradient_clip_val,
        callbacks=[
            checkpoint_callback,
            early_stopping_callback,
            lr_monitor_callback,
        ],
        deterministic=True,
        precision=16 if use_flash_attention else None,
    )

    # Model
    # -----

    assert (
        "pretrained" in config.text_encoder_type or "scratch" in config.text_encoder_type
    ), "Only pretrained or trained from scratch text encoders are supported. Make sure to specify the correct text encoder type."
    text_encoder = text_encoders[config.text_encoder_type]()

    obs_spaces = []
    for env_spec in env_specs:
        obs_spaces.append(get_obs_space(cast(EnvSpec, env_spec)))

    assert all(
        obs_spaces[0] == obs_space for obs_space in obs_spaces
    ), "Obs spaces must be the same for all environments."

    assert (
        "pretrained" in config.image_encoder_type or "scratch" in config.image_encoder_type
    ), "Only pretrained or trained from scratch image encoders are supported. Make sure to specify the correct image encoder type."
    image_encoder = image_encoders[config.image_encoder_type]()

    decoder_config = decoder_configs[config.decoder_type]()
    decoder_config.hidden_size = config.hidden_size
    if config.decoder_type == "llama":
        decoder_config.vocab_size = 1
        decoder_config.num_hidden_layers = config.n_layer
        decoder_config.intermediate_size = config.hidden_size * 4
        decoder_config.num_attention_heads = config.n_head
        decoder_config.num_key_value_heads = decoder_config.num_attention_heads
        # * We set the maximum number of positions to 20k if we are using token-level text embeddings or patches.
        if "sentence" not in config.text_encoder_type or "patches" in config.image_encoder_type:
            decoder_config.max_postion_embeddings = 20000
    else:
        decoder_config.n_layer = config.n_layer
        decoder_config.n_head = config.n_head
        # * We set the maximum number of positions to 20k if we are using token-level text embeddings or patches.
        if "sentence" not in config.text_encoder_type or "patches" in config.image_encoder_type:
            decoder_config.n_positions = 20000

    loguru.logger.info("Backbone config is:")

    decoder_config.act_dim = get_num_actions(
        cast(EnvSpec, env_specs[0]), done_success_verification=config.done_success_verification
    )
    num_actions_per_env = []
    for env_spec in env_specs:
        n_actions = get_num_actions(
            cast(EnvSpec, env_spec), done_success_verification=config.done_success_verification
        )
        num_actions_per_env.append(n_actions)
    assert all(
        num_actions_per_env[0] == n_actions for n_actions in num_actions_per_env
    ), "Action spaces must be the same for all environments."

    if use_flash_attention:
        decoder_config._attn_implementation = "flash_attention_2"

    decoder = decoders[config.decoder_type](decoder_config)

    loguru.logger.info("Backbone parameters are:")
    for _name, _param in decoder.named_parameters():
        pass

    if config.rq is not None:
        env_specs += RQ_CONFIG_NAMES[config.rq]["test"]

    max_ep_lens = []
    for env_spec in env_specs:
        max_ep_lens.append(get_max_episode_steps(cast(EnvSpec, env_spec)))

    lr_scheduler_fn = partial(
        make_lr_scheduler,
        warmup=config.lr_warmup,
        warmup_ratio=config.warmup_ratio,
        decay=config.lr_decay,
        total_epochs=config.epochs,
    )

    model = TransformerPolicy(
        decoder=decoder,
        text_encoder=text_encoder,
        image_encoder=image_encoder,
        max_ep_len=config.context or max(max_ep_lens),
        use_mission=config.use_mission,
        repeat_mission=config.repeat_mission,
        use_rtgs=config.use_rtgs,
        use_intermediate_rewards=config.use_intermediate_rewards,
        use_rule_feedback=config.use_rule_feedback,
        use_task_feedback=config.use_task_feedback,
        use_instructions=config.use_instructions,
        use_image_loss=config.use_image_loss,
        image_loss_similarity_based=config.image_loss_similarity_based,
        use_feedback_loss=config.use_feedback_loss,
        feedback_loss_similarity_based=config.feedback_loss_similarity_based,
        use_reward_loss=config.use_reward_loss,
        reward_loss_ordinal=config.reward_loss_ordinal,
        reward_loss_two_hot=config.reward_loss_two_hot,
        learn_coeffs_multi_loss=config.learn_coeffs_multi_loss,
        decoder_embed_positions=config.decoder_embed_positions,
        # * If we use token-level embeddings, we always condition the image on the feedback text, otherwise we use the provided conditioning order.
        obs_conditioning_order=config.obs_conditioning_order
        if "t5" not in config.text_encoder_type and "patches" not in config.image_encoder_type
        else "feedback_first",
        obs_space=obs_spaces[0],
        project_images_llava_style=config.project_images_llava_style,
        lr=config.lr,
        lr_scheduler_fn=lr_scheduler_fn,
        weight_decay=config.weight_decay,
        output_attentions=config.output_attentions,
    )
    if config.wandb_logger:
        loguru.logger.info("Logging gradients on wandb.")
        wandb_logger.watch(model, log_freq=config.log_interval, log="gradients")

    # Training
    # --------

    trainer.fit(model, datamodule=dm)


if __name__ == "__main__":
    st = time.time()
    train_transformer_model()
    et = time.time()
    loguru.logger.info(
        f"Model took {time.strftime('%H:%M:%S', time.gmtime(et - st))} to be be trained and uploaded to W&B"
    )
