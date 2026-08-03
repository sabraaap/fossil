import os
import time
from pathlib import Path
from typing import cast

import hydra
import loguru
import torch
import wandb
from dotenv import load_dotenv
from lightning import seed_everything
from omegaconf import DictConfig
from transformers.utils import is_flash_attn_2_available

from src.config_datamodels.eval_model import TransformerEvalModelConfig
from src.encoders import image_encoders, text_encoders
from src.evaluation import run_interactive_evaluation
from src.experiment_registry import RQ_CONFIG_NAMES
from src.feedback_verifiers import get_random_feedback_cache
from src.hf_datasets import (
    create_and_save_hf_dataset,
    delete_hf_dataset_from_disk,
    upload_hf_dataset,
)
from src.run_management import build_wandb_run_name, find_local_checkpoint
from src.settings import settings
from src.transformer_models import TransformerPolicy, decoder_configs, decoders
from src.type_aliases import EnvSpec, GenerationMode
from src.utils import (
    DEVICE,
    get_max_episode_steps,
    get_num_actions,
    get_obs_space,
    maybe_convert_str_None,
)

load_dotenv()


@hydra.main(
    version_base=None,
    config_path="../../config/hydra",
    config_name="transformer_config",
)
def eval_model(cfg: DictConfig) -> None:
    seed_everything(settings.global_seed, workers=True)

    torch.set_float32_matmul_precision("high")

    cfg = maybe_convert_str_None(cfg)
    config = TransformerEvalModelConfig(
        **cfg.logging,
        **cfg.data,
        **cfg.preprocessing,
        **cfg.model,
        **cfg.training,
        **cfg.evaluation,
    )

    # Checks
    # ------

    assert not (
        config.test_with_instructions and config.test_with_rule_feedback
    ), "Instructions should not be used with feedback"

    assert not (
        config.test_with_instructions and config.test_with_task_feedback
    ), "Instructions should not be used with feedback"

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
        assert config.use_rule_feedback, "Only models trained on rule feedback can be evaluated on the dense rewards corresponding to action failures"

    if config.use_intermediate_rewards == "all" and config.experiment_type != "baseline":
        assert (
            config.use_task_feedback and config.use_rule_feedback
        ), "Only models trained on both feedback types can be evaluated on the dense rewards corresponding to both feedback types"

    if config.test_with_instructions:
        assert (
            config.use_instructions
        ), "Only models trained on instructions can be evaluated on instructions"

    if config.test_with_task_feedback:
        assert (
            config.use_task_feedback
        ), "Only models trained on task feedback can be evaulated using task feedback"

    if config.test_with_rule_feedback:
        assert (
            config.use_rule_feedback
        ), "Only models trained on rule feedback can be evaulated using rule feedback"

    if config.attempts > 1:
        assert (
            config.temperature or config.topk
        ), "Ensure actions will not be deterministic by setting temperature or topk if multiple attempts are allowed"

    # Device
    # ------

    loguru.logger.info(f"Device: {DEVICE}")

    # WandB setup
    # -----------

    wandb_run_name = build_wandb_run_name(
        config.experiment_type,
        config.experiment_name,
        config.num_train_seeds,
        config.rq,
    )

    wandb_run_id = wandb_run_name + f"-{settings.global_seed}"

    run = wandb.init(
        id=wandb_run_id,
        name=wandb_run_name,
        project=settings.wandb_project,
        resume="allow",
    )
    assert run, f"Run {wandb_run_id} not found."

    orig_run = wandb.Api().run(
        f"{settings.wandb_username}/{settings.wandb_project}/{wandb_run_id}"
    )
    wandb_run_config = orig_run.config
    wandb.config.update(wandb_run_config, allow_val_change=True)

    # Flash Attention
    # ---------------

    # * Determine if we should use flash attention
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

    # Model
    # -----

    # * Check for local checkpoint first
    local_checkpoint_path = find_local_checkpoint(
        settings.wandb_checkpoint_dir,
        wandb_run_name,
        use_best_model=config.use_best_model,
    )

    if local_checkpoint_path:
        loguru.logger.info(f"Loading model from local checkpoint: {local_checkpoint_path}")
        checkpoint_path = str(local_checkpoint_path)
    else:
        # * Load the checkpoint from WandB if no local checkpoint found
        loguru.logger.info("No local checkpoint found, downloading from WandB...")
        checkpoint_reference = f"{settings.wandb_username}/{settings.wandb_project}/model-{run.id}:{'best' if config.use_best_model else 'latest'}"
        artifact = wandb.use_artifact(checkpoint_reference, type="model")
        artifact_dir = artifact.download()
        checkpoint_path = os.path.join(Path(artifact_dir), "model.ckpt")

    # * Gather the environment configs (to deterimine max_ep_len, action space, obs_space etc. for the model)
    if config.rq is None:
        env_specs = cast(list[str], [config.env_spec])
    else:
        env_specs = RQ_CONFIG_NAMES[config.rq]["train"] + RQ_CONFIG_NAMES[config.rq]["test"]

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
    dummy_image_encoder = image_encoders[config.image_encoder_type]()

    max_ep_lens = []
    for env_spec in env_specs:
        max_ep_lens.append(get_max_episode_steps(cast(EnvSpec, env_spec)))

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

    loguru.logger.info("Using decoder backbone config:")

    decoder_config.act_dim = get_num_actions(
        cast(EnvSpec, env_specs[0]), config.done_success_verification
    )

    if use_flash_attention:
        decoder_config._attn_implementation = "flash_attention_2"

    decoder = decoders[config.decoder_type](decoder_config)

    context = config.context or max(max_ep_lens)

    # * Load the model from the checkpoint
    model = TransformerPolicy.load_from_checkpoint(
        checkpoint_path,
        decoder=decoder,
        text_encoder=text_encoder,
        image_encoder=dummy_image_encoder,
        max_ep_len=context,
        use_mission=config.test_with_mission,
        repeat_mission=config.test_with_repeat_mission,
        # * Note that we can choose to train with language but not provide it at test time, but a model trained with RTGs will be tested using the same setting (none, sparse or dense)
        use_rtgs=config.use_rtgs,
        use_intermediate_rewards=config.use_intermediate_rewards,
        use_rule_feedback=config.test_with_rule_feedback,
        use_task_feedback=config.test_with_task_feedback,
        use_instructions=config.test_with_instructions,
        decoder_embed_positions=config.decoder_embed_positions,
        obs_conditioning_order=config.obs_conditioning_order
        if config.text_encoder_type == "sentence-transformer-pretrained"
        else "feedback_first",
        obs_space=obs_spaces[0],
        project_images_llava_style=config.project_images_llava_style,
    )

    if use_flash_attention:
        model = model.half()

    model.eval()
    model.freeze()

    # Evaluation
    # ----------

    text_encoder = text_encoder.eval()
    image_encoder = image_encoder.eval()

    if config.random_feedback:
        random_feedback_cache = get_random_feedback_cache()
    else:
        random_feedback_cache = None

    results_table = run_interactive_evaluation(
        model=model,
        text_enc=text_encoder,
        image_enc=image_encoder,
        temperature=config.temperature,
        topk=config.topk,
        context=context + 1,  # We add 1 to account for the initial timestep
        rq=config.rq,
        env_spec=config.env_spec if config.rq is None else None,
        num_train_seeds=config.num_train_seeds,
        num_test_seeds=config.num_test_seeds,
        overfit=config.overfit,
        experiment_type=config.experiment_type,
        experiment_name=config.experiment_name,
        use_intermediate_rewards=config.use_intermediate_rewards,
        test_with_task_feedback=config.test_with_task_feedback,
        test_with_rule_feedback=config.test_with_rule_feedback,
        random_feedback=config.random_feedback,
        replace_only=config.replace_only,
        random_prob=config.random_prob,
        random_feedback_cache=random_feedback_cache,
        sticky_action_prob=config.sticky_action_prob,
        random_action_prob=config.random_action_prob,
        target_return=config.target_return,
        done_success_verification=config.done_success_verification,
        strict_success_verification=config.strict_success_verification,
        attempts=config.attempts,
        save_episode_data=config.save_episode_data,
        config=config,
    )

    results_table_name = "results"

    if config.num_test_seeds / 1000 > 1:
        results_table_name += "-1K"

    if config.strict_success_verification:
        results_table_name += "-strict"

    if config.sticky_action_prob > 0:
        results_table_name += "-sticky-action-perturbed"

    if config.random_action_prob > 0:
        results_table_name += "-random-action-perturbed"

    if config.random_feedback:
        results_table_name += f"-random-feedback-{config.random_feedback}"
        if not config.replace_only:
            results_table_name += f"-{config.random_prob}-prob"

    if (
        (config.use_instructions and not config.test_with_instructions)
        or (config.use_task_feedback and not config.test_with_task_feedback)
        or (config.use_rule_feedback and not config.test_with_rule_feedback)
    ):
        results_table_name += "-no-feedback"

    if config.temperature:
        results_table_name += "-temp"

    if config.topk:
        results_table_name += "-topk"

    if config.attempts > 1:
        results_table_name += f"-{config.attempts}-attempts"

    run.log({results_table_name: results_table})

    wandb.finish()

    if config.save_episode_data:
        generation_mode = "eval"
        if config.temperature:
            generation_mode += f"-{config.temperature}temp"
        if config.topk:
            generation_mode += f"-top{config.topk}"
        for env_spec in env_specs:
            # * Create the HF datasets for the saved episodes if the option is enabled
            create_and_save_hf_dataset(
                cast(EnvSpec, env_spec),
                cast(GenerationMode, generation_mode),
                config.num_test_seeds,
                config.attempts,
                config.val_split,
                config.max_shard_size,
                "preprocessed",
                None,
            )
            loguru.logger.info(
                f"Uploading HF dataset for raw {env_spec} (eval episodes) data to the HF hub..."
            )
            upload_hf_dataset(
                cast(EnvSpec, env_spec),
                cast(GenerationMode, generation_mode),
                config.num_test_seeds,
                config.attempts,
                "preprocessed",
                None,
                config.text_encoder_type,
                config.image_encoder_type,
                token=settings.hf_token,
            )
            loguru.logger.info(
                f"HF dataset for raw {env_spec} (eval episodes) data created and uploaded to the HF hub."
            )

        if config.delete_local_after_upload:
            delete_hf_dataset_from_disk(
                cast(EnvSpec, env_spec),
                cast(GenerationMode, generation_mode),
                config.num_test_seeds,
                config.attempts,
                "preprocessed",
                None,
            )
            loguru.logger.info(
                f"Deleted local files for HF dataset for raw {env_spec} (eval episodes) data."
            )


if __name__ == "__main__":
    st = time.time()
    eval_model()
    et = time.time()
    loguru.logger.info(
        f"It took {time.strftime('%H:%M:%S', time.gmtime(et - st))} for the model to be evaluated and results to be uploaded to W&B."
    )
