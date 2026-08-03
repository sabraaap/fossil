import time
from functools import partial
from typing import cast
from datetime import datetime

import hydra
import loguru
import numpy as np
import wandb
from dotenv import load_dotenv
from lightning import seed_everything

from src.experiment_registry import RQ_CONFIG_NAMES
from src.config_datamodels.train_model import TransformerTrainingConfig
from src.feedback_verifiers import NO_FEEDBACK
from src.hf_datasets import download_hf_dataset
from src.settings import settings
from src.type_aliases import Action, EnvSpec
from src.utils import create_rgb_env, format_frames_for_video, maybe_convert_str_None

load_dotenv()


@hydra.main(
    version_base=None,
    config_path="../../config/hydra",
    config_name="transformer_config",
)
def analyse_training_data(cfg) -> None:
    seed_everything(settings.global_seed, workers=True)

    cfg = maybe_convert_str_None(cfg)
    config = TransformerTrainingConfig(
        **cfg.logging,
        **cfg.data,
        **cfg.preprocessing,
        **cfg.training,
        **cfg.model,
        **cfg.evaluation,
    )

    # # WandB setup
    # # -----------

    wandb_run_name = "training_data"
    if config.rq is not None:
        wandb_run_name += f"-{config.rq}"

    timestamp = datetime.now().strftime("%Y-%m-%d-%H-%M")

    wandb_run = wandb.init(
        name=wandb_run_name,
        id=wandb_run_name + f"-{timestamp}",
        project=settings.wandb_project,
    )

    loguru.logger.info(f"Adding data table for run ID: {wandb_run.id}")

    wandb_dataset_table = wandb.Table(
        columns=[
            "split",
            "env_spec",
            "generation_mode",
            "seed",
            "episode#",
            "mission",
            "reward",
            "language_feedback",
            "instructions",
            "dense_rewards_subgoal_success",
            "dense_rtgs_subgoal_success",
            "subgoal_success_abs",
            "subgoal_success_rel",
            "dense_rewards_action_failure",
            "dense_rtgs_action_failure",
            "action_failure_abs",
            "action_failure_rel",
            "terminated",
            "truncated",
            "step_count",
            "start_state_img",
            "final_state_img",
            "replay",
            "actions",
        ]
    )

    # Iterate through the datasets used to train the specific model
    # -------------------------------------------------------------

    dataset_constructor_base = partial(
        download_hf_dataset,
        num_train_seeds=config.num_train_seeds,
        eps_per_seed=config.eps_per_seed,
        dataset_stage="raw",
        context_length=config.context,
        token=settings.hf_token,
    )

    if config.rq is None:
        env_specs = cast(list[str], [config.env_spec])
    else:
        env_specs = RQ_CONFIG_NAMES[config.rq]["train"]

    loguru.logger.info(f"Including env_specs: {env_specs}")
    generation_modes = ["bot", "bot_random", "bot_random_2", "random_failure"]
    for env_spec in env_specs:
        for generation_mode in generation_modes:
            if not config.include_failed_eps and "failure" in generation_mode:
                continue
            if config.only_bot and "random" in generation_mode:
                continue
            if config.only_some_rand and "random_2" in generation_mode:
                continue
            if config.no_bot and generation_mode == "bot":
                continue

            loguru.logger.info(f"Adding data for {env_spec} - {generation_mode} to the table")

            dataset_constructor = partial(
                dataset_constructor_base,
                env_spec=env_spec,
                generation_mode=generation_mode,
            )

            ds = dataset_constructor()
            train_ds = ds["train"]

            for sample in train_ds:
                seed = int(sample["episode_name"].split("-")[1])
                frames = replay_episode(
                    env_spec, config.done_success_verification, seed, sample["actions"]
                )

                wandb_dataset_table.add_data(
                    "train",
                    env_spec,
                    generation_mode,
                    seed,
                    int(sample["episode_name"].split("-")[-1]),
                    sample["mission"],
                    sum(sample["discounted_rewards"]),
                    [
                        task_feedback_string
                        if task_feedback_string != NO_FEEDBACK
                        else rule_feedback_string
                        for rule_feedback_string, task_feedback_string in zip(
                            sample["rule_feedback"], sample["task_feedback"], strict=False
                        )
                    ],
                    list(sample["instructions"]),
                    list(sample["undiscounted_dense_rewards_subgoal_success"]),
                    list(sample["undiscounted_rtgs_undiscounted_dense_rewards_subgoal_success"]),
                    sum(sample["subgoal_successes"]),
                    sum(sample["subgoal_successes"]) / sample["subgoals"],
                    list(sample["dense_rewards_action_failure"]),
                    list(sample["dense_rtgs_action_failure"]),
                    sum(sample["action_failures"]),
                    sum(sample["action_failures"]) / sample["episode_len"],
                    sum(sample["terminations"]) == 1,
                    sum(sample["terminations"]) == 0,
                    sample["episode_len"],
                    wandb.Image(frames[0]),
                    wandb.Image(frames[-1]),
                    wandb.Video(format_frames_for_video(dict(enumerate(frames)))),
                    sample["actions"].tolist(),
                )

    wandb_run.log({"data": wandb_dataset_table})

    wandb.finish()

    # Config values used
    # ------------------

    loguru.logger.info("VALUES PASSED IN CONFIG:")
    loguru.logger.info("VALUES PASSED IN SETTINGS:")


def replay_episode(
    env_spec: EnvSpec, done_success_verification: bool, seed: int, actions: list[Action]
) -> list[np.ndarray]:
    rgb_env = create_rgb_env(env_spec, done_success_verification=done_success_verification)
    rgb_env.reset(seed=seed)
    frames = []
    initial_obs = rgb_env.render()
    frames.append(initial_obs)
    for action in actions:
        rgb_env.step(action)
        obs = rgb_env.render()
        frames.append(obs)

    return frames


if __name__ == "__main__":
    st = time.time()
    analyse_training_data()
    et = time.time()
    loguru.logger.info(
        f"Training data took {time.strftime('%H:%M:%S', time.gmtime(et - st))} to be be analysed and uploaded to W&B"
    )
