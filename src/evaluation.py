from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any, Literal, cast

import loguru
import numpy as np
import torch
import wandb
from lightning import LightningModule
from minigrid.minigrid_env import MiniGridEnv

from src.babyai_bot import Bot
from src.experiment_registry import (
    CONFIG_ID_LOOKUP,
    RQ_CONFIG_NAMES,
)
from src.config_datamodels.eval_model import (
    NonNeuralEvalModelConfig,
    TransformerEvalModelConfig,
)
from src.encoders import CustomImageEncoder, ImageEncoder, TextEncoder
from src.episodes import (
    EvalEpisode,
    bot_policy,
    compose_episode_name,
    random_policy,
    save_episode_to_disk,
)
from src.feedback_verifiers import (
    NO_FEEDBACK,
    NO_INSTRS,
    get_rule_feedback,
    get_task_feedback,
)
from src.feedback_wrapper import FeedbackWrapper
from src.io import (
    get_task_dirname,
    load_json,
    load_pickle,
    maybe_create_directory,
    save_json,
)
from src.settings import settings
from src.transformer_models import TransformerPolicy, TransformerPolicyInputData
from src.type_aliases import RQ, EnvSpec
from src.utils import (
    PydanticBaseModel,
    create_rgb_env,
    format_frames_for_video,
    get_timesteps,
    make_video,
    save_frames_to_disk,
)


class Results(PydanticBaseModel):
    seed: int
    reward: float
    rtg: list[float] | None
    dense_rtg: list[float] | None
    language_feedback: list[str] | None
    instructions: list[str] | None
    subgoal_success_abs: int
    subgoal_success_rel: float
    action_failure_abs: int
    action_failure_rel: float
    done_action_count: int
    done_action_count_rel: float
    terminated: bool
    truncated: bool
    step_count: int
    actions: list[int]
    config: TransformerEvalModelConfig | None


def run_tm_on_env(
    model: LightningModule,
    text_enc: TextEncoder,
    image_enc: ImageEncoder,
    temperature: float | None,
    topk: int | None,
    context: int,
    target_return: float | None,
    use_intermediate_rewards: bool | Literal["all", "subgoal_success", "action_failure"],
    random_feedback: bool | Literal["english", "lorem"],
    replace_only: bool,
    random_prob: float,
    random_feedback_cache: dict[str, list[str]] | None,
    sticky_action_prob: float,
    random_action_prob: float,
    rgb_env: MiniGridEnv,
    env_spec: EnvSpec,
    config: TransformerEvalModelConfig,
    seed: int,
) -> tuple[Results, dict[int, np.ndarray], EvalEpisode]:
    feedback_env = FeedbackWrapper(
        rgb_env,
        task_feedback_fn=get_task_feedback,
        rule_feedback_fn=get_rule_feedback,
        random_feedback=random_feedback,
        replace_only=replace_only,
        random_prob=random_prob,
        random_feedback_cache=random_feedback_cache,
    )
    obs, info = feedback_env.reset(seed=seed)

    n_subgoals = feedback_env.num_subtasks
    mission_embeddings_and_atn_mask = text_enc([obs["mission"]])

    traj_data: dict[str, Any] = {
        "rtgs": [],
        # * We record only the sequence of undiscounted rewards and RTGs
        "dense_rtgs": [],
        "dense_rtgs_subgoal_success": [],
        "dense_rtgs_action_failure": [],
        "rewards": [],
        "dense_rewards_subgoal_success": [],
        "dense_rewards_action_failure": [],
        "dense_rewards": [],
        "img_obss": [],
        "rule_feedback_embeddings": [],
        "rule_feedback_available": [],
        "rule_feedback_token_mask": [],
        "task_feedback_embeddings": [],
        "task_feedback_available": [],
        "task_feedback_token_mask": [],
        "language_feedback": [],
        "instruction_embeddings": [],
        "instructions_available": [],
        "instruction_token_mask": [],
        "instructions": [],
        "actions": [],
    }

    reward, subgoal_success, action_failure, done_action_count = 0, 0, 0, 0
    # * We get the initial step count (0)
    n_steps = feedback_env.step_count

    frames = {}
    frames[n_steps] = feedback_env.render()

    dense_target_return = target_return
    dense_target_return_subgoal_success = target_return
    dense_target_return_action_failure = target_return

    dense_reward_subgoal_success = 0
    dense_reward_action_failure = 0

    terminated, truncated = False, False
    while not terminated and not truncated:
        # * We append the most recent data to the trajectory data

        # RETURNS AND REWARDS
        # -------------------

        traj_data["rtgs"].append(target_return)
        traj_data["dense_rtgs"].append(dense_target_return)
        traj_data["dense_rtgs_subgoal_success"].append(dense_target_return_subgoal_success)
        traj_data["dense_rtgs_action_failure"].append(dense_target_return_action_failure)

        traj_data["rewards"].append(np.ceil(reward))
        traj_data["dense_rewards"].append(
            dense_reward_subgoal_success + dense_reward_action_failure
        )
        traj_data["dense_rewards_subgoal_success"].append(dense_reward_subgoal_success)
        traj_data["dense_rewards_action_failure"].append(dense_reward_action_failure)

        # IMAGE OBSERVATIONS AND FEEDBACK
        # -------------------------------

        if isinstance(image_enc, CustomImageEncoder):
            current_img_obs = image_enc.transform_image(
                np.array(obs["image"], dtype=np.uint8)
            ).permute(0, 2, 1)
        else:
            current_img_obs = image_enc(torch.tensor(obs["image"]))
        traj_data["img_obss"].append(current_img_obs)

        traj_data["rule_feedback_available"].append(obs["rule_feedback"] != NO_FEEDBACK)
        rule_feedback_embeddings_and_atn_mask = text_enc([obs["rule_feedback"]])
        traj_data["rule_feedback_embeddings"].append(
            rule_feedback_embeddings_and_atn_mask["embeddings"]
        )
        traj_data["rule_feedback_token_mask"].append(
            rule_feedback_embeddings_and_atn_mask["attention_mask"]
        )

        traj_data["task_feedback_available"].append(obs["task_feedback"] != NO_FEEDBACK)
        task_feedback_embeddings_and_atn_mask = text_enc([obs["task_feedback"]])
        traj_data["task_feedback_embeddings"].append(
            task_feedback_embeddings_and_atn_mask["embeddings"]
        )
        traj_data["task_feedback_token_mask"].append(
            task_feedback_embeddings_and_atn_mask["attention_mask"]
        )
        traj_data["language_feedback"].append(
            obs["rule_feedback"] if obs["rule_feedback"] != NO_FEEDBACK else obs["task_feedback"]
        )

        # * The 'language feedback' values are used only for logging results. The combined task and rule feedback is computed in the model forward pass if applicable.
        traj_data["language_feedback"].append(
            obs["rule_feedback"] if obs["rule_feedback"] != NO_FEEDBACK else obs["task_feedback"]
        )

        # GRANULAR INSTRUCTIONS
        # ----------------------

        traj_data["instructions_available"].append(obs["instructions"] != NO_INSTRS)
        instruction_embeddings_and_atn_mask = text_enc([obs["instructions"]])
        traj_data["instruction_embeddings"].append(
            instruction_embeddings_and_atn_mask["embeddings"]
        )
        traj_data["instruction_token_mask"].append(
            instruction_embeddings_and_atn_mask["attention_mask"]
        )

        traj_data["instructions"].append(obs["instructions"])

        # ACTIONS
        # -------

        # * We add a "dummy" action to the actions to ensure that all token sequences in the input have the same length when they are passed to the model. Note that the "dummy" action will not be used by the model to make a prediction.
        traj_data["actions"].append(0)

        # MODEL INPUT
        # -----------

        # * We want shape (1, seq_len, n_dims), and we truncate from the left to only include the context length of previous timesteps
        input = TransformerPolicyInputData(
            # * We construct the timesteps sequence on the fly based on the current step count
            timesteps=torch.Tensor(get_timesteps(n_steps + 1))
            .to(dtype=torch.long)
            .unsqueeze(0)[:, -context:],
            # * The mission is the same for all timesteps in the episode
            mission_embeddings=mission_embeddings_and_atn_mask["embeddings"],
            mission_token_mask=mission_embeddings_and_atn_mask["attention_mask"],
            # * We construct the RTG sequence on the fly by repeating the target return for each step
            rtgs=torch.Tensor(traj_data["rtgs"]).unsqueeze(0)[:, -context:],
            dense_rtgs=torch.Tensor(traj_data["dense_rtgs"]).unsqueeze(0)[:, -context:],
            dense_rtgs_subgoal_success=torch.Tensor(
                traj_data["dense_rtgs_subgoal_success"]
            ).unsqueeze(0)[:, -context:],
            dense_rtgs_action_failure=torch.Tensor(
                traj_data["dense_rtgs_action_failure"]
            ).unsqueeze(0)[:, -context:],
            rewards=torch.Tensor(traj_data["rewards"]).unsqueeze(0)[:, -context:],
            dense_rewards=torch.Tensor(traj_data["dense_rewards"]).unsqueeze(0)[:, -context:],
            dense_rewards_subgoal_success=torch.Tensor(
                traj_data["dense_rewards_subgoal_success"]
            ).unsqueeze(0)[:, -context:],
            dense_rewards_action_failure=torch.Tensor(
                traj_data["dense_rewards_action_failure"]
            ).unsqueeze(0)[:, -context:],
            img_obss=torch.stack(traj_data["img_obss"]).unsqueeze(0)[:, -context:],
            rule_feedback_available=torch.Tensor(traj_data["rule_feedback_available"])
            .to(dtype=torch.bool)
            .unsqueeze(0)[:, -context:],
            rule_feedback_embeddings=torch.stack(traj_data["rule_feedback_embeddings"], dim=1)[
                :, -context:
            ],
            rule_feedback_token_mask=torch.stack(traj_data["rule_feedback_token_mask"], dim=1)[
                :, -context:
            ],
            task_feedback_available=torch.Tensor(traj_data["task_feedback_available"])
            .to(dtype=torch.bool)
            .unsqueeze(0)[:, -context:],
            task_feedback_embeddings=torch.stack(traj_data["task_feedback_embeddings"], dim=1)[
                :, -context:
            ],
            task_feedback_token_mask=torch.stack(traj_data["task_feedback_token_mask"], dim=1)[
                :, -context:
            ],
            instructions_available=torch.Tensor(traj_data["instructions_available"])
            .to(dtype=torch.bool)
            .unsqueeze(0)[:, -context:],
            instruction_embeddings=torch.stack(traj_data["instruction_embeddings"], dim=1)[
                :, -context:
            ],
            instruction_token_mask=torch.stack(traj_data["instruction_token_mask"], dim=1)[
                :, -context:
            ],
            actions=torch.Tensor(traj_data["actions"])
            .to(dtype=torch.long)
            .unsqueeze(0)[:, -context:],
            # * We construct the attention mask sequence on the fly based on the current step count. During training this is handled by the dataloader collate function.
            attention_mask=torch.Tensor([True] * (n_steps + 1)).unsqueeze(0)[:, -context:],
        )
        # * We increment the timesteps and actions by 1 to align with what the embedding layers expect
        input.timesteps = input.timesteps + 1
        input.actions = input.actions + 1
        with torch.no_grad():
            predicted_action = model.get_action(input, temperature, topk).detach().cpu()
        # * If desired we perturb the models trajectory by randomly turning the agent left or right, or by repeating the previous action
        if random_action_prob > 0 and np.random.rand() < random_action_prob:
            while True:
                predicted_action = np.random.randint(0, 2)
                if predicted_action in [0, 1]:
                    break
        # * If both sticky and random action probabilities are set, we prioritize sticky actions
        if sticky_action_prob > 0 and np.random.rand() < sticky_action_prob:
            predicted_action = traj_data["actions"][-1]

        obs, reward, terminated, truncated, info = feedback_env.step(predicted_action)

        # * We replace the "dummy" action with the predicted action
        traj_data["actions"][-1] = predicted_action

        # * We update the target return based on the reward received
        dense_reward_subgoal_success = info["undiscounted_dense_reward_subgoal_success"]
        dense_reward_action_failure = info["dense_reward_action_failure"]

        target_return = traj_data["rtgs"][-1] - np.ceil(reward)
        dense_target_return = traj_data["dense_rtgs"][-1] - (
            dense_reward_subgoal_success + dense_reward_action_failure
        )
        dense_target_return_subgoal_success = (
            traj_data["dense_rtgs_subgoal_success"][-1] - dense_reward_subgoal_success
        )

        dense_target_return_action_failure = (
            traj_data["dense_rtgs_action_failure"][-1] - dense_reward_action_failure
        )

        subgoal_success += info["subgoal_success"]
        action_failure += info["action_failure"]

        done_action_count += 1 if predicted_action == 6 else 0

        n_steps = feedback_env.step_count

        frames[n_steps] = feedback_env.render()

    # * We append the final data to the trajectory data

    # RETURNS AND REWARDS
    # -------------------

    traj_data["rtgs"].append(target_return)
    traj_data["dense_rtgs"].append(dense_target_return)
    traj_data["dense_rtgs_subgoal_success"].append(dense_target_return_subgoal_success)
    traj_data["dense_rtgs_action_failure"].append(dense_target_return_action_failure)

    traj_data["rewards"].append(np.ceil(reward))
    traj_data["dense_rewards"].append(dense_reward_subgoal_success + dense_reward_action_failure)
    traj_data["dense_rewards_subgoal_success"].append(dense_reward_subgoal_success)
    traj_data["dense_rewards_action_failure"].append(dense_reward_action_failure)

    # IMAGE OBSERVATIONS AND FEEDBACK
    # -------------------------------

    if isinstance(image_enc, CustomImageEncoder):
        current_img_obs = image_enc.transform_image(
            np.array(obs["image"], dtype=np.uint8)
        ).permute(0, 2, 1)
    else:
        current_img_obs = image_enc(torch.tensor(obs["image"]))
    traj_data["img_obss"].append(current_img_obs)

    traj_data["rule_feedback_available"].append(obs["rule_feedback"] != NO_FEEDBACK)
    rule_feedback_embeddings_and_atn_mask = text_enc([obs["rule_feedback"]])
    traj_data["rule_feedback_embeddings"].append(
        rule_feedback_embeddings_and_atn_mask["embeddings"]
    )
    traj_data["rule_feedback_token_mask"].append(
        rule_feedback_embeddings_and_atn_mask["attention_mask"]
    )

    traj_data["task_feedback_available"].append(obs["task_feedback"] != NO_FEEDBACK)
    task_feedback_embeddings_and_atn_mask = text_enc([obs["task_feedback"]])
    traj_data["task_feedback_embeddings"].append(
        task_feedback_embeddings_and_atn_mask["embeddings"]
    )
    traj_data["task_feedback_token_mask"].append(
        task_feedback_embeddings_and_atn_mask["attention_mask"]
    )
    traj_data["language_feedback"].append(
        obs["rule_feedback"] if obs["rule_feedback"] != NO_FEEDBACK else obs["task_feedback"]
    )

    # * The 'language feedback' values are used only for logging results. The combined task and rule feedback is computed in the model forward pass if applicable.
    traj_data["language_feedback"].append(
        obs["rule_feedback"] if obs["rule_feedback"] != NO_FEEDBACK else obs["task_feedback"]
    )

    # GRANULAR INSTRUCTIONS
    # ----------------------

    traj_data["instructions_available"].append(obs["instructions"] != NO_INSTRS)
    instruction_embeddings_and_atn_mask = text_enc([obs["instructions"]])
    traj_data["instruction_embeddings"].append(instruction_embeddings_and_atn_mask["embeddings"])
    traj_data["instruction_token_mask"].append(
        instruction_embeddings_and_atn_mask["attention_mask"]
    )

    traj_data["instructions"].append(obs["instructions"])

    # ACTIONS
    # -------

    random_dummy_action = int(feedback_env.action_space.sample())
    traj_data["actions"].append(random_dummy_action)

    feedback_env.close()
    loguru.logger.info(
        f"Seed {seed} completed in {n_steps} steps with return {reward:.6f}, subgoal success {subgoal_success / n_subgoals:.2f} and failure rate {action_failure / n_steps:.2f}."
    )

    if use_intermediate_rewards == "all" or use_intermediate_rewards is False:
        used_dense_rtgs = traj_data["dense_rtgs"]
    elif use_intermediate_rewards == "subgoal_success":
        used_dense_rtgs = traj_data["dense_rtgs_subgoal_success"]
    elif use_intermediate_rewards == "action_failure":
        used_dense_rtgs = traj_data["dense_rtgs_action_failure"]

    results = Results(
        seed=seed,
        reward=reward,
        rtg=traj_data["rtgs"],
        dense_rtg=used_dense_rtgs,
        language_feedback=traj_data["language_feedback"],
        instructions=traj_data["instructions"],
        terminated=terminated,
        truncated=truncated,
        step_count=n_steps,
        subgoal_success_abs=subgoal_success,
        subgoal_success_rel=subgoal_success / n_subgoals,
        action_failure_abs=action_failure,
        action_failure_rel=action_failure / n_steps,
        done_action_count=done_action_count,
        done_action_count_rel=done_action_count / n_steps,
        actions=traj_data["actions"],
        config=config,
    )

    episode = EvalEpisode(
        task_id=CONFIG_ID_LOOKUP[env_spec],
        timesteps=get_timesteps(n_steps + 1),
        mission_embeddings=mission_embeddings_and_atn_mask["embeddings"],
        mission_token_mask=mission_embeddings_and_atn_mask["attention_mask"],
        rtgs=traj_data["rtgs"],
        dense_rtgs=traj_data["dense_rtgs"],
        dense_rtgs_subgoal_success=traj_data["dense_rtgs_subgoal_success"],
        dense_rtgs_action_failure=traj_data["dense_rtgs_action_failure"],
        rewards=traj_data["rewards"],
        dense_rewards=traj_data["dense_rewards"],
        dense_rewards_subgoal_success=traj_data["dense_rewards_subgoal_success"],
        dense_rewards_action_failure=traj_data["dense_rewards_action_failure"],
        img_obss=traj_data["img_obss"],
        rule_feedback_embeddings=traj_data["rule_feedback_embeddings"],
        rule_feedback_available=traj_data["rule_feedback_available"],
        rule_feedback_token_mask=traj_data["rule_feedback_token_mask"],
        task_feedback_embeddings=traj_data["task_feedback_embeddings"],
        task_feedback_available=traj_data["task_feedback_available"],
        task_feedback_token_mask=traj_data["task_feedback_token_mask"],
        instruction_embeddings=traj_data["instruction_embeddings"],
        instructions_available=traj_data["instructions_available"],
        instruction_token_mask=traj_data["instruction_token_mask"],
        actions=traj_data["actions"],
        subgoal_success_rel=subgoal_success / n_subgoals,
        action_failure_rel=action_failure / n_steps,
        terminated=terminated,
        truncated=truncated,
        final_reward=reward,
    )

    return results, frames, episode


def run_non_neural_policy_on_env(
    policy: Callable,
    rgb_env: MiniGridEnv,
    seed: int,
) -> tuple[Results, dict[int, np.ndarray]]:
    feedback_env = FeedbackWrapper(
        rgb_env,
        task_feedback_fn=get_task_feedback,
        rule_feedback_fn=get_rule_feedback,
    )
    obs, info = feedback_env.reset(seed=seed)

    if policy.__name__ == "bot_policy":
        policy = partial(policy, Bot(feedback_env))

    n_subgoals = feedback_env.num_subtasks

    traj_data: dict[str, Any] = {
        "img_obss": [],
        "actions": [],
    }

    subgoal_success, action_failure, done_action_count = 0, 0, 0
    # * We get the initial step count (0)
    n_steps = feedback_env.step_count

    frames = {}
    frames[n_steps] = feedback_env.render()
    actions = []
    language_feedback = []
    instructions = []

    terminated, truncated = False, False
    while not terminated and not truncated:
        traj_data["img_obss"].append(np.array(obs["image"], dtype=np.uint8))
        traj_data["actions"].append(None)

        predicted_action, _ = policy(
            feedback_env=feedback_env,
            action_taken=traj_data["actions"][-1],
        )
        obs, reward, terminated, truncated, info = feedback_env.step(predicted_action)

        traj_data["actions"][-1] = predicted_action

        subgoal_success += info["subgoal_success"]
        action_failure += info["action_failure"]

        done_action_count += 1 if predicted_action == 6 else 0

        n_steps = feedback_env.step_count

        frames[n_steps] = feedback_env.render()

        language_feedback.append(
            obs["rule_feedback"] if obs["rule_feedback"] != NO_FEEDBACK else obs["task_feedback"]
        )
        instructions.append(obs["instructions"])

    feedback_env.close()
    loguru.logger.info(
        f"Seed {seed} completed in {n_steps} steps with return {reward:.6f}, subgoal success {subgoal_success / n_subgoals:.2f} and failure rate {action_failure / n_steps:.2f}."
    )

    results = Results(
        seed=seed,
        reward=reward,
        rtg=None,
        dense_rtg=None,
        language_feedback=language_feedback,
        instructions=instructions,
        terminated=terminated,
        truncated=truncated,
        step_count=n_steps,
        subgoal_success_abs=subgoal_success,
        subgoal_success_rel=subgoal_success / n_subgoals,
        action_failure_abs=action_failure,
        action_failure_rel=action_failure / n_steps,
        done_action_count=done_action_count,
        done_action_count_rel=done_action_count / n_steps,
        actions=actions,
        config=None,
    )
    return results, frames


def get_output_filepath(
    experiment_type: str,
    experiment_name: str,
    env_spec: EnvSpec,
    rq: str | None = None,
    eval_type: Literal["train", "ood", "iid"] | None = None,
    results_dir: Path = settings.results_dir,
    save_dir: Path = settings.save_dir,
) -> Path:
    task_dirname = get_task_dirname(env_spec)
    path_levels = [save_dir, results_dir, f"{experiment_type}-{experiment_name}"]
    if rq is not None:
        path_levels.append(rq)
        assert eval_type is not None, "If RQ is specified, eval_type must be specified."
        path_levels.append(eval_type)
        path_levels.append(task_dirname)
    else:
        path_levels.append(task_dirname)
    output_dir = Path(*[str(level) for level in path_levels])
    maybe_create_directory(output_dir)
    return output_dir


def save_results_to_disk(
    results: Results,
    output_dir: Path,
    replace_if_exists: bool = False,
) -> None:
    results_filename = f"{results.seed}-results.json"
    results_filepath = output_dir.joinpath(results_filename)
    if not replace_if_exists and results_filepath.exists():
        return
    save_json(results.model_dump(), results_filepath)


def load_results_from_disk(path: Path) -> dict[str, Any]:
    try:
        return Results.model_validate(load_json(path)).model_dump()
    except Exception as err:
        raise


def load_frames_from_disk(path: Path) -> dict[int, np.ndarray]:
    try:
        return load_pickle(path)
    except Exception as err:
        raise


def run_interactive_evaluation(
    model: TransformerPolicy,
    text_enc: TextEncoder,
    image_enc: ImageEncoder,
    temperature: float | None,
    topk: int | None,
    context: int,
    rq: RQ | None,
    env_spec: EnvSpec | None,
    num_train_seeds: int,
    num_test_seeds: int,
    overfit: bool,
    experiment_type: str,
    experiment_name: str,
    use_intermediate_rewards: bool | Literal["all", "subgoal_success", "action_failure"],
    test_with_rule_feedback: bool,
    test_with_task_feedback: bool,
    random_feedback: bool | Literal["english", "lorem"],
    replace_only: bool,
    random_prob: float,
    random_feedback_cache: dict[str, list[str]] | None,
    sticky_action_prob: float,
    random_action_prob: float,
    target_return: float | None,
    done_success_verification: bool,
    strict_success_verification: bool,
    attempts: int,
    save_episode_data: bool,
    config: TransformerEvalModelConfig,
) -> wandb.Table:
    if rq is None:
        eval_settings = {
            "train": (0, cast(list[EnvSpec], [env_spec])),
            "iid": (num_train_seeds + 10000, cast(list[EnvSpec], [env_spec])),
            "ood": (0, []),
        }
    else:
        eval_settings = {
            "train": (0, cast(list[EnvSpec], RQ_CONFIG_NAMES[rq]["train"])),
            "iid": (
                num_train_seeds + 10000,
                cast(list[EnvSpec], RQ_CONFIG_NAMES[rq]["train"]),
            ),
            "ood": (0, cast(list[EnvSpec], RQ_CONFIG_NAMES[rq]["test"])),
        }

    # * If overfitting, we only evaluate on the training environments
    if overfit:
        del eval_settings["iid"]
        del eval_settings["ood"]

    wandb_results_table = wandb.Table(
        columns=[
            "eval_type",
            "with_feedback",
            "env_spec",
            "seed",
            "attempt",
            "mission",
            "reward",
            "rtg",
            "dense_rtg",
            "language_feedback",
            "instructions",
            "subgoal_success_abs",
            "subgoal_success_rel",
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

    generation_mode = "eval"
    if temperature:
        generation_mode += f"-{temperature}temp"
    if topk:
        generation_mode += f"-top{topk}"

    for eval_type, (from_seed, env_specs) in eval_settings.items():
        loguru.logger.debug(f"Running evaluation on {eval_type} environments.")
        if env_specs is None:
            continue
        for env_spec in env_specs:
            if strict_success_verification and (
                "goto" in env_spec.lower() or "putnext" in env_spec.lower()
            ):
                loguru.logger.info(
                    f"Skipping {env_spec} due to strict success verification not being enabled/implemented for this."
                )
                continue
            loguru.logger.debug(f"Running evaluation on {env_spec}.")
            rgb_env = create_rgb_env(
                cast(EnvSpec, env_spec),
                done_success_verification=done_success_verification,
                strict_success_verification=strict_success_verification,
            )
            if isinstance(model, TransformerPolicy):
                assert isinstance(config, TransformerEvalModelConfig), (
                    "Model and config must be of the same type."
                )
                run_on_env = partial(
                    run_tm_on_env,
                    model,
                    text_enc,
                    image_enc,
                    temperature,
                    topk,
                    context,
                    target_return,
                    use_intermediate_rewards,
                    random_feedback,
                    replace_only,
                    random_prob,
                    random_feedback_cache,
                    sticky_action_prob,
                    random_action_prob,
                    rgb_env,
                    env_spec,
                    config,
                )
            for seed in range(from_seed, from_seed + num_test_seeds):
                success_on_seed = False
                max_reward_on_seed = -np.inf
                for attempt in range(attempts):
                    results, frames, episode = run_on_env(seed=seed)

                    # * We save the results to disk and WandB
                    output_dir = get_output_filepath(
                        experiment_type,
                        experiment_name,
                        cast(EnvSpec, env_spec),
                        rq,
                        cast(Literal["train", "iid", "ood"], eval_type),
                    )
                    save_results_to_disk(results, output_dir)
                    save_frames_to_disk(frames, output_dir, seed)
                    make_video(frames, output_dir, seed)
                    video_replay = wandb.Video(
                        format_frames_for_video(frames),
                    )

                    if test_with_rule_feedback:
                        feedback_used = "both" if test_with_task_feedback else "rule"
                    elif test_with_task_feedback:
                        feedback_used = "task"
                    elif random_feedback:
                        feedback_used = f"random - {random_feedback}"
                    else:
                        feedback_used = "no"

                    wandb_results_table.add_data(
                        eval_type if eval_type is not None else "train",
                        feedback_used,
                        env_spec,
                        seed,
                        attempt,
                        rgb_env.mission,
                        results.reward,
                        results.rtg,
                        results.dense_rtg,
                        results.language_feedback,
                        results.instructions,
                        results.subgoal_success_abs,
                        results.subgoal_success_rel,
                        results.action_failure_abs,
                        results.action_failure_rel,
                        results.terminated,
                        results.truncated,
                        results.step_count,
                        wandb.Image(frames[0]),
                        wandb.Image(frames[results.step_count]),
                        video_replay,
                        results.actions,
                    )

                    # * Optionally, we save the episode data to disk (to be converted into a HF dataset)
                    if save_episode_data:
                        episode_name = compose_episode_name(
                            generation_mode=generation_mode,
                            seed=seed,
                            ep=attempt,
                        )

                        save_episode_to_disk(
                            env_spec=env_spec,
                            generation_mode=generation_mode,
                            num_train_seeds=num_test_seeds,
                            eps_per_seed=attempts,
                            episode_name=episode_name,
                            episode=episode,
                            frames=None,
                            replace_if_exists=False,
                        )

                    max_reward_on_seed = max(results.reward, max_reward_on_seed)

                    if results.terminated:
                        success_on_seed = True

                if success_on_seed:
                    loguru.logger.info(
                        f"Seed {seed} completed with max return {max_reward_on_seed:.6f}."
                    )
                else:
                    loguru.logger.info(f"Seed {seed} did not complete successfully.")

    return wandb_results_table


def run_interactive_evaluation_non_neural_baselines(
    policy_type: Literal["random", "bot"],
    rq: RQ | None,
    env_spec: EnvSpec,
    num_train_seeds: int,
    num_test_seeds: int,
    config: NonNeuralEvalModelConfig,
) -> wandb.Table:
    if rq is None:
        eval_settings = {
            "train": (0, cast(list[EnvSpec], [env_spec])),
            "iid": (num_train_seeds + 10000, cast(list[EnvSpec], [env_spec])),
            "ood": (0, None),
        }
    else:
        eval_settings = {
            "train": (0, cast(list[EnvSpec], RQ_CONFIG_NAMES[rq]["train"])),
            "iid": (
                num_train_seeds + 10000,
                cast(list[EnvSpec], RQ_CONFIG_NAMES[rq]["train"]),
            ),
            "iid2": (
                num_train_seeds * 3 + 10000,
                cast(list[EnvSpec], RQ_CONFIG_NAMES[rq]["train"]),
            ),
            "ood": (0, cast(list[EnvSpec], RQ_CONFIG_NAMES[rq]["test"])),
        }

    wandb_results_table = wandb.Table(
        columns=[
            "eval_type",
            "with_feedback",
            "env_spec",
            "seed",
            "mission",
            "reward",
            "rtg",
            "dense_rtg",
            "language_feedback",
            "instructions",
            "subgoal_success_abs",
            "subgoal_success_rel",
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
    policy = random_policy if policy_type == "random" else bot_policy
    for eval_type, (from_seed, env_specs) in eval_settings.items():
        if eval_type == "iid2":
            eval_type = "iid"
        loguru.logger.debug(f"Running evaluation on {eval_type} environments.")
        if env_specs is None:
            continue
        for env_spec in env_specs:
            loguru.logger.debug(f"Running evaluation on {env_spec}.")
            rgb_env = create_rgb_env(cast(EnvSpec, env_spec))
            assert isinstance(config, NonNeuralEvalModelConfig), (
                "Model and config must be of the same type."
            )
            run_on_env = partial(
                run_non_neural_policy_on_env,
                cast(Callable, policy),
                rgb_env,
            )
            for seed in range(from_seed, from_seed + num_test_seeds):
                results, frames = run_on_env(seed=seed)
                output_dir = get_output_filepath(
                    "baseline",
                    policy_type,
                    cast(EnvSpec, env_spec),
                    rq,
                    cast(Literal["train", "iid", "ood"], eval_type),
                )
                save_results_to_disk(results, output_dir)
                save_frames_to_disk(frames, output_dir, seed)
                make_video(frames, output_dir, seed)
                video_replay = wandb.Video(
                    format_frames_for_video(frames),
                )

                wandb_results_table.add_data(
                    eval_type if eval_type is not None else "train",
                    "no",
                    env_spec,
                    seed,
                    rgb_env.mission,
                    results.reward,
                    results.rtg,
                    results.dense_rtg,
                    results.language_feedback,
                    results.instructions,
                    results.subgoal_success_abs,
                    results.subgoal_success_rel,
                    results.action_failure_abs,
                    results.action_failure_rel,
                    results.terminated,
                    results.truncated,
                    results.step_count,
                    wandb.Image(frames[0]),
                    wandb.Image(frames[results.step_count]),
                    video_replay,
                    results.actions,
                )

    return wandb_results_table


# * Helper function for testing on saved tensors from training (for debugging). Use in combination with calling torch.save() on an overfitting batch in the training loop.
def get_nth_value_in_input_data_batch(
    data: TransformerPolicyInputData,
    n_step: int,
    n_batch: int = 0,
) -> TransformerPolicyInputData:
    nth_values_as_batch = {}

    for field_name, field_value in data.model_dump().items():
        try:
            nth_value = field_value[n_batch, : n_step + 1]
            nth_values_as_batch[field_name] = nth_value.unsqueeze(0)
        except IndexError:
            nth_values_as_batch[field_name] = torch.tensor([])

    return TransformerPolicyInputData(**nth_values_as_batch)
