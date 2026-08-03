from collections.abc import Callable, Iterator
from functools import partial
from pathlib import Path
from typing import Any, cast

import datasets
import numpy as np
import torch
from minigrid.minigrid_env import MiniGridEnv
from tqdm import tqdm

from src.babyai_bot import Bot
from src.experiment_registry import (
    CONFIG_ID_LOOKUP,
)
from src.feedback_verifiers import (
    NO_FEEDBACK,
    get_front_cell,
    get_rule_feedback,
    get_task_feedback,
)
from src.feedback_wrapper import FeedbackWrapper
from src.io import (
    delete_directory,
    get_task_dirname,
    load_pickle,
    maybe_create_directory,
    save_pickle,
)
from src.settings import settings
from src.type_aliases import (
    Action,
    Embedding,
    EnvSpec,
    GenerationMode,
    ImgObs,
    Mask,
    Mission,
    Reward,
    Rtg,
    Step,
    TFlag,
)
from src.utils import (
    ActionsWithoutDone,
    PydanticBaseModel,
    get_obs_shape,
    get_rtgs,
    get_terminations,
    get_timesteps,
    make_video,
    save_frames_to_disk,
)

np.random.seed(settings.global_seed)
RNG = np.random.default_rng(settings.global_seed)


# Episode data class
# ------------------


class Episode(PydanticBaseModel):
    task_id: int
    episode_name: str
    mission: Mission
    timesteps: list[Step]
    actions: list[Action]
    img_obss: list[ImgObs]
    task_feedback: list[str]
    rule_feedback: list[str]
    instructions: list[str]
    terminations: list[TFlag]
    discounted_rewards: list[Reward]
    undiscounted_rewards: list[Reward]
    normalised_discounted_rewards: list[Reward]
    discounted_rtgs_discounted_rewards: list[Rtg]
    undiscounted_rtgs_discounted_rewards: list[Rtg]
    discounted_rtgs_undiscounted_rewards: list[Rtg]
    undiscounted_rtgs_undiscounted_rewards: list[Rtg]
    discounted_rtgs_normalised_discounted_rewards: list[Rtg]
    undiscounted_rtgs_normalised_discounted_rewards: list[Rtg]
    discounted_dense_rewards_subgoal_success: list[Reward]
    normalised_discounted_dense_rewards_subgoal_success: list[Reward]
    undiscounted_dense_rewards_subgoal_success: list[Reward]
    discounted_rtgs_discounted_dense_rewards_subgoal_success: list[Rtg]
    undiscounted_rtgs_discounted_dense_rewards_subgoal_success: list[Rtg]
    discounted_rtgs_undiscounted_dense_rewards_subgoal_success: list[Rtg]
    undiscounted_rtgs_undiscounted_dense_rewards_subgoal_success: list[Rtg]
    discounted_rtgs_normalised_discounted_dense_rewards_subgoal_success: list[Rtg]
    undiscounted_rtgs_normalised_discounted_dense_rewards_subgoal_success: list[Rtg]
    dense_rewards_action_failure: list[Reward]
    dense_rtgs_action_failure: list[Rtg]
    dense_rewards: list[Reward]
    dense_rtgs: list[Rtg]
    subgoal_successes: list[int]
    subgoals: int
    action_failures: list[int]
    max_steps: int
    episode_len: Step

    @classmethod
    def dataset_features(cls, env_spec: EnvSpec) -> datasets.Features:
        return datasets.Features(
            {
                "task_id": datasets.Value("int64"),
                "episode_name": datasets.Value("string"),
                "mission": datasets.Value("string"),
                "timesteps": datasets.Sequence(datasets.Value("int64")),
                "actions": datasets.Sequence(datasets.Value("int64")),
                "img_obss": datasets.Sequence(
                    datasets.Array3D(dtype="float64", shape=get_obs_shape(env_spec))
                ),
                "task_feedback": datasets.Sequence(datasets.Value("string")),
                "rule_feedback": datasets.Sequence(datasets.Value("string")),
                "instructions": datasets.Sequence(datasets.Value("string")),
                "terminations": datasets.Sequence(datasets.Value("int64")),
                "discounted_rewards": datasets.Sequence(datasets.Value("float64")),
                "undiscounted_rewards": datasets.Sequence(datasets.Value("float64")),
                "normalised_discounted_rewards": datasets.Sequence(datasets.Value("float64")),
                "discounted_rtgs_discounted_rewards": datasets.Sequence(datasets.Value("float64")),
                "undiscounted_rtgs_discounted_rewards": datasets.Sequence(
                    datasets.Value("float64")
                ),
                "discounted_rtgs_undiscounted_rewards": datasets.Sequence(
                    datasets.Value("float64")
                ),
                "undiscounted_rtgs_undiscounted_rewards": datasets.Sequence(
                    datasets.Value("float64")
                ),
                "discounted_rtgs_normalised_discounted_rewards": datasets.Sequence(
                    datasets.Value("float64")
                ),
                "undiscounted_rtgs_normalised_discounted_rewards": datasets.Sequence(
                    datasets.Value("float64")
                ),
                "discounted_dense_rewards_subgoal_success": datasets.Sequence(
                    datasets.Value("float64")
                ),
                "undiscounted_dense_rewards_subgoal_success": datasets.Sequence(
                    datasets.Value("float64")
                ),
                "normalised_discounted_dense_rewards_subgoal_success": datasets.Sequence(
                    datasets.Value("float64")
                ),
                "discounted_rtgs_discounted_dense_rewards_subgoal_success": datasets.Sequence(
                    datasets.Value("float64")
                ),
                "undiscounted_rtgs_discounted_dense_rewards_subgoal_success": datasets.Sequence(
                    datasets.Value("float64")
                ),
                "discounted_rtgs_undiscounted_dense_rewards_subgoal_success": datasets.Sequence(
                    datasets.Value("float64")
                ),
                "undiscounted_rtgs_undiscounted_dense_rewards_subgoal_success": datasets.Sequence(
                    datasets.Value("float64")
                ),
                "discounted_rtgs_normalised_discounted_dense_rewards_subgoal_success": datasets.Sequence(
                    datasets.Value("float64")
                ),
                "undiscounted_rtgs_normalised_discounted_dense_rewards_subgoal_success": datasets.Sequence(
                    datasets.Value("float64")
                ),
                "dense_rewards_action_failure": datasets.Sequence(datasets.Value("float64")),
                "dense_rtgs_action_failure": datasets.Sequence(datasets.Value("float64")),
                "dense_rewards": datasets.Sequence(datasets.Value("float64")),
                "dense_rtgs": datasets.Sequence(datasets.Value("float64")),
                "subgoal_successes": datasets.Sequence(datasets.Value("int64")),
                "subgoals": datasets.Value("int64"),
                "action_failures": datasets.Sequence(datasets.Value("int64")),
                "max_steps": datasets.Value("int64"),
                "episode_len": datasets.Value("int64"),
            }
        )


class EvalEpisode(PydanticBaseModel):
    task_id: int
    timesteps: list[Step]
    mission_embeddings: list[Embedding]
    mission_token_mask: list[Mask]
    rtgs: list[Rtg]
    dense_rtgs: list[Rtg]
    dense_rtgs_subgoal_success: list[Rtg]
    dense_rtgs_action_failure: list[Rtg]
    rewards: list[Reward]
    dense_rewards: list[Reward]
    dense_rewards_subgoal_success: list[Reward]
    dense_rewards_action_failure: list[Reward]
    img_obss: list[ImgObs]
    rule_feedback_embeddings: list[Embedding]
    rule_feedback_available: list[bool]
    rule_feedback_token_mask: list[Mask]
    task_feedback_embeddings: list[Embedding]
    task_feedback_available: list[bool]
    task_feedback_token_mask: list[Mask]
    instruction_embeddings: list[Embedding]
    instructions_available: list[bool]
    instruction_token_mask: list[Mask]
    actions: list[Action]
    subgoal_success_rel: float
    action_failure_rel: float
    terminated: bool
    truncated: bool
    final_reward: Reward

    @classmethod
    def dataset_features(cls, env_spec: EnvSpec) -> datasets.Features:
        return datasets.Features(
            {
                "task_id": datasets.Value("int64"),
                "timesteps": datasets.Sequence(datasets.Value("int32")),
                # "mission_embeddings": datasets.Sequence(datasets.Sequence("float32")),
                "mission_token_mask": datasets.Sequence(datasets.Value("int32")),
                "rtgs": datasets.Sequence(datasets.Value("float32")),
                "dense_rtgs": datasets.Sequence(datasets.Value("float32")),
                "dense_rtgs_subgoal_success": datasets.Sequence(datasets.Value("float32")),
                "dense_rtgs_action_failure": datasets.Sequence(datasets.Value("float32")),
                "rewards": datasets.Sequence(datasets.Value("float32")),
                "dense_rewards": datasets.Sequence(datasets.Value("float32")),
                "dense_rewards_subgoal_success": datasets.Sequence(datasets.Value("float32")),
                "dense_rewards_action_failure": datasets.Sequence(datasets.Value("float32")),
                "img_obss": datasets.Sequence(
                    datasets.Array3D(dtype="float64", shape=get_obs_shape(env_spec))
                ),
                "rule_feedback_embeddings": datasets.Sequence(datasets.Sequence("float32")),
                "rule_feedback_available": datasets.Sequence(datasets.Value("int32")),
                "rule_feedback_token_mask": datasets.Sequence(datasets.Value("int32")),
                "task_feedback_embeddings": datasets.Sequence(datasets.Sequence("float32")),
                "task_feedback_available": datasets.Sequence(datasets.Value("int32")),
                "task_feedback_token_mask": datasets.Sequence(datasets.Value("int32")),
                "instruction_embeddings": datasets.Sequence(datasets.Sequence("float32")),
                "instructions_available": datasets.Sequence(datasets.Value("int32")),
                "instruction_token_mask": datasets.Sequence(datasets.Value("int32")),
                "actions": datasets.Sequence(datasets.Value("int32")),
                "subgoal_success_rel": datasets.Value("float32"),
                "action_failure_rel": datasets.Value("float32"),
                "terminated": datasets.Value("bool"),
                "truncated": datasets.Value("bool"),
                "final_reward": datasets.Value("float32"),
            }
        )


# Episode functions
# -----------------


def get_full_path(
    env_spec: EnvSpec,
    generation_mode: GenerationMode,
    num_train_seeds: int,
    eps_per_seed: int,
    ep_dir: Path = settings.ep_dir,
) -> Path:
    task_dirname = get_task_dirname(env_spec)
    path_levels = [
        ep_dir,
        task_dirname,
        f"{num_train_seeds}x{eps_per_seed}",
        generation_mode,
    ]
    return Path(*[str(level) for level in path_levels])


def save_episode_to_disk(
    env_spec: EnvSpec,
    generation_mode: GenerationMode,
    num_train_seeds: int,
    eps_per_seed: int,
    episode_name: str,
    episode: Episode | EvalEpisode,
    ep_dir: Path = settings.ep_dir,
    replace_if_exists: bool = True,
    frames: dict[int, np.ndarray] | None = None,
) -> None:
    ep_filename = f"{episode_name}.pkl.gz"
    ep_task_dir = get_full_path(
        env_spec,
        generation_mode,
        num_train_seeds,
        eps_per_seed,
        ep_dir=ep_dir,
    )
    maybe_create_directory(ep_task_dir)
    ep_filepath = Path(ep_task_dir, ep_filename)
    if not replace_if_exists and ep_filepath.exists():
        return
    save_pickle(episode.model_dump(), ep_filepath, compress=True)
    if frames is not None:
        save_frames_to_disk(
            frames,
            ep_filepath.parent,
            episode.episode_name,
            replace_if_exists=replace_if_exists,
        )
        make_video(frames, ep_filepath.parent, f"{episode_name}_{episode.mission}")


def load_episode_from_disk(path: Path) -> dict[str, Any]:
    if "eval" not in path.name:
        try:
            return Episode.model_validate(load_pickle(path)).model_dump()
        except Exception as err:
            raise
    else:
        try:
            return EvalEpisode.model_validate(load_pickle(path)).model_dump()
        except Exception as err:
            raise


def get_episode_paths(
    env_spec: EnvSpec,
    generation_mode: GenerationMode,
    num_train_seeds: int,
    eps_per_seed: int,
    ep_dir: Path = settings.ep_dir,
) -> list[Path]:
    ep_task_dir = get_full_path(
        env_spec,
        generation_mode,
        num_train_seeds,
        eps_per_seed,
        ep_dir=ep_dir,
    )
    return list(ep_task_dir.rglob("*.pkl.gz"))


def delete_episodes_from_disk(
    env_spec: EnvSpec,
    generation_mode: GenerationMode,
    num_train_seeds: int,
    eps_per_seed: int,
    ep_dir: Path = settings.ep_dir,
) -> None:
    ep_task_dir = get_full_path(
        env_spec,
        generation_mode,
        num_train_seeds,
        eps_per_seed,
        ep_dir=ep_dir,
    )
    delete_directory(ep_task_dir)


def yield_episodes(
    paths: list[Path],
) -> Iterator[dict[str, Any]]:
    yield from map(load_episode_from_disk, paths)


def yield_subepisodes(
    paths: list[Path],
    context_length: int,
    features: datasets.Features,
) -> Iterator[dict[str, Any]]:
    for path in paths:
        episode = load_episode_from_disk(path)
        for m, n in zip(
            range(0, len(episode["timesteps"]), context_length),
            range(context_length, len(episode["timesteps"]), context_length),
            strict=False,
        ):
            sub_episode = {}
            for feature in features:
                if not isinstance(episode[feature], list):
                    if feature == "episode_name":
                        sub_episode[feature] = f"{episode['episode_name']}_{m}-{n - 1}"
                    else:
                        sub_episode[feature] = episode[feature]
                else:
                    sub_episode[feature] = episode[feature][m:n]
            yield sub_episode

        # * Yielding the final (incomplete) subepisode if the episode length is not a multiple of the context length
        if len(episode["timesteps"]) % context_length != 0:
            sub_episode = {}
            for feature in features:
                if not isinstance(episode[feature], list):
                    if feature == "episode_name":
                        sub_episode[feature] = (
                            f"{episode['episode_name']}_{len(episode['timesteps']) - len(episode['timesteps']) % context_length}-{len(episode['timesteps']) - 1}"
                        )
                    else:
                        sub_episode[feature] = episode[feature]
                else:
                    sub_episode[feature] = episode[feature][
                        -(len(episode["timesteps"]) % context_length) :
                    ]
            yield sub_episode


# Policy functions
# ----------------


def random_policy(
    feedback_env: MiniGridEnv,
    action_taken: int | None = None,
    last_action_type: str = "",
) -> tuple[Action, str]:
    # * We include the 'done' action only for the 'use_done_action' verification mode
    return int(feedback_env.action_space.sample()), "random"


def bot_policy(
    bot: Bot,
    action_taken: int,
    last_action_type: str | None = None,
    feedback_env: MiniGridEnv | None = None,
) -> Any:
    return int(bot.replan(action_taken=action_taken)), "bot"


def bot_random_policy(
    random_policy: Callable,
    bot_policy: Callable,
    random_prob: float,
    action_taken: int,
    last_action_type: str,
    feedback_env: MiniGridEnv,
) -> tuple[Action, str]:
    # * We check that the random action does not lead to the agent opening a box, which will make the box disappear irreversibly, and is not recoverable by the bot
    # * We also check that the random action does not lead to the agent toggling a door, which will make the door open, which is not picked up by the planner as subgoal completion
    while True:
        random_action, _ = random_policy(feedback_env)
        if random_action == feedback_env.actions.toggle:
            front_cell = get_front_cell(feedback_env)
            if front_cell is not None and front_cell.type in ["box", "door"]:
                continue
        break
    bot_action, _ = bot_policy(
        action_taken=action_taken,
        feedback_env=feedback_env,
        last_action_type=last_action_type,
    )
    if last_action_type == "bot" and RNG.random() < random_prob:
        return random_action, "random"
    return bot_action, "bot"


# Helper functions
# ----------------


def compose_episode_name(
    generation_mode: GenerationMode,
    seed: int,
    ep: int | None = None,
) -> str:
    return f"{generation_mode}-{seed}-{ep if ep is not None else 0}"


def normalise_rewards(rewards: list[Reward], bot_rewards: list[Reward]) -> list[Reward]:
    rewards = np.array(rewards)
    rewards_nonzero = rewards[rewards != 0]

    if len(rewards_nonzero):
        bot_rewards = np.array(bot_rewards)
        bot_rewards_nonzero = bot_rewards[bot_rewards != 0]

        assert bot_rewards_nonzero.size > 0, f"{bot_rewards_nonzero}"

        normalised_nonzero_rewards = rewards_nonzero / bot_rewards_nonzero[: len(rewards_nonzero)]

        rewards_nonzero_idx = np.where(rewards != 0)[0]
        normalised_discounted_rewards = np.zeros_like(rewards)
        for i, idx in enumerate(rewards_nonzero_idx):
            normalised_discounted_rewards[idx] = normalised_nonzero_rewards[i]

        return list(normalised_discounted_rewards)

    return rewards


# Trajectory data functions
# --------------------------


def instantiate_traj_data_dict() -> dict[str, Any]:
    return {
        "actions": [],
        "img_obss": [],
        "task_feedback": [],
        "rule_feedback": [],
        "instructions": [],
        "discounted_rewards": [],
        "undiscounted_rewards": [],
        "discounted_dense_rewards_subgoal_success": [],
        "undiscounted_dense_rewards_subgoal_success": [],
        "dense_rewards_action_failure": [],
        "dense_rewards": [],
        "subgoal_successes": [],
        "action_failures": [],
    }


def append_observation_data(
    obs: dict[str, Any],
    traj_data: dict[str, Any],
) -> dict[str, Any]:
    traj_data["img_obss"].append(
        np.asarray(torch.as_tensor(obs["image"]).permute(2, 0, 1).to(dtype=torch.float64))
    )
    traj_data["task_feedback"].append(obs["task_feedback"])
    traj_data["rule_feedback"].append(obs["rule_feedback"])
    traj_data["instructions"].append(obs["instructions"])
    return traj_data


def append_dummy_data(traj_data: dict[str, Any], feedback_env: MiniGridEnv) -> dict[str, Any]:
    random_dummy_action = int(feedback_env.action_space.sample())
    traj_data["actions"].append(random_dummy_action)
    # * Appending reward of 0.0 for the 'done' action to bias the model towards the goal-completing action. This way, the return to go for the 'done' action will be smaller than for the goal-completing action
    traj_data["discounted_rewards"].append(0.0)
    traj_data["normalised_discounted_rewards"].append(0.0)
    traj_data["undiscounted_rewards"].append(0.0)
    traj_data["discounted_dense_rewards_subgoal_success"].append(0.0)
    traj_data["normalised_discounted_dense_rewards_subgoal_success"].append(0.0)
    traj_data["undiscounted_dense_rewards_subgoal_success"].append(0.0)
    traj_data["dense_rewards_action_failure"].append(0.0)
    traj_data["dense_rewards"].append(0.0)
    traj_data["subgoal_successes"].append(False)
    traj_data["action_failures"].append(False)

    return traj_data


def finalise_termination_data(traj_data: dict[str, Any]) -> dict[str, Any]:
    terminations = get_terminations(
        traj_data["n_steps"],
        traj_data["successful_step"],
    )

    if traj_data["successful_step"] is not None:
        assert terminations[-1] == 0, (
            "The last step should not have a termination flag for successful episodes"
        )
        assert terminations[-2] == 1, (
            "The second to last step should have a termination flag for successful episodes"
        )

    traj_data["terminations"] = terminations
    traj_data["timesteps"] = get_timesteps(traj_data["n_steps"])
    traj_data["task_id"] = -1

    return traj_data


def add_returns_to_go_data(traj_data: dict[str, Any]) -> dict[str, Any]:
    # For sparse rewards
    traj_data["discounted_rtgs_discounted_rewards"] = get_rtgs(traj_data["discounted_rewards"])
    traj_data["undiscounted_rtgs_discounted_rewards"] = get_rtgs(
        traj_data["discounted_rewards"], gamma=1.0
    )
    traj_data["discounted_rtgs_undiscounted_rewards"] = get_rtgs(traj_data["undiscounted_rewards"])
    traj_data["undiscounted_rtgs_undiscounted_rewards"] = get_rtgs(
        traj_data["undiscounted_rewards"], gamma=1.0
    )
    traj_data["discounted_rtgs_normalised_discounted_rewards"] = get_rtgs(
        traj_data["normalised_discounted_rewards"]
    )
    traj_data["undiscounted_rtgs_normalised_discounted_rewards"] = get_rtgs(
        traj_data["normalised_discounted_rewards"], gamma=1.0
    )

    # For dense rewards
    # >>> Subgoal success
    traj_data["discounted_rtgs_discounted_dense_rewards_subgoal_success"] = get_rtgs(
        traj_data["discounted_dense_rewards_subgoal_success"]
    )
    traj_data["undiscounted_rtgs_discounted_dense_rewards_subgoal_success"] = get_rtgs(
        traj_data["discounted_dense_rewards_subgoal_success"], gamma=1.0
    )
    traj_data["discounted_rtgs_undiscounted_dense_rewards_subgoal_success"] = get_rtgs(
        traj_data["undiscounted_dense_rewards_subgoal_success"]
    )
    traj_data["undiscounted_rtgs_undiscounted_dense_rewards_subgoal_success"] = get_rtgs(
        traj_data["undiscounted_dense_rewards_subgoal_success"], gamma=1.0
    )
    traj_data["discounted_rtgs_normalised_discounted_dense_rewards_subgoal_success"] = get_rtgs(
        traj_data["normalised_discounted_dense_rewards_subgoal_success"]
    )
    traj_data["undiscounted_rtgs_normalised_discounted_dense_rewards_subgoal_success"] = get_rtgs(
        traj_data["normalised_discounted_dense_rewards_subgoal_success"], gamma=1.0
    )

    # >>> Action failure
    # * We add the sparse reward to the dense reward for the action failure (this assumes we are only using dense rewards for action failures, but not for subgoal successes)
    traj_data["dense_rtgs_action_failure"] = get_rtgs(
        [
            dense_reward_action_failure + sparse_reward
            for dense_reward_action_failure, sparse_reward in zip(
                traj_data["dense_rewards_action_failure"],
                traj_data["undiscounted_rewards"],
                strict=False,
            )
        ],
        gamma=1.0,
    )

    # >>> Combined
    # * We add the dense reward for subgoal success to the dense reward for action failure (this assumes the case where we use dense rewards for both subgoal successes and action failures)
    traj_data["dense_rtgs"] = get_rtgs(
        [
            dense_reward_subgoal_success + dense_reward_action_failure
            for dense_reward_subgoal_success, dense_reward_action_failure in zip(
                traj_data["undiscounted_dense_rewards_subgoal_success"],
                traj_data["dense_rewards_action_failure"],
                strict=False,
            )
        ],
        gamma=1.0,
    )

    return traj_data


def add_normalised_rewards(
    traj_data: dict[str, Any],
    sparse_bot_rewards: list[Reward],
    dense_bot_rewards: list[Reward],
) -> dict[str, Any]:
    traj_data["normalised_discounted_rewards"] = normalise_rewards(
        traj_data["discounted_rewards"], sparse_bot_rewards
    )
    traj_data["normalised_discounted_dense_rewards_subgoal_success"] = normalise_rewards(
        traj_data["discounted_dense_rewards_subgoal_success"], dense_bot_rewards
    )
    return traj_data


def traj_data_to_episode(traj_data: dict[str, Any]):
    return Episode(
        task_id=traj_data["task_id"],
        episode_name=traj_data["episode_name"],
        mission=traj_data["mission"],
        timesteps=traj_data["timesteps"],
        actions=traj_data["actions"],
        img_obss=traj_data["img_obss"],
        task_feedback=traj_data["task_feedback"],
        rule_feedback=traj_data["rule_feedback"],
        instructions=traj_data["instructions"],
        terminations=traj_data["terminations"],
        discounted_rewards=traj_data["discounted_rewards"],
        undiscounted_rewards=traj_data["undiscounted_rewards"],
        normalised_discounted_rewards=traj_data["normalised_discounted_rewards"],
        discounted_rtgs_discounted_rewards=traj_data["discounted_rtgs_discounted_rewards"],
        undiscounted_rtgs_discounted_rewards=traj_data["undiscounted_rtgs_discounted_rewards"],
        discounted_rtgs_undiscounted_rewards=traj_data["discounted_rtgs_undiscounted_rewards"],
        undiscounted_rtgs_undiscounted_rewards=traj_data["undiscounted_rtgs_undiscounted_rewards"],
        discounted_rtgs_normalised_discounted_rewards=traj_data[
            "discounted_rtgs_normalised_discounted_rewards"
        ],
        undiscounted_rtgs_normalised_discounted_rewards=traj_data[
            "undiscounted_rtgs_normalised_discounted_rewards"
        ],
        discounted_dense_rewards_subgoal_success=traj_data[
            "discounted_dense_rewards_subgoal_success"
        ],
        normalised_discounted_dense_rewards_subgoal_success=traj_data[
            "normalised_discounted_dense_rewards_subgoal_success"
        ],
        undiscounted_dense_rewards_subgoal_success=traj_data[
            "undiscounted_dense_rewards_subgoal_success"
        ],
        discounted_rtgs_discounted_dense_rewards_subgoal_success=traj_data[
            "discounted_rtgs_discounted_dense_rewards_subgoal_success"
        ],
        undiscounted_rtgs_discounted_dense_rewards_subgoal_success=traj_data[
            "undiscounted_rtgs_discounted_dense_rewards_subgoal_success"
        ],
        discounted_rtgs_undiscounted_dense_rewards_subgoal_success=traj_data[
            "discounted_rtgs_undiscounted_dense_rewards_subgoal_success"
        ],
        undiscounted_rtgs_undiscounted_dense_rewards_subgoal_success=traj_data[
            "undiscounted_rtgs_undiscounted_dense_rewards_subgoal_success"
        ],
        discounted_rtgs_normalised_discounted_dense_rewards_subgoal_success=traj_data[
            "discounted_rtgs_normalised_discounted_dense_rewards_subgoal_success"
        ],
        undiscounted_rtgs_normalised_discounted_dense_rewards_subgoal_success=traj_data[
            "undiscounted_rtgs_normalised_discounted_dense_rewards_subgoal_success"
        ],
        dense_rewards_action_failure=traj_data["dense_rewards_action_failure"],
        dense_rtgs_action_failure=traj_data["dense_rtgs_action_failure"],
        dense_rewards=traj_data["dense_rewards"],
        dense_rtgs=traj_data["dense_rtgs"],
        subgoal_successes=traj_data["subgoal_successes"],
        subgoals=traj_data["subgoals"],
        action_failures=traj_data["action_failures"],
        max_steps=traj_data["max_steps"],
        episode_len=traj_data["successful_step"] or traj_data["n_steps"],
    )


# Episode generation functions
# ----------------------------


def step_through_env(
    feedback_env: MiniGridEnv,
    traj_data: dict[str, Any],
    generation_mode: str,
    random_prob: float = 0.5,
    record_video: bool = False,
) -> tuple[dict[str, Any], dict[int, Any]]:
    policy = (
        partial(random_policy)
        if generation_mode == "random"
        else (
            partial(bot_policy, Bot(feedback_env))
            if generation_mode == "bot"
            else partial(
                bot_random_policy,
                partial(random_policy),
                partial(bot_policy, Bot(feedback_env)),
                random_prob=random_prob,
            )
        )
    )
    if record_video:
        frames = {}
        frames[0] = feedback_env.render()
    terminated, truncated = False, False
    action, last_action_type = None, "random"
    while not terminated and not truncated:
        action, last_action_type = policy(
            feedback_env=feedback_env,
            action_taken=action,
            last_action_type=last_action_type,
        )
        traj_data["actions"].append(action)

        obs, reward, terminated, truncated, info = feedback_env.step(action)
        # * The reward is saved for the same step as the action that caused it to allow for reward conditioning
        # Sparse rewards (undiscounted corresponds to a reward of 1)
        traj_data["discounted_rewards"].append(reward)
        traj_data["undiscounted_rewards"].append(np.ceil(reward))

        # Dense rewards
        # Subgoal success
        traj_data["discounted_dense_rewards_subgoal_success"].append(
            info["discounted_dense_reward_subgoal_success"]
        )
        traj_data["undiscounted_dense_rewards_subgoal_success"].append(
            info["undiscounted_dense_reward_subgoal_success"]
        )

        # Action failure
        traj_data["dense_rewards_action_failure"].append(info["dense_reward_action_failure"])

        # Combined
        traj_data["dense_rewards"].append(
            info["undiscounted_dense_reward_subgoal_success"] + info["dense_reward_action_failure"]
        )

        # * The subgoal success and action failure flags are saved for the same step as the action that caused them (as a self-imposed convention). This is for monitoring and reporting purposes, and the model will not have access to these flags.
        traj_data["subgoal_successes"].append(info["subgoal_success"])
        traj_data["action_failures"].append(info["action_failure"])

        # * The next observation and feedback are saved for the next step (unless the environment timed out)
        if not truncated:
            traj_data = append_observation_data(obs, traj_data)

        # * We account for the case where the episode is both terminated and truncated (successful on the last step), as in this case the final observation and feedback are not appended to the trajectory data previously
        if terminated and truncated:
            traj_data = append_observation_data(obs, traj_data)

        if record_video:
            frames[feedback_env.step_count] = feedback_env.render()

    traj_data["n_steps"] = feedback_env.step_count
    traj_data["max_steps"] = feedback_env.max_steps
    traj_data["subgoals"] = feedback_env.num_subtasks

    # * Setting the successful step to the one before the final step as this avoids the step with the 'done' action being flagged as the successful step
    traj_data["successful_step"] = feedback_env.step_count if terminated else None
    if record_video:
        feedback_env.close()
    else:
        frames = {}
    return traj_data, frames


def create_single_random_episode(
    feedback_env: MiniGridEnv,
    seed: int,
    episode_name: str,
    sparse_bot_rewards: list[Reward],
    dense_bot_rewards: list[Reward],
    successful: bool = False,
    random_prob: float = 0.5,
    record_video: bool = False,
) -> tuple[Episode, dict[int, Any]]:
    condition = False
    while not condition:
        traj_data = instantiate_traj_data_dict()
        initial_obs, _ = feedback_env.reset(seed=seed)
        traj_data["episode_name"] = episode_name
        traj_data["mission"] = initial_obs["mission"]
        traj_data = append_observation_data(initial_obs, traj_data)
        traj_data, frames = step_through_env(
            feedback_env,
            traj_data,
            generation_mode="random" if not successful else "bot_random",
            random_prob=random_prob,
            record_video=record_video,
        )
        if (traj_data["successful_step"] is not None and successful) or (
            traj_data["successful_step"] is None and not successful
        ):
            condition = True

    # * Add normalised rewards (not for action failure/negative rewards)
    traj_data = add_normalised_rewards(traj_data, sparse_bot_rewards, dense_bot_rewards)

    # * For successful episodes, we save the final observation, feedback and reward along with a random dummy action so that the model can learn a mapping between the final (successful) action and the final observation and feedback. We increment the number of steps to account for the final observations/rewards and the 'done' action we just added.
    if traj_data["successful_step"]:
        traj_data = append_dummy_data(traj_data, feedback_env)
        traj_data["n_steps"] += 1

    # * Finalise termination-related data
    traj_data = finalise_termination_data(traj_data)

    # * Add returns to go data
    traj_data = add_returns_to_go_data(traj_data)

    assert len(traj_data["img_obss"]) == len(traj_data["task_feedback"]), (
        f"The number of observations ({len(traj_data['img_obss'])}) should be equal to the number of task_feedback ({len(traj_data['task_feedback'])})"
    )
    assert len(traj_data["img_obss"]) == len(traj_data["rule_feedback"]), (
        f"The number of observations ({len(traj_data['img_obss'])}) should be equal to the number of rule_feedback ({len(traj_data['rule_feedback'])})"
    )
    assert len(traj_data["img_obss"]) == len(traj_data["actions"]), (
        f"The number of observations ({len(traj_data['img_obss'])}) should be equal to the number of actions ({len(traj_data['actions'])})"
    )
    assert len(traj_data["img_obss"]) == len(traj_data["discounted_rewards"]), (
        f"The number of observations ({len(traj_data['img_obss'])}) should be equal to the number of rewards ({len(traj_data['rewards'])})"
    )
    assert len(traj_data["img_obss"]) == len(
        traj_data["discounted_dense_rewards_subgoal_success"]
    ), (
        f"The number of observations ({len(traj_data['img_obss'])}) should be equal to the number of dense rewards ({len(traj_data['discounted_dense_rewards_subgoal_success'])})"
    )
    assert len(traj_data["img_obss"]) == traj_data["n_steps"], (
        f"The number of observations ({len(traj_data['img_obss'])}) should be equal to the number of steps ({traj_data['n_steps']})"
    )

    if successful:
        assert len(traj_data["img_obss"]) == traj_data["successful_step"] + 1, (
            f"The number of observations ({len(traj_data['img_obss'])}) should be equal to the successful step ({traj_data['successful_step']})"
        )
        assert traj_data["discounted_rewards"][-1] == 0.0, (
            f"The last recorded reward {traj_data['rewards'][-1]} should be 0.0 for successful episodes"
        )
        assert traj_data["discounted_rewards"][-2] != 0.0, (
            f"The second to last recorder reward {traj_data['rewards'][-2]} should be the terminal reward for successful episodes"
        )
        assert traj_data["discounted_dense_rewards_subgoal_success"][-1] == 0.0, (
            f"The last recorded dense reward {traj_data['discounted_dense_rewards_subgoal_success'][-1]} should be 0.0 for successful episodes"
        )
        assert traj_data["discounted_dense_rewards_subgoal_success"][-2] != 0.0, (
            f"The second to last recorded dense reward {traj_data['discounted_dense_rewards_subgoal_success']} should be the reward for the last subtask for successful episodes"
        )
        assert all(
            traj_data["task_feedback"][i + 1] != NO_FEEDBACK
            for i, val in enumerate(traj_data["subgoal_successes"])
            if val
        ), "All subgoal successes should have task feedback"
        if not feedback_env.verify["use_done_action"]:
            assert 6 not in traj_data["actions"], (
                "The 'done' action should not be used when verification with done is disabled"
            )
    return traj_data_to_episode(traj_data), frames


def create_single_bot_episode(
    feedback_env: MiniGridEnv,
    seed: int,
    episode_name: str,
    record_video: bool = False,
) -> tuple[Episode, dict[int, Any]]:
    traj_data = instantiate_traj_data_dict()
    initial_obs, _ = feedback_env.reset(seed=seed)
    traj_data["episode_name"] = episode_name
    traj_data["mission"] = initial_obs["mission"]
    traj_data = append_observation_data(initial_obs, traj_data)
    traj_data, frames = step_through_env(
        feedback_env, traj_data, generation_mode="bot", record_video=record_video
    )

    # * Add normalised rewards (not for action failure/negative rewards)
    traj_data = add_normalised_rewards(
        traj_data,
        traj_data["discounted_rewards"],
        traj_data["discounted_dense_rewards_subgoal_success"],
    )

    # * Since bot episodes will always be successful episodes, we save the final observation, feedback and reward along with a random dummy action so that the model can learn a mapping between the final (successful) action and the final observation and feedback. We increment the number of steps to account for the final observations/rewards and the 'done' action we just added.
    traj_data = append_dummy_data(traj_data, feedback_env)
    traj_data["n_steps"] += 1

    # * Finalise termination-related data
    traj_data = finalise_termination_data(traj_data)

    # * Add returns to go data
    traj_data = add_returns_to_go_data(traj_data)

    assert traj_data["n_steps"] <= traj_data["max_steps"] + 1, (
        f"The number of steps ({traj_data['n_steps']}) should be equal to or smaller than the environment step budget (+1 for succcessful episodes) ({traj_data['max_steps']})"
    )
    assert len(traj_data["img_obss"]) == len(traj_data["task_feedback"]), (
        f"The number of observations ({len(traj_data['img_obss'])}) should be equal to the number of task_feedback ({len(traj_data['task_feedback'])})"
    )
    assert len(traj_data["img_obss"]) == len(traj_data["rule_feedback"]), (
        f"The number of observations ({len(traj_data['img_obss'])}) should be equal to the number of rule_feedback ({len(traj_data['rule_feedback'])})"
    )
    assert len(traj_data["img_obss"]) == len(traj_data["actions"]), (
        f"The number of observations ({len(traj_data['img_obss'])}) should be equal to the number of actions ({len(traj_data['actions'])})"
    )
    assert len(traj_data["img_obss"]) == len(traj_data["discounted_rewards"]), (
        f"The number of observations ({len(traj_data['img_obss'])}) should be equal to the number of rewards ({len(traj_data['rewards'])})"
    )
    assert len(traj_data["img_obss"]) == len(
        traj_data["discounted_dense_rewards_subgoal_success"]
    ), (
        f"The number of observations ({len(traj_data['img_obss'])}) should be equal to the number of dense rewards ({len(traj_data['discounted_dense_rewards_subgoal_success'])})"
    )
    assert len(traj_data["img_obss"]) == traj_data["n_steps"], (
        f"The number of observations ({len(traj_data['img_obss'])}) should be equal to the number of steps ({traj_data['n_steps']})"
    )
    assert len(traj_data["img_obss"]) == traj_data["successful_step"] + 1, (
        f"The number of observations ({len(traj_data['img_obss'])}) should be equal to the successful step ({traj_data['successful_step']})"
    )
    assert traj_data["discounted_rewards"][-1] == 0.0, (
        f"The last recorded reward {traj_data['rewards'][-1]} should be 0.0 for successful episodes"
    )
    assert traj_data["discounted_rewards"][-2] != 0.0, (
        f"The second to last recorder reward {traj_data['rewards'][-2]} should be the terminal reward for successful episodes"
    )
    assert traj_data["discounted_dense_rewards_subgoal_success"][-1] == 0.0, (
        f"The last recorded dense reward {traj_data['discounted_dense_rewards_subgoal_success'][-1]} should be 0.0 for successful episodes"
    )
    assert traj_data["discounted_dense_rewards_subgoal_success"][-2] != 0.0, (
        f"The second to last recorded dense reward {traj_data['discounted_dense_rewards_subgoal_success']} should be the reward for the last subtask for successful episodes"
    )
    assert all(
        traj_data["task_feedback"][i + 1] != NO_FEEDBACK
        for i, val in enumerate(traj_data["subgoal_successes"])
        if val
    ), "All subgoal successes should have task feedback"
    assert sum(traj_data["normalised_discounted_rewards"]) == 1.0, (
        f"For bot episodes, the normalised sparse reward should be 1.0 but is {sum(traj_data['normalised_discounted_rewards'])}"
    )
    assert traj_data["undiscounted_rtgs_normalised_discounted_rewards"][0] == 1.0, (
        f"For bot episodes, the undiscounted RTG for the normalised sparse reward at the first step should be 1.0 but is {traj_data['undiscounted_rtgs_normalised_discounted_rewards'][0]}"
    )
    cumulative_dense_rewards = float(traj_data["subgoals"])
    assert (
        sum(traj_data["normalised_discounted_dense_rewards_subgoal_success"])
        == cumulative_dense_rewards
    ), (
        f"For bot episodes, the sum of the normalised dense reward should be {cumulative_dense_rewards}, but for mission {traj_data['mission']}, the cumulative sum is {sum(traj_data['normalised_discounted_dense_rewards_subgoal_success'])}"
    )
    assert (
        traj_data["undiscounted_rtgs_normalised_discounted_dense_rewards_subgoal_success"][0]
        == cumulative_dense_rewards
    ), (
        f"For bot episodes, the undiscounted RTG for the normalised dense reward at the first step should be {cumulative_dense_rewards} but is {traj_data['undiscounted_rtgs_normalised_discounted_dense_rewards_subgoal_success'][0]}"
    )

    return traj_data_to_episode(traj_data), frames


def create_and_save_n_episodes(
    rgb_env: MiniGridEnv,
    env_spec: EnvSpec,
    num_train_seeds: int,
    eps_per_seed: int = 1,
    record_video: bool = False,
    overwrite_existing_dirs: bool = True,
) -> None:
    feedback_env = FeedbackWrapper(
        rgb_env,
        task_feedback_fn=get_task_feedback,
        rule_feedback_fn=get_rule_feedback,
    )
    save_after_seeds = 1000
    collected_episodes: dict[str, Any] = {}
    if record_video:
        collected_frames: dict[str, Any] = {}
    for seed in tqdm(range(num_train_seeds)):
        feedback_env.reset(seed=seed)
        if feedback_env.max_steps > 64:
            save_after_seeds = 200
        for ep in range(eps_per_seed):
            # * Successful episodes from bot actions
            bot_episode_name = compose_episode_name(
                generation_mode="bot",
                seed=seed,
            )
            bot_episode, bot_episode_frames = create_single_bot_episode(
                feedback_env, seed, bot_episode_name, record_video=record_video
            )
            collected_episodes[bot_episode.episode_name] = bot_episode
            if record_video:
                collected_frames[bot_episode.episode_name] = bot_episode_frames

            # * Unsuccessful episodes from random actions
            random_failure_episode_name = compose_episode_name(
                generation_mode="random_failure",
                seed=seed,
                ep=ep,
            )
            (
                random_failure_episode,
                random_failure_episode_frames,
            ) = create_single_random_episode(
                feedback_env,
                seed,
                random_failure_episode_name,
                bot_episode.discounted_rewards,
                bot_episode.discounted_dense_rewards_subgoal_success,
                successful=False,
                record_video=record_video,
            )
            collected_episodes[random_failure_episode.episode_name] = random_failure_episode
            if record_video:
                collected_frames[random_failure_episode.episode_name] = (
                    random_failure_episode_frames
                )

            # * We leverage a mix of bot and random actions to generate additional successful episodes (besides the bot episodes, which are guaranteed to be successful) as only random actions do not lead to successful episodes for many harder tasks)
            bot_random_episode_name = compose_episode_name(
                generation_mode="bot_random",
                seed=seed,
                ep=ep,
            )
            (
                bot_random_episode,
                bot_random_episode_frames,
            ) = create_single_random_episode(
                feedback_env,
                seed,
                bot_random_episode_name,
                bot_episode.discounted_rewards,
                bot_episode.discounted_dense_rewards_subgoal_success,
                successful=True,
                record_video=record_video,
            )
            collected_episodes[bot_random_episode.episode_name] = bot_random_episode
            if record_video:
                collected_frames[bot_random_episode.episode_name] = bot_random_episode_frames

            # * We generate additional successful episodes using a higher probability of random actions
            bot_random_episode_2_name = compose_episode_name(
                generation_mode="bot_random_2",
                seed=seed,
                ep=ep,
            )
            (
                bot_random_episode_2,
                bot_random_episode_2_frames,
            ) = create_single_random_episode(
                feedback_env,
                seed,
                bot_random_episode_2_name,
                bot_episode.discounted_rewards,
                bot_episode.discounted_dense_rewards_subgoal_success,
                successful=True,
                random_prob=0.75,
                record_video=record_video,
            )
            collected_episodes[bot_random_episode_2.episode_name] = bot_random_episode_2
            if record_video:
                collected_frames[bot_random_episode_2.episode_name] = bot_random_episode_2_frames
        if (seed + 1) % save_after_seeds == 0 or (seed + 1) == num_train_seeds:
            assert len({episode.actions[-1] for episode in collected_episodes.values()}) > 1, (
                "The last action should not be the same for all episodes"
            )
            for episode_name, episode in collected_episodes.items():
                episode.task_id = CONFIG_ID_LOOKUP[env_spec]
                save_episode_to_disk(
                    env_spec=env_spec,
                    generation_mode=cast(GenerationMode, episode_name.split("-")[0]),
                    num_train_seeds=num_train_seeds,
                    eps_per_seed=eps_per_seed,
                    episode_name=episode_name,
                    episode=episode,
                    frames=collected_frames[episode_name] if record_video else None,
                    replace_if_exists=overwrite_existing_dirs,
                )
            collected_episodes = {}
