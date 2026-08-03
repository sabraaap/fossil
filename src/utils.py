import collections
import os
import platform
import random
import re
import sys
import time
from enum import IntEnum
from itertools import accumulate
from pathlib import Path
from typing import Any, Callable, Literal

import cv2
import gymnasium as gym
import loguru
import numpy as np
import torch
from minigrid.minigrid_env import MiniGridEnv
from minigrid.wrappers import RGBImgPartialObsWrapper
from omegaconf import DictConfig
from pydantic import BaseModel
from requests.exceptions import ConnectionError, HTTPError, RequestException, Timeout
from torch.optim.lr_scheduler import LRScheduler, SequentialLR

import babyai_xgen  # noqa: F401
from babyai_xgen import ENV_ID
from babyai_xgen.config_kwargs.babyai_standard_levels.config_mapping import (
    CONFIG_MAPPING as standard_config_mapping,
    CONFIG_NAMES as standard_config_names,
)
from src.experiment_registry import (
    CONFIG_MAPPING as experiment_config_mapping,
    CONFIG_NAMES as experiment_config_names,
)
from src.io import save_pickle
from src.settings import settings
from src.type_aliases import EnvSpec

gym.logger.set_level(40)

DEVICE = torch.device(settings.accelerator)


class PydanticBaseModel(BaseModel):
    class Config:
        arbitrary_types_allowed = True


def get_obs_space(env_spec: EnvSpec) -> gym.spaces.Box:
    env = create_rgb_env(env_spec)
    return env.observation_space


# * We set a default value for the env_spec parameter as we may call this function without access to a specific environment
def get_obs_shape(env_spec: EnvSpec) -> tuple[int, ...]:
    env = create_rgb_env(env_spec)
    obs_shape = torch.as_tensor(env.observation_space.sample()["image"]).permute(2, 0, 1).shape
    return tuple(obs_shape)


def get_num_actions(env_spec: EnvSpec, done_success_verification: bool = False) -> int:
    env = create_rgb_env(env_spec, done_success_verification)
    return env.action_space.n


def get_max_episode_steps(env_spec: EnvSpec) -> int:
    env = create_rgb_env(env_spec)
    env.reset()
    return env.max_steps


def get_timesteps(step_count: int) -> list[int]:
    return list(range(step_count))


def get_terminations(step_count: int, successful_step: int) -> list[int]:
    # * We account for the 0-indexing of data when using the successful_step variable
    return (
        [int((successful_step - 1) == i) for i in range(step_count)]
        if successful_step
        else [int(False) for i in range(step_count)]
    )


def maybe_discount_cumsum(x, gamma):
    return list(accumulate(reversed(x), lambda a, b: (gamma * a) + b))[::-1]


def get_rtgs(rewards: list[float], gamma: float = 0.99) -> list[float]:
    cum_sum = maybe_discount_cumsum(rewards, gamma)
    # * We ensure that the rewards are non-negative (which could technically happen when using the negative action failure rewards)
    return [max(0, val) for val in cum_sum]


def create_rgb_env(
    env_spec: EnvSpec,
    done_success_verification: bool = False,
    strict_success_verification: bool = False,
    env_type: Literal["experiment", "standard"] = "experiment",
    reset_seed: int | None = None,
    global_seed: int = settings.global_seed,
) -> MiniGridEnv:
    assert env_spec in experiment_config_names or env_spec in standard_config_names
    config_mapping = (
        experiment_config_mapping[env_spec]
        if env_type == "experiment"
        else standard_config_mapping[env_spec]
    )
    config_mapping["verify"] = {
        "use_done_action": done_success_verification,
        "strict": strict_success_verification,
    }
    env = gym.make(ENV_ID, **config_mapping, render_mode="rgb_array")
    rgb_env = RGBImgPartialObsWrapper(env)
    if not done_success_verification:
        rgb_env.actions = ActionsWithoutDone
        rgb_env.action_space = gym.spaces.Discrete(len(rgb_env.actions))
    rgb_env.action_space.seed(seed=reset_seed if reset_seed is not None else global_seed)
    if reset_seed is not None:
        rgb_env.reset(seed=reset_seed)
    return rgb_env


def save_frames_to_disk(
    frames: dict[int, np.ndarray],
    output_dir: Path,
    id: int | str,
    replace_if_exists: bool = True,
) -> None:
    frames_filename = f"{id}-frames.pkl"
    frames_filepath = output_dir.joinpath(frames_filename)
    if not replace_if_exists and frames_filepath.exists():
        return
    save_pickle(frames, frames_filepath)


def make_video(frames: dict[int, np.ndarray], output_dir: Path, id: int | str) -> None:
    video_filename = f"{id}-video.mp4"
    video_filepath = output_dir.joinpath(video_filename)
    frames_list = list(frames.values())
    fourcc_codec = "avc1" if platform.system() == "Darwin" else "mp4v"
    if len(frames_list) > 0:
        frame_shape = frames_list[0].shape
        video = cv2.VideoWriter(
            str(video_filepath),
            cv2.VideoWriter.fourcc(*fourcc_codec),
            30,
            (frame_shape[1], frame_shape[0]),
        )
        for frame in frames_list:
            bgr_frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            video.write(bgr_frame)
        video.release()


def format_frames_for_video(frames: dict[int, np.ndarray]) -> np.array:
    return np.asarray(
        [np.transpose(frame, (2, 0, 1)) for frame in frames.values()], dtype=np.uint8
    )


def blockPrint() -> None:
    sys.stdout = open(os.devnull, "w")


def enablePrint() -> None:
    sys.stdout = sys.__stdout__


class ActionsWithoutDone(IntEnum):
    # Turn left, turn right, move forward
    left = 0
    right = 1
    forward = 2
    # Pick up an object
    pickup = 3
    # Drop an object
    drop = 4
    # Toggle/activate an object
    toggle = 5


def maybe_convert_str_None(config: DictConfig) -> DictConfig:
    """Convert string 'None' values to actual None in the config recursively."""
    if isinstance(config, DictConfig):
        for key, value in dict(config).items():
            if value == "None":
                config[key] = None
            elif value == "":
                config[key] = None
            elif isinstance(value, (DictConfig, dict)):
                config[key] = maybe_convert_str_None(value)
            elif isinstance(value, list):
                config[key] = [
                    maybe_convert_str_None(item)
                    if isinstance(item, (DictConfig, dict))
                    else None
                    if item == "None"
                    else item
                    for item in value
                ]
    return config


def make_lr_scheduler(
    warmup: bool,
    warmup_ratio: float,
    decay: bool,
    total_epochs: int,
    optimizer: torch.optim.Optimizer,
) -> LRScheduler | SequentialLR | None:
    warmup_iters = int(warmup_ratio * total_epochs)
    lr_warmup = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=1e-6, total_iters=warmup_iters
    )
    lr_decay = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, total_epochs - warmup_iters)
    if warmup and decay:
        return torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[
                torch.optim.lr_scheduler.LinearLR(
                    optimizer, start_factor=1e-6, total_iters=warmup_iters
                ),
                torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=total_epochs - warmup_iters, eta_min=1e-6
                ),
            ],
            milestones=[warmup_iters],
        )
    if warmup:
        return lr_warmup
    if decay:
        return lr_decay
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda epoch: 1.0)


def api_call_with_retry(api_call: Callable, max_retries: int = 8) -> Any:
    for i in range(max_retries):
        try:
            return api_call()
        except (
            HTTPError,
            ConnectionError,
            Timeout,
            RequestException,
        ) as e:
            loguru.logger.error(f"API call failed with error: {e}")
            if i < max_retries - 1:
                wait_time = 2**i + random.uniform(0, 1)  # Exponential backoff
                time.sleep(wait_time)
            else:
                raise RuntimeError("Max retries reached. API unavailable.") from e
    return None


def is_close_to_eval_interval(
    current_num_eps, prev_num_eps, base_interval: int = 3072, n_intervals: int = 4
) -> bool:
    delta = current_num_eps - prev_num_eps
    print(f"current_num_eps: {current_num_eps}")
    print(f"prev_num_eps: {prev_num_eps}")

    for n in range(n_intervals):
        interval_plus_delta = base_interval + delta

        if current_num_eps >= base_interval and current_num_eps < interval_plus_delta:
            return True
        base_interval *= 2
    return False
