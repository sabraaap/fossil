import itertools
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import gymnasium as gym
import pygame
from minigrid.core.actions import Actions
from minigrid.manual_control import ManualControl
from PIL import Image

from babyai_xgen import ENV_ID

from src.experiment_registry import CONFIG_MAPPING
from src.feedback_verifiers import get_rule_feedback, get_task_feedback
from src.feedback_wrapper import FeedbackWrapper
from src.settings import settings
from src.type_aliases import EnvSpec

gym.logger.set_level(40)


ACTION_TO_STR = {
    0: "left",
    1: "right",
    2: "forward",
    3: "pickup",
    4: "drop",
    5: "toggle",
    6: "done",
}


class DemoManualControl(ManualControl):
    # * Adapted from minigrid.manual_control.ManualControl
    def __init__(
        self,
        env_spec: EnvSpec,
        seed: int | None = None,
        intermediate_rewards: bool | Literal["subgoal_success", "action_failure"] = False,
        random_feedback: bool | Literal["english", "lorem"] = False,
        random_prob: float = 0.0,
        record: bool = False,
        speed: float = 1.0,
        save_log: bool = False,
        reset_env: bool = False,
    ) -> None:
        self.env_spec = env_spec
        self.seed = seed
        self.intermediate_rewards = intermediate_rewards
        self.random_feedback = random_feedback
        self.random_prob = random_prob
        self.env = self._make_env(env_spec)
        super().__init__(self.env, seed)
        self.record = record
        self.speed = speed
        self.save_log = save_log
        self.reset_env = reset_env
        self.save_dir = self._get_save_dir()
        self.date = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        if self.save_log:
            logging.basicConfig(
                filename=f"{self.save_dir}/{self.date}_{self.env_spec}.log",
                level=logging.INFO,
                force=True,
            )
            self.logger = logging.getLogger(__name__)
        self.actions: list[Actions] = []
        self.frames: list[Any] = []

    def _get_save_dir(self):
        project_dir = settings.project_dir
        save_dir = Path(project_dir, "demos")
        if not save_dir.exists():
            save_dir.mkdir(parents=True, exist_ok=True)
        else:
            pass
        return save_dir

    def _make_env(
        self,
        env_spec: EnvSpec,
        render_mode: str = "human",
    ):
        return gym.make(
            ENV_ID, **CONFIG_MAPPING[env_spec], render_mode=render_mode
        )

    def reset(self, seed: int | None) -> None:
        self.actions = []
        self.frames = []
        self.date = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.env = FeedbackWrapper(
            self.env,
            task_feedback_fn=get_task_feedback,
            rule_feedback_fn=get_rule_feedback,
            random_feedback=self.random_feedback,
            random_prob=self.random_prob,
        )
        self.env.reset(seed=seed)
        mission = self.env.mission
        message = f"step=0, mission='{mission}'"
        if self.save_log:
            self.logger.info(message)
        self.env.render()

    def start(self) -> None:
        # * We override the start method from minigrid.manual_control.ManualControl. This is to allow quitting with closing the window and executing code outside of start().

        self.reset(self.seed)

        while not self.closed:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self._close_window()
                if event.type == pygame.KEYDOWN:
                    event.key = pygame.key.name(int(event.key))
                    if event.key == "escape":
                        self._close_window()
                        break
                    if event.key == "r":
                        if self.reset_env:
                            if self.record:
                                self.replay_episode()
                            self.reset(self.seed)
                        else:
                            self._close_window()
                    if event.key == "return":
                        event.key = "enter"
                    self.key_handler(event)

    def _close_window(self) -> None:
        if self.record:
            self.replay_episode()
        self.env.close()
        pygame.quit()
        sys.exit()

    def step(self, action: Actions) -> None:
        obs, reward, terminated, truncated, info = self.env.step(action)
        if self.intermediate_rewards is True or self.intermediate_rewards == "subgoal_success":
            reward += info["subgoal_success_intermediate_reward"]
        if self.intermediate_rewards is True or self.intermediate_rewards == "action_failure":
            reward += info["action_fail_intermediate_reward"]

        self.actions.append(action)
        message = f"step={self.env.step_count}/{self.env.max_steps} ({self.env.steps_remaining} remaining), action={ACTION_TO_STR[action]}, feedback={obs['task_feedback'] or obs['rule_feedback']}, instrs={obs['instructions']}, reward={reward:.6f}"

        if not (terminated or truncated):
            if self.save_log:
                self.logger.info(message)
            self.env.render()
        else:
            message += ", terminated" if terminated else ", truncated"
            if self.save_log:
                self.logger.info(message)
            if self.reset_env:
                if self.record:
                    self.replay_episode()
                self.reset(self.seed)
            else:
                self._close_window()

    def replay_episode(self) -> None:
        rgb_env = self._make_env(self.env_spec, render_mode="rgb_array")
        rgb_env.reset(seed=self.seed)
        self.frames.append(Image.fromarray(rgb_env.render()))
        for action in self.actions:
            rgb_env.step(action)
            self.frames.append(Image.fromarray(rgb_env.render()))
        self.save_images()
        self.save_gif()

    def save_images(self) -> None:
        for i, frame in enumerate(self.frames):
            save_path = f"{self.save_dir}/{self.date}_{self.env_spec}_step-{i!s}"
            frame.save(save_path + ".pdf")
            frame.save(save_path + ".png")

    def save_gif(self) -> None:
        save_path = f"{self.save_dir}/{self.date}_{self.env_spec}.gif"
        frames_extended = list(
            itertools.chain.from_iterable(
                itertools.repeat(f, int(10 / self.speed)) for f in self.frames
            )
        )
        frames_extended[0].save(
            save_path,
            save_all=True,
            append_images=frames_extended[1:],
            duration=len(frames_extended),
            loop=0,
        )
