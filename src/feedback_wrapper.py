from collections.abc import Callable
from functools import partial
from typing import Any, Literal, cast

from minigrid.minigrid_env import MiniGridEnv

from src.feedback_verifiers import (
    NO_FEEDBACK,
    NO_INSTRS,
    get_subtasks,
    random_feedback_wrapper,
)
from src.type_aliases import Action


class FeedbackWrapper:
    def __init__(
        self,
        env: MiniGridEnv,
        task_feedback_fn: Callable,
        rule_feedback_fn: Callable,
        random_feedback: bool | Literal["english", "lorem"] = False,
        replace_only: bool = False,
        random_prob: float = 0.0,
        random_feedback_cache: dict[str, list[str]] | None = None,
    ) -> None:
        self.env = env
        self.task_feedback_fn = cast(
            Callable,
            (
                task_feedback_fn
                if not random_feedback
                else partial(
                    random_feedback_wrapper,
                    random_type=random_feedback,
                    replace_only=replace_only,
                    random_prob=random_prob,
                    random_cache=random_feedback_cache,
                    task_feedback_fn=task_feedback_fn,
                    rule_feedback_fn=None,
                )
            ),
        )
        self.rule_feedback_fn = cast(
            Callable,
            (
                rule_feedback_fn
                if not random_feedback
                else partial(
                    random_feedback_wrapper,
                    random_type=random_feedback,
                    replace_only=replace_only,
                    random_prob=random_prob,
                    random_cache=random_feedback_cache,
                    task_feedback_fn=None,
                    rule_feedback_fn=rule_feedback_fn,
                )
            ),
        )
        self.subtasks: list = []
        self.subinstrs: list = []
        self.num_subtasks: int = 0
        self.last_success_step: int = 0

    def step(self, action: Action) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        rule_feedback, action_failure = self.rule_feedback_fn(action=action, env=self.env)
        previous_step_carrying = self.env.carrying
        observation, reward, terminated, truncated, _ = self.env.step(action)

        (
            task_feedback,
            subgoal_success,
            subtasks,
            subinstrs,
            instrs,
        ) = self.task_feedback_fn(
            action=action,
            subtasks=self.subtasks,
            subinstrs=self.subinstrs,
            env=self.env,
            previous_step_carrying=previous_step_carrying,
        )

        observation["task_feedback"] = task_feedback
        observation["instructions"] = instrs
        observation["subgoal_success"] = int(subgoal_success)

        observation["rule_feedback"] = rule_feedback
        observation["action_failure"] = int(action_failure)

        if subgoal_success:
            # * We assign a positive reward for subtask successess
            discounted_dense_reward_subgoal_success = self._intermediate_reward(
                reason="subgoal_success"
            )
            undiscounted_dense_reward_subgoal_success = self._intermediate_reward(
                reason="subgoal_success", gamma=0.0
            )
            dense_reward_action_failure = 0.0
        elif action_failure:
            # * We assign a small negative reward for action failures
            dense_reward_action_failure = self._intermediate_reward(reason="action_failure")
            discounted_dense_reward_subgoal_success = 0.0
            undiscounted_dense_reward_subgoal_success = 0.0
        else:
            discounted_dense_reward_subgoal_success = 0.0
            undiscounted_dense_reward_subgoal_success = 0.0
            dense_reward_action_failure = 0.0

        self.subtasks, self.subinstrs = subtasks, subinstrs

        info = {
            "discounted_dense_reward_subgoal_success": discounted_dense_reward_subgoal_success,
            "undiscounted_dense_reward_subgoal_success": undiscounted_dense_reward_subgoal_success,
            "subgoal_success": subgoal_success,
            "dense_reward_action_failure": dense_reward_action_failure,
            "action_failure": action_failure,
        }
        if truncated and self.done_count + self.env.steps_remaining >= 0:
            truncated = False

        return observation, reward, terminated, truncated, info

    def reset(self, seed: int | None = None) -> tuple[Any, dict[str, Any]]:
        if seed is not None:
            observation, info = self.env.reset(seed=seed)
        else:
            observation, info = self.env.reset()
        observation["task_feedback"] = NO_FEEDBACK
        observation["instructions"] = NO_INSTRS
        observation["rule_feedback"] = NO_FEEDBACK

        self.subtasks = get_subtasks(self.env.instrs, self.env)
        self.subinstrs = [
            [subtask.surface(env=self.env) for subtask in subtask_stack]
            for subtask_stack in self.subtasks
        ]
        self.num_subtasks = len(self.subtasks[0])
        self.last_success_step = 0

        self.done_count = 0

        return observation, info

    def render(self) -> Any:
        return self.env.render()

    def close(self) -> None:
        self.env.close()

    def _intermediate_reward(self, reason: str, gamma: float = 0.9) -> float:
        steps_since_last_success = self.env.step_count - self.last_success_step
        self.last_success_step = self.env.step_count
        # * We use the same reward discounting as in the BabyAI paper (0.9), but counting the steps since the last subgoal success (rather than absolute step count)
        if reason == "subgoal_success":
            return (1 / self.num_subtasks) - gamma * (
                steps_since_last_success / self.env.max_steps
            )
        # * We use a small negative reward for action failures
        return -0.01

    def __getattr__(self, name: str):
        return getattr(self.env, name)
