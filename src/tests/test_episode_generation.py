import pytest

from src.episodes import Episode, create_single_bot_episode, create_single_random_episode
from src.feedback_verifiers import get_rule_feedback, get_task_feedback
from src.feedback_wrapper import FeedbackWrapper
from src.utils import create_rgb_env

pytestmark = pytest.mark.slow

# These are the experiment presets historically exercised by the episode-generation
# tests. The maze presets have separate environment-instantiation coverage because the
# BabyAI bot does not support every maze topology.
EPISODE_CONFIGS = (
    "GoToSimilarDistsUniqueGoalStrictlyColorType",
    "GoToSimilarDistsUniqueGoalStrictlyColorTypeOOD",
    "GoToSimilarDistsUniqueGoalStrictlyOnlyColor",
    "GoToSimilarDistsUniqueGoalStrictlyOnlyColorOOD",
    "PickupSimilarDistsUniqueGoalStrictlyColorType",
    "PickupSimilarDistsUniqueGoalStrictlyColorTypeOOD",
    "PickupSimilarDistsUniqueGoalStrictlyOnlyColor",
    "PickupSimilarDistsUniqueGoalStrictlyOnlyColorOOD",
    "PutNextSimilarDistsUniqueGoalStrictlyColorType",
    "PutNextSimilarDistsUniqueGoalStrictlyColorTypeOOD1",
    "PutNextSimilarDistsUniqueGoalStrictlyColorTypeOOD2",
    "PutNextSimilarDistsUniqueGoalStrictlyOnlyColor",
    "PutNextSimilarDistsUniqueGoalStrictlyOnlyColorOOD1",
    "PutNextSimilarDistsUniqueGoalStrictlyOnlyColorOOD2",
    "GoToSimilarDistsUniqueGoalStrictlyLoc",
    "GoToSimilarDistsUniqueGoalStrictlyLocOOD",
    "GoToEasySeqAndSimilarDistsUniqueGoalStrictlyLocMultipleLocs",
    "PickupSimilarDistsUniqueGoalStrictlyLoc",
    "PickupSimilarDistsUniqueGoalStrictlyLocOOD",
    "PickupEasySeqAndSimilarDistsUniqueGoalStrictlyLocMultipleLocs",
    "PutNextSimilarDistsUniqueGoalStrictlyLoc",
    "PutNextSimilarDistsUniqueGoalStrictlyLocOOD",
    "PutNextSimilarDistsUniqueGoalStrictlyLocOOD2",
    "PutNextEasySeqAndSimilarDistsUniqueGoalStrictlyLocMultipleLocs",
    "PickupEasySeqAnd",
    "PickupEasySeqBefore",
    "PickupEasySeqAfter",
    "PickupMediumSeqBefore",
    "PickupMediumSeqAfter",
    "Pickup",
    "PickupN16",
    "PickupS12",
)


def _make_feedback_env(config_name: str) -> FeedbackWrapper:
    return FeedbackWrapper(
        create_rgb_env(config_name),
        task_feedback_fn=get_task_feedback,
        rule_feedback_fn=get_rule_feedback,
    )


def _create_random_episode(
    config_name: str, seed: int, *, successful: bool
) -> tuple[FeedbackWrapper, Episode]:
    feedback_env = _make_feedback_env(config_name)
    bot_episode, _ = create_single_bot_episode(feedback_env, seed, "test-bot-baseline")
    episode, _ = create_single_random_episode(
        feedback_env,
        seed,
        "test-random",
        bot_episode.discounted_rewards,
        bot_episode.discounted_dense_rewards_subgoal_success,
        successful=successful,
    )
    return feedback_env, episode


@pytest.mark.parametrize("config_name", EPISODE_CONFIGS)
@pytest.mark.timeout(120)
def test_bot_completes_supported_experiments(config_name: str) -> None:
    for seed in range(100):
        feedback_env = _make_feedback_env(config_name)
        try:
            episode, _ = create_single_bot_episode(feedback_env, seed, "test-bot")
        except Exception as error:
            raise AssertionError(f"{config_name=} {seed=}") from error
        assert episode.terminations[-2] == 1, f"{config_name=} {seed=}"


@pytest.mark.parametrize("config_name", EPISODE_CONFIGS)
@pytest.mark.timeout(120)
def test_bot_random_generates_successful_episodes(config_name: str) -> None:
    for seed in range(100):
        try:
            _, episode = _create_random_episode(config_name, seed, successful=True)
        except Exception as error:
            raise AssertionError(f"{config_name=} {seed=}") from error
        assert episode.terminations[-2] == 1, f"{config_name=} {seed=}"


@pytest.mark.parametrize("config_name", EPISODE_CONFIGS)
@pytest.mark.timeout(120)
def test_random_episodes_respect_step_budget(config_name: str) -> None:
    for seed in range(10):
        try:
            feedback_env, episode = _create_random_episode(config_name, seed, successful=False)
        except Exception as error:
            raise AssertionError(f"{config_name=} {seed=}") from error
        assert (
            episode.episode_len <= feedback_env.max_steps + 1
        ), f"{config_name=} {seed=} {episode.episode_len=} {feedback_env.max_steps=}"
        assert (
            feedback_env.max_steps == episode.max_steps
        ), f"{config_name=} {seed=} {episode.max_steps=} {feedback_env.max_steps=}"
