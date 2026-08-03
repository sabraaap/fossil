import time

import hydra
import loguru
from dotenv import load_dotenv
from lightning import seed_everything
from omegaconf import DictConfig

from src.experiment_registry import RQ_CONFIG_NAMES
from src.config_datamodels.gen_episodes import GenEpisodesConfig
from src.episodes import create_and_save_n_episodes
from src.settings import settings
from src.utils import create_rgb_env, maybe_convert_str_None

load_dotenv()


@hydra.main(
    version_base=None,
    config_path="../../config/hydra",
    config_name="transformer_config",
)
def gen_episodes(cfg: DictConfig) -> None:
    seed_everything(settings.global_seed, workers=True)

    cfg = maybe_convert_str_None(cfg)
    config = GenEpisodesConfig(**cfg.data, **cfg.model, **cfg.evaluation)

    env_specs = [config.env_spec] if config.rq is None else RQ_CONFIG_NAMES[config.rq]["train"]

    for env_spec in env_specs:
        loguru.logger.info(
            f"Creating episodes for {config.num_train_seeds} seeds of {env_spec}..."
        )

        rgb_env = create_rgb_env(
            env_spec, done_success_verification=config.done_success_verification
        )

        if not config.done_success_verification:
            assert not rgb_env.action_space.contains(6) and len(rgb_env.actions) == 6, (
                f"Action space for {env_spec} should be 6 (actions 0-5), but is {len(rgb_env.actions)}"
            )
        else:
            assert rgb_env.action_space.contains(6) and len(rgb_env.actions) == 7, (
                f"Action space for {env_spec} should be 7 (actions 0-6), but is {len(rgb_env.actions)}"
            )

        create_and_save_n_episodes(
            rgb_env=rgb_env,
            env_spec=env_spec,
            num_train_seeds=config.num_train_seeds,
            eps_per_seed=config.eps_per_seed,
            record_video=config.record_video,
            overwrite_existing_dirs=config.overwrite_existing_dirs,
        )
        loguru.logger.info(
            f"Episodes {'and videos ' if config.record_video else ''}for {env_spec} created and saved."
        )

    # Config values used
    # ------------------

    loguru.logger.info("VALUES PASSED IN CONFIG:")
    loguru.logger.info("VALUES PASSED IN SETTINGS:")


if __name__ == "__main__":
    st = time.time()
    gen_episodes()
    et = time.time()
    loguru.logger.info(
        f"Episodes took {time.strftime('%H:%M:%S', time.gmtime(et - st))} to be generated and saved to disk"
    )
