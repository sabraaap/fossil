import pprint

import hydra
from dotenv import load_dotenv
from lightning import seed_everything
from omegaconf import DictConfig, OmegaConf

from src import settings
from src.config_datamodels.manual_control import ManualControlConfig
from src.manual_control import DemoManualControl
from src.utils import maybe_convert_str_None

load_dotenv()


@hydra.main(
    version_base=None,
    config_path="../../config/hydra",
    config_name="manual_control_config",
)
def run_manual_control(cfg: DictConfig) -> None:
    seed_everything(cfg.manual_control.seed, workers=True)

    cfg = maybe_convert_str_None(cfg)
    config = ManualControlConfig(**cfg.manual_control)

    manual_control = DemoManualControl(
        env_spec=config.env_spec,
        seed=config.seed,
        record=config.record,
        speed=config.speed,
        save_log=config.save_log,
        intermediate_rewards=config.intermediate_rewards,
        random_feedback=config.random_feedback,
        random_prob=config.random_prob,
    )

    manual_control.start()

    # Config values used
    # ------------------

    pprint(OmegaConf.to_yaml(cfg, resolve=True))
    pprint(settings)


if __name__ == "__main__":
    run_manual_control()
