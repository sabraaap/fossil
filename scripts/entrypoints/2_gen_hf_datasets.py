import time
from typing import TYPE_CHECKING

import hydra
import loguru
from dotenv import load_dotenv
from lightning import seed_everything
from omegaconf import DictConfig

from src.experiment_registry import RQ_CONFIG_NAMES
from src.config_datamodels.gen_hf_datasets import HFDatasetConfig
from src.hf_datasets import (
    create_and_save_hf_dataset,
    delete_hf_dataset_from_disk,
    upload_hf_dataset,
)
from src.settings import settings
from src.utils import maybe_convert_str_None

if TYPE_CHECKING:
    from src.type_aliases import GenerationMode

load_dotenv()


@hydra.main(
    version_base=None,
    config_path="../../config/hydra",
    config_name="transformer_config",
)
def gen_hf_dataset(cfg: DictConfig) -> None:
    seed_everything(settings.global_seed, workers=True)

    cfg = maybe_convert_str_None(cfg)
    config = HFDatasetConfig(**cfg.data, **cfg.model)

    env_specs = [config.env_spec] if config.rq is None else RQ_CONFIG_NAMES[config.rq]["train"]

    for env_spec in env_specs:
        loguru.logger.info(f"Create raw HF dataset for {env_spec}...")

        generation_modes: list[GenerationMode] = [
            "bot",
            "bot_random",
            "bot_random_2",
            "random_failure",
        ]
        for generation_mode in generation_modes:
            create_and_save_hf_dataset(
                env_spec,
                generation_mode,
                num_train_seeds=config.num_train_seeds,
                eps_per_seed=config.eps_per_seed,
                val_split=config.val_split,
                max_shard_size=config.max_shard_size,
                context_length=config.context or None,
            )
            loguru.logger.info(
                f"Uploading HF dataset for raw {env_spec} ({generation_mode} episodes) data to the HF hub..."
            )
            upload_hf_dataset(
                env_spec,
                generation_mode,
                config.num_train_seeds,
                config.eps_per_seed,
                "raw",
                context_length=config.context or None,
                token=settings.hf_token,
            )
            loguru.logger.info(
                f"HF dataset for raw {env_spec} ({generation_mode} episodes) data created and uploaded to the HF hub."
            )
            if config.delete_local_after_upload:
                delete_hf_dataset_from_disk(
                    env_spec,
                    generation_mode,
                    config.num_train_seeds,
                    config.eps_per_seed,
                    "raw",
                    context_length=config.context or None,
                )
                loguru.logger.info(
                    f"Deleted local files for HF dataset for raw {env_spec} ({generation_mode} episodes) data."
                )

    # Config values used
    # ------------------

    loguru.logger.info("VALUES PASSED IN CONFIG:")
    loguru.logger.info(settings)


if __name__ == "__main__":
    st = time.time()
    gen_hf_dataset()
    et = time.time()
    loguru.logger.info(
        f"Datasets took {time.strftime('%H:%M:%S', time.gmtime(et - st))} to be generated and uploaded to HF"
    )
