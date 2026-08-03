import time
from typing import TYPE_CHECKING

import hydra
import loguru
from dotenv import load_dotenv
from lightning import seed_everything
from omegaconf import DictConfig

from src.experiment_registry import RQ_CONFIG_NAMES
from src.config_datamodels.preprocess_hf_datasets import PreprocessConfig
from src.encoders import (
    image_encoders,
    text_encoders,
)
from src.hf_datasets import (
    delete_hf_dataset_from_disk,
    download_hf_dataset,
    save_hf_dataset_to_disk,
    upload_hf_dataset,
)
from src.preprocessing import preprocess_data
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
def preprocess_hf_dataset(cfg: DictConfig) -> None:
    seed_everything(settings.global_seed, workers=True)

    cfg = maybe_convert_str_None(cfg)
    config = PreprocessConfig(**cfg.data, **cfg.preprocessing, **cfg.model)

    env_specs = [config.env_spec] if config.rq is None else RQ_CONFIG_NAMES[config.rq]["train"]

    for env_spec in env_specs:
        loguru.logger.info(f"Preprocessing HF dataset for {env_spec}...")

        generation_modes: list[GenerationMode] = [
            "bot",
            "bot_random",
            "bot_random_2",
            "random_failure",
        ]
        for generation_mode in generation_modes:
            loguru.logger.info(
                f"Loading raw dataset for {env_spec} ({generation_mode} episodes)..."
            )
            raw_dataset = download_hf_dataset(
                env_spec,
                generation_mode,
                config.num_train_seeds,
                config.eps_per_seed,
                "raw",
                context_length=config.context or None,
                token=settings.hf_token,
            )
            loguru.logger.info(
                f"Completed loading of raw dataset for {env_spec} ({generation_mode} episodes)."
            )

            assert (
                "pretrained" in config.text_encoder_type or "scratch" in config.text_encoder_type
            ), (
                "Only pretrained or trained from scratch text encoders are supported. Make sure to specify the correct text encoder type."
            )
            text_enc = text_encoders[config.text_encoder_type]()

            assert (
                "pretrained" in config.image_encoder_type or "scratch" in config.image_encoder_type
            ), (
                "Only pretrained or trained from scratch image encoders are supported. Make sure to specify the correct image encoder type."
            )
            image_enc = image_encoders[config.image_encoder_type]()

            loguru.logger.info(
                f"Preprocessing dataset for {env_spec} ({generation_mode} episodes) ..."
            )
            processed_dataset = preprocess_data(
                raw_dataset,
                env_spec,
                batch_size=settings.processing_batch_size,
                text_enc=text_enc,
                image_enc=image_enc,
            )
            loguru.logger.info(
                f"Completed preprocessing of dataset for {env_spec} ({generation_mode} episodes) ."
            )

            loguru.logger.info(
                f"Saving preprocessed dataset for {env_spec} ({generation_mode} episodes) to disk..."
            )
            save_hf_dataset_to_disk(
                processed_dataset,
                env_spec,
                generation_mode,
                config.num_train_seeds,
                config.eps_per_seed,
                config.max_shard_size,
                "preprocessed",
                config.context or None,
                config.text_encoder_type,
                config.image_encoder_type,
            )
            loguru.logger.info(
                f"Completed saving preprocessed dataset for {env_spec} ({generation_mode} episodes) to disk."
            )

            loguru.logger.info(
                f"Uploading HF dataset for preprocessed {env_spec} ({generation_mode} episodes) data to the HF hub..."
            )
            upload_hf_dataset(
                env_spec,
                generation_mode,
                config.num_train_seeds,
                config.eps_per_seed,
                "preprocessed",
                config.context or None,
                config.text_encoder_type,
                config.image_encoder_type,
                token=settings.hf_token,
            )
            loguru.logger.info(
                f"HF dataset for {env_spec} ({generation_mode} episodes) data preprocessed and uploaded to the HF hub."
            )
            if config.delete_local_after_upload:
                delete_hf_dataset_from_disk(
                    env_spec,
                    generation_mode,
                    config.num_train_seeds,
                    config.eps_per_seed,
                    "preprocessed",
                    config.context or None,
                    config.text_encoder_type,
                    config.image_encoder_type,
                )

                loguru.logger.info(
                    f"Deleted local files for HF dataset for preprocessed {env_spec} ({generation_mode} episodes) data."
                )

    # Config values used
    # ------------------

    loguru.logger.info("VALUES PASSED IN CONFIG:")
    loguru.logger.info("VALUES PASSED IN SETTINGS:")


if __name__ == "__main__":
    st = time.time()
    preprocess_hf_dataset()
    et = time.time()
    loguru.logger.info(
        f"Dataset took {time.strftime('%H:%M:%S', time.gmtime(et - st))} to be be preprocessed and uploaded to HF"
    )
