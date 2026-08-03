import os
from pathlib import Path
from typing import Any, Literal

import torch
from pydantic_settings import BaseSettings


def parse_bool(val: Any) -> bool:
    if val is True or val is False:
        return val
    if val in ("true", "True"):
        return True
    if val in ("false", "False"):
        return False
    return bool(val)


class Settings(BaseSettings):
    accelerator: Literal["cpu", "cuda", "mps"] = (
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    ep_dir: Path = os.environ.get("EPISODES_DIR", "data/episodes")
    global_seed: int = int(os.environ.get("GLOBAL_SEED"))
    hf_datasets_dir: Path = os.environ.get("HF_DATASETS_DIR", "data/hf_datasets")
    hf_token: str = os.environ["HF_TOKEN"]
    hf_username: str = os.environ["HF_USERNAME"]
    num_nodes: int = 1
    num_workers: int = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count()))
    processing_batch_size: int = 32
    project_dir: Path = Path(__file__).parents[1]
    save_dir: Path = Path(os.environ.get("SAVE_DIR", Path(__file__).parents[1]))
    wandb_api_key: str = os.environ["WANDB_API_KEY"]
    wandb_artifact_dir: Path = os.environ.get("WANDB_ARTIFACT_DIR", "wandb_artifacts")
    wandb_checkpoint_dir: Path = os.environ.get("WANDB_CHECKPOINTS_DIR", "wandb_checkpoints")
    wandb_dir: Path = os.environ.get("WANDB_DIR", "wandb")
    wandb_project: str = os.environ["WANDB_PROJECT"]
    wandb_username: str = os.environ["WANDB_USERNAME"]
    results_dir: Path = os.environ.get("RESULTS_DIR", "data/results")


settings = Settings()
