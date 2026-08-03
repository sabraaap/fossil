from pathlib import Path
from typing import cast

import datasets
import loguru
from datasets import Dataset, DatasetDict
from huggingface_hub import create_repo

from src.episodes import Episode, get_episode_paths, yield_episodes, yield_subepisodes
from src.evaluation import EvalEpisode
from src.io import delete_directory, get_task_dirname, maybe_create_directory
from src.settings import settings
from src.type_aliases import DatasetStage, EnvSpec, GenerationMode

# Utils for HF datasets
# ---------------------


def create_hf_dataset_from_paths(
    paths: list[Path],
    dataset_features: datasets.Features,
    num_workers: int,
    context_length: int | None = None,
) -> Dataset:
    # * If context_length argument is not provided, we yield full episodes, otherwise we yield subepisodes of (at most) context_length
    if context_length is not None:
        hf_dataset = Dataset.from_generator(
            yield_subepisodes,
            features=dataset_features,
            gen_kwargs={
                "paths": paths,
                "context_length": context_length,
                "features": dataset_features,
            },
            num_proc=max(num_workers, 1),
            writer_batch_size=500,
            keep_in_memory=False,
        )
    else:
        hf_dataset = Dataset.from_generator(
            yield_episodes,
            features=dataset_features,
            gen_kwargs={"paths": paths},
            num_proc=max(num_workers, 1),
            writer_batch_size=500,
            keep_in_memory=False,
        )
    if context_length is None:
        assert len(hf_dataset) == len(
            paths
        ), "Dataset length mismatch when creating from generator"
    return cast(Dataset, hf_dataset)


def get_repo_id(
    hf_username: str,
    generation_mode: GenerationMode,
) -> str:
    repo_id = f"{hf_username}/babyai_custom_envs_with_feedback_{generation_mode}"
    return repo_id


def get_data_dir(
    task_dirname: str,
    dataset_stage: DatasetStage,
    generation_mode: GenerationMode,
    num_train_seeds: int,
    eps_per_seed: int,
    context_length: int | None = None,
    text_encoder_type: str | None = None,
    image_encoder_type: str | None = None,
    include_generation_mode: bool = True,
) -> Path:
    path_levels = [
        task_dirname,
        f"{num_train_seeds}x{eps_per_seed}",
        dataset_stage,
    ]
    if include_generation_mode:
        path_levels.append(generation_mode)
    if context_length:
        path_levels.append(f"ctx{context_length}")
    if text_encoder_type is not None:
        path_levels.append(text_encoder_type)
    if image_encoder_type is not None:
        path_levels.append(image_encoder_type)
    return Path(*[str(level) for level in path_levels])


def get_full_path(
    hf_datasets_dir: Path,
    task_dirname: str,
    dataset_stage: DatasetStage,
    generation_mode: GenerationMode,
    num_train_seeds: int,
    eps_per_seed: int,
    context_length: int | None = None,
    text_encoder_type: str | None = None,
    image_encoder_type: str | None = None,
) -> Path:
    data_dir = get_data_dir(
        task_dirname,
        dataset_stage,
        generation_mode,
        num_train_seeds,
        eps_per_seed,
        context_length,
        text_encoder_type,
        image_encoder_type,
    )
    return Path(hf_datasets_dir, data_dir)


def save_hf_dataset_to_disk(
    hf_dataset: DatasetDict,
    env_spec: EnvSpec,
    generation_mode: GenerationMode,
    num_train_seeds: int,
    eps_per_seed: int,
    max_shard_size: str,
    dataset_stage: DatasetStage,
    context_length: int | None = None,
    text_encoder_type: str | None = None,
    image_encoder_type: str | None = None,
    hf_datasets_dir: Path = settings.hf_datasets_dir,
    num_workers: int = settings.num_workers,
) -> None:
    task_dirname = get_task_dirname(env_spec)
    hf_disk_dir = get_full_path(
        hf_datasets_dir,
        task_dirname,
        dataset_stage,
        generation_mode,
        num_train_seeds,
        eps_per_seed,
        context_length,
        text_encoder_type,
        image_encoder_type,
    )
    maybe_create_directory(hf_disk_dir)

    hf_dataset.save_to_disk(
        dataset_dict_path=hf_disk_dir.resolve(),
        max_shard_size=max_shard_size,
        num_proc=num_workers,
    )


def load_hf_dataset_from_disk(
    env_spec: EnvSpec,
    generation_mode: GenerationMode,
    num_train_seeds: int,
    eps_per_seed: int,
    dataset_stage: DatasetStage = "raw",
    context_length: int | None = None,
    text_encoder_type: str | None = None,
    image_encoder_type: str | None = None,
    hf_datasets_dir: Path = settings.hf_datasets_dir,
) -> DatasetDict:
    task_dirname = get_task_dirname(env_spec)
    hf_task_dir = get_full_path(
        hf_datasets_dir,
        task_dirname,
        dataset_stage,
        generation_mode,
        num_train_seeds,
        eps_per_seed,
        context_length,
        text_encoder_type,
        image_encoder_type,
    )
    return cast(datasets.DatasetDict, datasets.load_from_disk(hf_task_dir))


def delete_hf_dataset_from_disk(
    env_spec: EnvSpec,
    generation_mode: GenerationMode,
    num_train_seeds: int,
    eps_per_seed: int,
    dataset_stage: DatasetStage = "raw",
    context_length: int | None = None,
    text_encoder_type: str | None = None,
    image_encoder_type: str | None = None,
    hf_datasets_dir: Path = settings.hf_datasets_dir,
) -> DatasetDict:
    task_dirname = get_task_dirname(env_spec)
    hf_task_dir = get_full_path(
        hf_datasets_dir,
        task_dirname,
        dataset_stage,
        generation_mode,
        num_train_seeds,
        eps_per_seed,
        context_length,
        text_encoder_type,
        image_encoder_type,
    )
    delete_directory(hf_task_dir)


def load_hf_dataset_from_hub(
    repo_id: str,
    data_dir: str,
    token: str | None = None,
) -> DatasetDict:
    return cast(
        Dataset,
        datasets.load_dataset(
            path=repo_id,
            name=data_dir.replace("/", "_"),
            token=token,
        ),
    )


def create_hf_dataset(
    env_spec: EnvSpec,
    generation_mode: GenerationMode,
    num_train_seeds: int,
    eps_per_seed: int,
    val_split: float,
    context_length: int | None = None,
    ep_dir: Path = settings.ep_dir,
    num_workers: int = settings.num_workers,
) -> DatasetDict:
    ep_paths = get_episode_paths(
        env_spec,
        generation_mode,
        num_train_seeds,
        eps_per_seed,
        ep_dir,
    )

    assert len(ep_paths), "No episodes found"

    # * Since we want to keep episodes from the same seed in the same split we implement a custom logic for splitting into train and val episodes
    train_range = range(int(num_train_seeds * (1 - val_split)))
    val_range = range(
        int(num_train_seeds * (1 - val_split)),
        num_train_seeds,
    )

    train_val_paths: dict[str, list] = {"train": [], "val": []}
    for path in ep_paths:
        seed = int(path.stem.split("-")[-2])
        if seed in train_range:
            train_val_paths["train"].append(path)
        if seed in val_range or len(val_range) == 0:
            train_val_paths["val"].append(path)

    temp_dict = {}
    if "eval" not in generation_mode:
        dataset_features = Episode.dataset_features(env_spec)
    else:
        dataset_features = EvalEpisode.dataset_features(env_spec)
    for split, paths in train_val_paths.items():
        temp_dict[split] = create_hf_dataset_from_paths(
            paths,
            dataset_features,
            num_workers,
            context_length,
        )

    assert len(temp_dict["train"]), "Empty train dataset"
    assert len(temp_dict["val"]), "Empty val dataset"

    dataset_dict = DatasetDict(temp_dict)

    assert len(dataset_dict["train"]), "Empty train dataset"
    assert len(dataset_dict["val"]), "Empty val dataset"

    return dataset_dict


# Create HF dataset and save locally
# ----------------------------------


def create_and_save_hf_dataset(
    env_spec: EnvSpec,
    generation_mode: GenerationMode,
    num_train_seeds: int,
    eps_per_seed: int,
    val_split: float,
    max_shard_size: str,
    dataset_stage: DatasetStage = "raw",
    context_length: int | None = None,
    text_encoder_type: str | None = None,
    image_encoder_type: str | None = None,
    ep_dir: Path = settings.ep_dir,
    hf_datasets_dir: Path = settings.hf_datasets_dir,
    num_workers: int = settings.num_workers,
) -> None:
    dataset_dict = create_hf_dataset(
        env_spec,
        generation_mode,
        num_train_seeds,
        eps_per_seed,
        val_split,
        context_length,
        ep_dir,
        num_workers,
    )

    save_hf_dataset_to_disk(
        dataset_dict,
        env_spec,
        generation_mode,
        num_train_seeds,
        eps_per_seed,
        max_shard_size,
        dataset_stage,
        context_length,
        text_encoder_type,
        image_encoder_type,
        hf_datasets_dir,
        num_workers,
    )


# Upload to HF hub
# -----------------


def upload_hf_dataset(
    env_spec: EnvSpec,
    generation_mode: GenerationMode,
    num_train_seeds: int,
    eps_per_seed: int,
    dataset_stage: DatasetStage,
    context_length: int | None = None,
    text_encoder_type: str | None = None,
    image_encoder_type: str | None = None,
    hf_datasets_dir: Path = settings.hf_datasets_dir,
    hf_username: str = settings.hf_username,
    private: bool = True,
    token: str | None = None,
) -> None:
    dataset = load_hf_dataset_from_disk(
        env_spec,
        generation_mode,
        num_train_seeds,
        eps_per_seed,
        dataset_stage,
        context_length,
        text_encoder_type,
        image_encoder_type,
        hf_datasets_dir,
    )
    repo_id = get_repo_id(
        hf_username,
        generation_mode,
    )
    try:
        create_repo(
            repo_id=repo_id,
            private=private,
            repo_type="dataset",
        )
        loguru.logger.info(f"Created new dataset repo {repo_id} on HF.")
    except Exception:
        loguru.logger.info(f"A dataset repo {repo_id} already exists on HF.")
    data_dir = get_data_dir(
        get_task_dirname(env_spec),
        dataset_stage,
        generation_mode,
        num_train_seeds,
        eps_per_seed,
        context_length,
        text_encoder_type,
        image_encoder_type,
        include_generation_mode=False,
    )
    dataset.push_to_hub(
        repo_id=repo_id,
        config_name=str(data_dir).replace("/", "_"),
        data_dir=str(data_dir),
        private=private,
        token=token,
    )


# Download from HF hub
# ------------------------


def download_hf_dataset(
    env_spec: EnvSpec,
    generation_mode: GenerationMode,
    num_train_seeds: int,
    eps_per_seed: int,
    dataset_stage: DatasetStage,
    context_length: int | None = None,
    text_encoder_type: str | None = None,
    image_encoder_type: str | None = None,
    hf_datasets_dir: Path = settings.hf_datasets_dir,
    hf_username: str = settings.hf_username,
    token: str | None = None,
) -> DatasetDict:
    try:
        dataset = load_hf_dataset_from_disk(
            env_spec,
            generation_mode,
            num_train_seeds,
            eps_per_seed,
            dataset_stage,
            context_length,
            text_encoder_type,
            image_encoder_type,
            hf_datasets_dir,
        )
        return dataset.with_format("torch")

    except Exception as err:
        repo_id = get_repo_id(
            hf_username,
            generation_mode,
        )
        data_dir = get_data_dir(
            get_task_dirname(env_spec),
            dataset_stage,
            generation_mode,
            num_train_seeds,
            eps_per_seed,
            context_length,
            text_encoder_type,
            image_encoder_type,
            include_generation_mode=False,
        )

        loguru.logger.warning(
            f"Failed to load dataset from disk. {err}. Trying to load dataset from HF hub repo {repo_id} at {data_dir}."
        )

        dataset = load_hf_dataset_from_hub(
            repo_id=repo_id,
            data_dir=str(data_dir),
            token=token,
        )
        loguru.logger.info("Loaded dataset from HF hub")
        return dataset.with_format("torch")
