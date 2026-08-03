import gzip
import json
import os
import shutil
from pathlib import Path
from typing import Any

import dill as pickle
import loguru

from src.experiment_registry import CONFIG_ID_LOOKUP
from src.type_aliases import EnvSpec


def maybe_create_directory(path: Path) -> None:
    if not path.is_dir():
        os.makedirs(path)


def delete_directory(path: Path) -> None:
    loguru.logger.info(f"Trying to delete path {path}")
    try:
        if path.is_file():
            path.unlink()
            loguru.logger.info(f"File at {path} successfully deleted")
        elif path.is_dir():
            shutil.rmtree(path)
            loguru.logger.info(f"Directory at {path} successfully deleted")
        else:
            loguru.logger.warning(f"Path {path} does not exist")
    except Exception as error:
        loguru.logger.warning(f"Failed to delete {path}: {error}")


def get_task_dirname(env_spec: EnvSpec, abbreviate: bool = False, include_id: bool = False) -> str:
    task_name = env_spec.lower()
    if abbreviate:
        task_name = task_name[:30]
    if include_id:
        return f"id_{CONFIG_ID_LOOKUP[env_spec]}_{env_spec}"
    return task_name


def save_pickle(
    data: dict,
    path: Path,
    compress: bool = False,
) -> Path:
    data_bytes = pickle.dumps(data)
    if compress:
        data_bytes = gzip.compress(data_bytes)
        if not path.suffix.endswith("gz"):
            path = path.with_suffix(f"{path.suffix}.gz")

    path.write_bytes(data_bytes)
    return path


def load_pickle(path: Path) -> Any:
    data_bytes = path.read_bytes()
    if path.suffix.endswith("gz"):
        data_bytes = gzip.decompress(data_bytes)
    return pickle.loads(data_bytes)


def save_json(
    data: dict,
    path: Path,
    compress: bool = False,
) -> Path:
    data_bytes = json.dumps(data).encode()
    if compress:
        data_bytes = gzip.compress(data_bytes)
        if not path.suffix.endswith("gz"):
            path = path.with_suffix(f"{path.suffix}.gz")

    path.write_bytes(data_bytes)
    return path


def load_json(path: Path) -> Any:
    data_bytes = path.read_bytes()
    if path.suffix.endswith("gz"):
        data_bytes = gzip.decompress(data_bytes)
    return json.loads(data_bytes.decode())
