from typing import cast

import datasets
import loguru
import numpy as np
import torch

from src.encoders import (
    CustomImageEncoder,
    ImageEncoder,
    PreTrainedImageEncoder,
    PreTrainedTextEncoder,
    TextEncoder,
)
from src.episodes import Episode
from src.feedback_verifiers import NO_FEEDBACK, NO_INSTRS
from src.type_aliases import EnvSpec
from src.utils import blockPrint, enablePrint

# Dataset preprocessing (for use with Transformer models)
# -------------------------------------------------------


def encode_strings(data: dict, rank: int, text_enc: PreTrainedTextEncoder) -> dict:
    device = (
        f"cuda:{(rank or 0) % torch.cuda.device_count()}" if torch.cuda.is_available() else "cpu"
    )
    text_enc.to(device)

    mission_embeddings = text_enc(data["mission"])
    data["mission_embeddings"], data["mission_token_mask"] = (
        mission_embeddings["embeddings"],
        mission_embeddings["attention_mask"],
    )

    rule_feedback_embeddings = [text_enc(rule_feedback) for rule_feedback in data["rule_feedback"]]
    data["rule_feedback_embeddings"] = [
        embedding["embeddings"] for embedding in rule_feedback_embeddings
    ]
    data["rule_feedback_token_mask"] = [
        embedding["attention_mask"] for embedding in rule_feedback_embeddings
    ]
    data["rule_feedback_available"] = [
        [feedback_string != NO_FEEDBACK for feedback_string in feedback_strings]
        for feedback_strings in data["rule_feedback"]
    ]

    task_feedback_embeddings = [text_enc(task_feedback) for task_feedback in data["task_feedback"]]
    data["task_feedback_embeddings"] = [
        embedding["embeddings"] for embedding in task_feedback_embeddings
    ]
    data["task_feedback_token_mask"] = [
        embedding["attention_mask"] for embedding in task_feedback_embeddings
    ]
    data["task_feedback_available"] = [
        [feedback_string != NO_FEEDBACK for feedback_string in feedback_strings]
        for feedback_strings in data["task_feedback"]
    ]

    instr_embeddings = [text_enc(instrs) for instrs in data["instructions"]]
    data["instruction_embeddings"] = [embedding["embeddings"] for embedding in instr_embeddings]
    data["instruction_token_mask"] = [
        embedding["attention_mask"] for embedding in instr_embeddings
    ]
    data["instructions_available"] = [
        [instruction_string != NO_INSTRS for instruction_string in instruction_strings]
        for instruction_strings in data["instructions"]
    ]
    return data


def batch_transform_images(
    data: dict,
    rank: int,
    img_enc: PreTrainedImageEncoder,
) -> dict:
    data["img_obss"] = [img_enc(img_obss) for img_obss in data["img_obss"]]
    return data


def batch_transform_text(
    data: dict,
    rank: int,
    text_enc: PreTrainedTextEncoder,
) -> dict:
    data = encode_strings(data, rank, text_enc)
    return data


# * We pass the image_transform function as a parameter to account for different transformation needs
# * for different image encoders
def mp_transform_images(data: dict, image_enc: CustomImageEncoder) -> dict:
    # * We convert images to be np.uint8, as this is requirement for the transforms to work as intented
    data["img_obss"] = torch.stack(
        [image_enc.transform_image(np.array(img, dtype=np.uint8)) for img in data["img_obss"]]
    ).to(dtype=torch.float64)
    data["img_obss"] = data["img_obss"].permute(0, 2, 1, 3)
    return data


def mp_transform_text(data: dict, text_enc: TextEncoder) -> dict:
    raise NotImplementedError("Custom text encoders are not supported yet.")


def preprocess_data(
    hf_dataset: datasets.DatasetDict,
    env_spec: EnvSpec,
    batch_size: int,
    text_enc: TextEncoder,
    image_enc: ImageEncoder,
) -> datasets.DatasetDict:
    hf_dataset.set_format(type="torch")

    # * We use two transforms, depending on whether we use Pretrained encoders or not. Not that we cannot use batched=True and num_proc > 1 at the same time on HF datasets, so we use batching for pretrained encoders and multiprocessing for preprocessing steps for custom encoders
    if isinstance(image_enc, PreTrainedImageEncoder):
        loguru.logger.info("Using pretrained image encoder >> encoding images...")
        image_enc.eval()
        transformed_dataset = hf_dataset.map(
            batch_transform_images,
            with_rank=True,
            batched=True,
            batch_size=batch_size,
            fn_kwargs={
                "img_enc": image_enc,
            },
            load_from_cache_file=False,
        )
    elif isinstance(image_enc, CustomImageEncoder):
        loguru.logger.info(
            "Image encoder will be trained concurrently with policy >> only transforming images..."
        )
        blockPrint()
        transformed_dataset = hf_dataset.map(
            mp_transform_images,
            features=Episode.dataset_features(env_spec),
            fn_kwargs={
                "image_enc": image_enc,
            },
            load_from_cache_file=False,
        )
        enablePrint()
        loguru.logger.info("Transformed images")
    else:
        raise NotImplementedError("Only pretrained image encoders are currently supported.")

    if isinstance(text_enc, PreTrainedTextEncoder):
        loguru.logger.info("Using pretrained text encoder > encoding text...")
        text_enc.eval()
        transformed_dataset = transformed_dataset.map(
            batch_transform_text,
            with_rank=True,
            batched=True,
            batch_size=batch_size,
            fn_kwargs={
                "text_enc": text_enc,
            },
            load_from_cache_file=False,
        )
        loguru.logger.info("Encoded text")
    elif isinstance(text_enc, TextEncoder):
        raise NotImplementedError("Only pretrained text encoders are currently supported.")
    else:
        raise NotImplementedError("Only pretrained text encoders are currently supported.")

    transformed_dataset = transformed_dataset.remove_columns(
        [
            "mission",
            "rule_feedback",
            "task_feedback",
            "instructions",
            "subgoal_successes",
            "subgoals",
            "action_failures",
            "max_steps",
            "episode_len",
            "episode_name",
        ]
    )
    return cast(datasets.DatasetDict, transformed_dataset)
