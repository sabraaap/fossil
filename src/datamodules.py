from collections.abc import Callable

import datasets
import torch
from lightning import LightningDataModule
from torch.utils.data import DataLoader

from src.settings import settings
from src.transformer_models import TransformerPolicyInputData as Input


class EpisodeDataModule(LightningDataModule):
    def __init__(
        self,
        dataset_constructors: list[Callable],
        batch_size: int,
        overfit: bool,
        test: bool,
        discount_rewards: bool,
        normalise_rewards: bool,
        discount_rtgs: bool,
        num_workers: int = settings.num_workers,
    ) -> None:
        super().__init__()
        self.dataset_constructors = dataset_constructors
        self.batch_size = batch_size
        self.overfit = overfit
        self.test = test
        self.discount_rewards = discount_rewards
        self.normalise_rewards = normalise_rewards
        self.discount_rtgs = discount_rtgs
        self.num_workers = num_workers

    def setup(self, stage: str) -> None:
        full_dss = [constructor() for constructor in self.dataset_constructors]
        train_dss = [full_ds["train"] for full_ds in full_dss]
        val_dss = [full_ds["val"] for full_ds in full_dss]
        # * If we are overfitting, we only want to use one trajectory per task
        if self.overfit:
            train_dss = [
                datasets.concatenate_datasets([train_ds.select([0])] * self.batch_size)
                for train_ds in train_dss
            ]
            val_dss = [
                datasets.concatenate_datasets([train_ds.select([0])] * self.batch_size)
                for train_ds in train_dss
            ]
        # * If we are testing, we only want to use teh equivalent of one batch worth's of data per task
        elif self.test:
            train_dss = [train_ds.select(range(self.batch_size)) for train_ds in train_dss]
            val_dss = [val_ds.select(range(self.batch_size)) for val_ds in val_dss]
        self.train_ds = datasets.concatenate_datasets(train_dss).with_format("torch")
        self.val_ds = datasets.concatenate_datasets(val_dss).with_format("torch")

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_ds,
            self.batch_size,
            collate_fn=self._collate_fn,
            shuffle=not self.overfit,
            num_workers=0 if torch.backends.mps.is_available() else self.num_workers,
            persistent_workers=not torch.backends.mps.is_available(),
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_ds,
            self.batch_size,
            collate_fn=self._collate_fn,
            num_workers=0 if torch.backends.mps.is_available() else self.num_workers,
            persistent_workers=not torch.backends.mps.is_available(),
        )

    def _pad_sequence(self, batch: list[torch.Tensor], k) -> torch.Tensor:
        max_len = max([sequence.shape[0] for sequence in batch])
        # * We pad the sequences to the right, as the transformer model is autoregressive
        # * We swap axes so that the padding is applied to the sequence length (as the last dimension)
        # * independent of the dimensionality of the input (we swap the axes back to the original format after padding)
        padded_batch = [
            torch.nn.functional.pad(
                sequence.swapaxes(0, -1),
                (0, max_len - len(sequence)),
                "constant",
                0,
            )
            for sequence in batch
        ]
        return torch.stack([sequence.swapaxes(0, -1) for sequence in padded_batch])

    def _maybe_add_1(self, batch: list[torch.Tensor], k) -> list[torch.Tensor]:
        if k in ["timesteps", "actions", "terminations"]:
            return [torch.add(sequence, 1) for sequence in batch]
        return batch

    def _collate_fn(self, batch: list[dict]) -> Input:
        # * Batch arrives in format [{"key1": val, "key2": val, ...}, {"key1": val2, "key2": val2, ...}]
        # * But we want Input format based on {"key1": [batch_size, sequence_length, ...], "key2": [batch_size, sequence_length, ...], ...}
        new_batch = {k: [sample[k] for sample in batch] for k in batch[0] if k != "task_id"}
        transformed_batch = {k: self._maybe_add_1(v, k) for k, v in new_batch.items()}
        padded_batch = {
            k: self._pad_sequence(v, k) if k != "mission_embeddings" else torch.stack(v)
            for k, v in transformed_batch.items()
        }
        padded_batch["attention_mask"] = padded_batch["timesteps"] != 0

        # * When using sparse rewards or dense rewards for subgoal success, we need to pass the desired version (discounted/normalised or not) to the model. Note that the combined dense rewards and dense rewards for action failure are generally not discounted/normalised, so we do not need to do anything here.
        if self.discount_rewards:
            if self.normalise_rewards:
                padded_batch["rewards"] = padded_batch["normalised_discounted_rewards"]
                padded_batch["dense_rewards_subgoal_success"] = padded_batch[
                    "normalised_discounted_dense_rewards_subgoal_success"
                ]
                if self.discount_rtgs:
                    padded_batch["rtgs"] = padded_batch[
                        "discounted_rtgs_normalised_discounted_rewards"
                    ]
                    padded_batch["dense_rtgs_subgoal_success"] = padded_batch[
                        "discounted_rtgs_normalised_discounted_dense_rewards_subgoal_success"
                    ]
                else:
                    padded_batch["rtgs"] = padded_batch[
                        "undiscounted_rtgs_normalised_discounted_rewards"
                    ]
                    padded_batch["dense_rtgs_subgoal_success"] = padded_batch[
                        "undiscounted_rtgs_normalised_discounted_dense_rewards_subgoal_success"
                    ]
            else:
                padded_batch["rewards"] = padded_batch["discounted_rewards"]
                padded_batch["dense_rewards_subgoal_success"] = padded_batch[
                    "discounted_dense_rewards_subgoal_success"
                ]
                if self.discount_rtgs:
                    padded_batch["rtgs"] = padded_batch["discounted_rtgs_discounted_rewards"]
                    padded_batch["dense_rtgs_subgoal_success"] = padded_batch[
                        "discounted_rtgs_discounted_dense_rewards_subgoal_success"
                    ]
                else:
                    padded_batch["rtgs"] = padded_batch["undiscounted_rtgs_discounted_rewards"]
                    padded_batch["dense_rtgs_subgoal_success"] = padded_batch[
                        "undiscounted_rtgs_discounted_dense_rewards_subgoal_success"
                    ]
        else:
            padded_batch["rewards"] = padded_batch["undiscounted_rewards"]
            padded_batch["dense_rewards_subgoal_success"] = padded_batch[
                "undiscounted_dense_rewards_subgoal_success"
            ]
            if self.discount_rtgs:
                padded_batch["rtgs"] = padded_batch["discounted_rtgs_undiscounted_rewards"]
                padded_batch["dense_rtgs_subgoal_success"] = padded_batch[
                    "discounted_rtgs_undiscounted_dense_rewards_subgoal_success"
                ]
            else:
                padded_batch["rtgs"] = padded_batch["undiscounted_rtgs_undiscounted_rewards"]
                padded_batch["dense_rtgs_subgoal_success"] = padded_batch[
                    "undiscounted_rtgs_undiscounted_dense_rewards_subgoal_success"
                ]

        return Input(**padded_batch)
