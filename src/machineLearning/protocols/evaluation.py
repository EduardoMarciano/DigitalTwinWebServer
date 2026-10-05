"""The contract every evaluation protocol implements."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from machineLearning.dataset import DatasetError, SteadyStateDataset
from machineLearning.protocols.fold import Fold


class Evaluation:
    """One way of partitioning the data, and the claim it supports"""

    # Protocol name; it names the results subdirectory.
    name: str = ""

    # Dataset group carrying the held-out evaluation of this protocol.
    test_group: str = ""

    # One-line description recorded in the protocol manifest.
    claim: str = ""

    # Whether the fitted estimator of each fold is serialized to disk.
    persists_fitted_models: bool = True

    # Whether the per-row predictions over the training group are archived.
    persists_training_predictions: bool = True

    def folds(self, datasets: dict[str, SteadyStateDataset]) -> list[Fold]:
        """Partition the dataset.

        :param datasets: Datasets loaded for the experiment, by group.
        :return: list[Fold] produced by the operation.
        """
        raise NotImplementedError

    @staticmethod
    def regular_pool(datasets: dict[str, SteadyStateDataset]) -> SteadyStateDataset:
        """Concatenate every materialized regular split into a single pool.

        :param datasets: Datasets loaded for the experiment, by group.
        :return: SteadyStateDataset produced by the operation.
        """
        parts = [
            dataset
            for group, dataset in datasets.items()
            if group.startswith("regular_")
        ]
        if not parts:
            raise DatasetError("Regular data is required to partition a dataset")
        return SteadyStateDataset(
            identifiers=pd.concat(
                [part.identifiers for part in parts], ignore_index=True
            ),
            features=np.concatenate([part.features for part in parts]),
            targets=np.concatenate([part.targets for part in parts]),
            group="regular",
        )

    def aggregate(
        self, summaries: list[dict[str, Any]], fold_count: int
    ) -> list[dict[str, Any]]:
        """Reduce the per-fold summaries to the ones the protocol reports.

        :param summaries: One summary per model, dataset group and fold.
        :param fold_count: Number of folds the protocol produced.
        :return: list[dict[str, Any]] produced by the operation.
        """
        return summaries

    def manifest(self, folds: list[Fold], tuning_seconds: float) -> dict[str, Any]:
        """Describe the protocol for its results directory.

        :param folds: Folds the protocol produced.
        :param tuning_seconds: Search budget per model and per fold.
        :return: dict[str, Any] produced by the operation.
        """
        return {
            "protocol": self.name,
            "claim": self.claim,
            "test_group": self.test_group,
            "fold_count": len(folds),
            "folds": [fold.name for fold in folds],
            "validation_assignment": folds[0].validation_assignment,
            "tuning_seconds_per_model_per_fold": tuning_seconds,
            "status": "completed",
        }
