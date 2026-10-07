"""Configurations already seen, evaluated on an execution held out from them."""

from __future__ import annotations

from machineLearning.configuration import (
    DATASET_GROUPS,
    TEST_GROUP,
    TRAINING_GROUP,
)
from machineLearning.dataset import DatasetError, SteadyStateDataset
from machineLearning.protocols.evaluation import Evaluation
from machineLearning.protocols.fold import Fold
from machineLearning.dataset.execution_roles import REGULAR_SPLIT_ASSIGNMENT_NAME


class RegularEvaluation(Evaluation):
    """Keep the execution-level split the dataset builder materialized."""

    name = "regular"
    test_group = TEST_GROUP
    claim = "error on a new execution of a configuration already seen"

    def folds(self, datasets: dict[str, SteadyStateDataset]) -> list[Fold]:
        """
        :param datasets: Datasets loaded for the experiment, by group.
        :return: list[Fold] produced by the operation.
        """
        missing = [
            group for group in (TRAINING_GROUP, TEST_GROUP) if group not in datasets
        ]
        if missing:
            raise DatasetError(
                "The regular protocol requires the materialized splits "
                f"{', '.join(missing)}"
            )
        pool = self.regular_pool(datasets)
        assigned = pool.identifiers["dataset_group"].to_numpy()
        return [
            Fold(
                name=self.name,
                pool=pool,
                masks={group: assigned == group for group in DATASET_GROUPS},
                required_groups=(TRAINING_GROUP, TEST_GROUP),
                validation_assignment=REGULAR_SPLIT_ASSIGNMENT_NAME,
            )
        ]
