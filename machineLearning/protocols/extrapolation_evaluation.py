"""Every regular configuration trains the model; new factor values stay outside."""

from __future__ import annotations

from machineLearning.dataset import DatasetError, SteadyStateDataset
from machineLearning.protocols.evaluation import Evaluation
from machineLearning.protocols.fold import Fold
from utils.constants import REGULAR_VALIDATION_EXECUTION


class ExtrapolationEvaluation(Evaluation):
    """Train on the whole factorial and score on values outside its range."""

    name = "extrapolation"
    test_group = "extrapolation"
    claim = "error on factor values outside the range seen in training"

    def folds(self, datasets: dict[str, SteadyStateDataset]) -> list[Fold]:
        """
        :param datasets: Datasets loaded for the experiment, by group.
        :return: list[Fold] produced by the operation.
        """
        external = datasets.get(self.test_group)
        if external is None:
            raise DatasetError(
                "The extrapolation protocol requires an external test dataset"
            )
        pool = self.regular_pool(datasets)
        executions = pool.identifiers["execution_number"].to_numpy()
        selection = executions == REGULAR_VALIDATION_EXECUTION
        return [
            Fold(
                name=self.name,
                pool=pool,
                masks={
                    "regular_train": ~selection,
                    "regular_validation": selection,
                },
                external={self.test_group: external},
                validation_execution=REGULAR_VALIDATION_EXECUTION,
            )
        ]
