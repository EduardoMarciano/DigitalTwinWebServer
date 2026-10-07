"""Every combination of factor levels, each one withheld in turn."""

from __future__ import annotations

import numpy as np

from machineLearning.dataset import SteadyStateDataset
from machineLearning.protocols.held_out.held_out_group_evaluation import (
    HeldOutGroupEvaluation,
)


class CombinatorialGeneralizationEvaluation(HeldOutGroupEvaluation):
    """Withhold one configuration per fold (leave-one-configuration-out)."""

    name = "combinatorial_generalization"
    test_group = "combinatorial_generalization_test"
    claim = "error on a combination of factor levels never seen in training"
    persists_fitted_models = False
    persists_training_predictions = False

    def held_out_groups(self, pool: SteadyStateDataset) -> list[tuple[str, np.ndarray]]:
        """
        :param pool: Regular data every fold partitions.
        :return: list[tuple[str, np.ndarray]] produced by the operation.
        """
        scenarios = pool.identifiers["scenario_id"].to_numpy()
        return [
            (str(scenario), scenarios == scenario) for scenario in np.unique(scenarios)
        ]
