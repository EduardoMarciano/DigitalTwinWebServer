"""Predict inside the range of a factor, at a level never seen in training."""

from __future__ import annotations

import numpy as np

from machineLearning.dataset import SteadyStateDataset
from machineLearning.protocols.held_out.held_out_group_evaluation import (
    HeldOutGroupEvaluation,
)


class InterpolationEvaluation(HeldOutGroupEvaluation):
    """Withhold every level of an ordered factor except its two extremes."""

    name = "interpolation"
    test_group = "interpolation"
    claim = "error on a factor level inside the range seen in training"

    def held_out_groups(self, pool: SteadyStateDataset) -> list[tuple[str, np.ndarray]]:
        """
        :param pool: Regular data every fold partitions.
        :return: list[tuple[str, np.ndarray]] produced by the operation.
        """
        return self.factor_level_groups(pool, lambda levels: levels[1:-1])
