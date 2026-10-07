"""Predict outside the range of a factor, never having seen its extreme."""

from __future__ import annotations

import numpy as np

from machineLearning.dataset import SteadyStateDataset
from machineLearning.protocols.held_out.held_out_group_evaluation import (
    HeldOutGroupEvaluation,
)


class ExtrapolationEvaluation(HeldOutGroupEvaluation):
    """Withhold the lowest and the highest level of every ordered factor."""

    name = "extrapolation"
    test_group = "extrapolation"
    claim = "error on a factor level outside the range seen in training"

    def held_out_groups(self, pool: SteadyStateDataset) -> list[tuple[str, np.ndarray]]:
        """
        :param pool: Regular data every fold partitions.
        :return: list[tuple[str, np.ndarray]] produced by the operation.
        """
        return self.factor_level_groups(pool, lambda levels: (levels[0], levels[-1]))
