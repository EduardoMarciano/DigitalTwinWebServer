"""One fold: the partitions a protocol hands to training."""

from __future__ import annotations

import pytest

from machineLearning.dataset import DatasetError
from machineLearning.protocols.evaluation import Evaluation
from machineLearning.protocols.fold import Fold


class TestFold:
    def test_refuses_to_cut_an_empty_partition_out_of_the_pool(self, datasets) -> None:
        pool = Evaluation.regular_pool(datasets)
        empty = (pool.identifiers["scenario_id"] == "s_99").to_numpy()

        with pytest.raises(DatasetError, match="no samples"):
            Fold.subset(pool, empty, "empty")

    def test_accepts_partitions_that_are_already_materialized(self, datasets) -> None:
        fold = Fold("regular", external=datasets)

        assert fold.datasets() == datasets

    def test_refuses_a_required_partition_that_is_empty(self, datasets) -> None:
        pool = Evaluation.regular_pool(datasets)
        empty = (pool.identifiers["scenario_id"] == "s_99").to_numpy()
        fold = Fold("regular", pool=pool, masks={"regular_train": empty})

        with pytest.raises(DatasetError, match="regular_train contains no samples"):
            fold.datasets()
