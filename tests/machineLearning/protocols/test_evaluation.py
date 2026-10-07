"""The mechanism every protocol shares."""

from __future__ import annotations

import pytest

from machineLearning.dataset import DatasetError
from machineLearning.protocols.evaluation import Evaluation
from tests.machineLearning.protocols.support import fold_summary


class TestEvaluation:
    def test_refuses_data_without_any_regular_group(self) -> None:
        with pytest.raises(DatasetError, match="Regular data"):
            Evaluation.regular_pool({})

    def test_leaves_partitioning_to_the_subclasses(self, datasets) -> None:
        with pytest.raises(NotImplementedError):
            Evaluation().folds(datasets)

    def test_reports_what_a_single_fold_measured(self) -> None:
        summaries = [fold_summary("regular", sample_count=1, error=1.0)]

        assert Evaluation().aggregate(summaries, 1) == summaries
