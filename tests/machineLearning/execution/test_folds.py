"""The work of one fold: training, scoring and the files of the fold."""

from __future__ import annotations

from machineLearning.execution import folds
from machineLearning.protocols import RegularEvaluation
from tests.machineLearning.protocols.support import BANDS, CONFIGURATIONS, EXECUTIONS


class TestFolds:
    def test_audits_the_partitions_with_one_row_per_run(self, datasets) -> None:
        partitions = RegularEvaluation().folds(datasets)[0].datasets()

        table = folds.partition_table(partitions)

        assert len(table) == len(CONFIGURATIONS) * EXECUTIONS * BANDS
        assert table["run_id"].is_unique
        assert set(table["dataset_group"]) == set(partitions)
