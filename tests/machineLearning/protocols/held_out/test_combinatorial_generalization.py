"""Leave one configuration out per fold."""

from __future__ import annotations

from machineLearning.dataset.execution_roles import held_out_validation_execution
from machineLearning.protocols import CombinatorialGeneralizationEvaluation
from utils.constants import REGULAR_EXECUTION_NUMBERS
from tests.machineLearning.protocols.support import (
    CONFIGURATIONS,
    BANDS,
    EXECUTIONS,
    CONFIGURATION_IDS,
    without_selection_executions,
    selected_runs,
)


class TestCombinatorialGeneralizationEvaluation:
    def test_produces_one_fold_per_configuration(self, datasets) -> None:
        folds = CombinatorialGeneralizationEvaluation().folds(datasets)

        assert len(folds) == len(CONFIGURATIONS)
        assert [fold.name for fold in folds] == sorted(fold.name for fold in folds)
        assert {fold.held_out for fold in folds} == CONFIGURATION_IDS

    def test_partitions_every_fold_to_the_declared_sizes(self, datasets) -> None:
        remaining = len(CONFIGURATIONS) - 1

        for fold in CombinatorialGeneralizationEvaluation().folds(datasets):
            datasets = fold.datasets()

            assert datasets["regular_train"].sample_count == (
                remaining * (EXECUTIONS - 1) * BANDS
            )
            assert datasets["regular_validation"].sample_count == remaining * BANDS
            assert (
                datasets["combinatorial_generalization_test"].sample_count
                == EXECUTIONS * BANDS
            )

    def test_withholds_the_configuration_from_training_and_selection(
        self, datasets
    ) -> None:
        for fold in CombinatorialGeneralizationEvaluation().folds(datasets):
            datasets = fold.datasets()
            fitted = set(datasets["regular_train"].identifiers["scenario_id"])
            selected = set(datasets["regular_validation"].identifiers["scenario_id"])

            assert fold.held_out not in fitted | selected
            assert set(
                datasets["combinatorial_generalization_test"].identifiers["scenario_id"]
            ) == {fold.held_out}
            assert set(
                datasets["combinatorial_generalization_test"].identifiers[
                    "execution_number"
                ]
            ) == set(REGULAR_EXECUTION_NUMBERS)

    def test_selects_on_one_execution_never_used_for_training(self, datasets) -> None:
        for fold in CombinatorialGeneralizationEvaluation().folds(datasets):
            partitions = fold.datasets()
            selection = selected_runs(partitions["regular_validation"])

            assert selection == {
                (scenario, held_out_validation_execution(scenario))
                for scenario in set(
                    partitions["regular_validation"].identifiers["scenario_id"]
                )
            }
            assert not selection & selected_runs(partitions["regular_train"])

    def test_scores_every_run_exactly_once_across_the_folds(self, datasets) -> None:
        scored = [
            run_id
            for fold in CombinatorialGeneralizationEvaluation().folds(datasets)
            for run_id in fold.datasets()[
                "combinatorial_generalization_test"
            ].identifiers["run_id"]
        ]

        assert len(scored) == len(set(scored))
        assert len(scored) == len(CONFIGURATIONS) * EXECUTIONS * BANDS

    def test_runs_without_the_selection_execution(self, datasets) -> None:
        reduced = without_selection_executions(datasets)

        folds = CombinatorialGeneralizationEvaluation().folds(reduced)

        assert "regular_validation" not in folds[0].datasets()
