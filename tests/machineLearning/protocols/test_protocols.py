from __future__ import annotations

import json
from itertools import product

import numpy as np
import pandas as pd
import pytest

from machineLearning import run_models
from machineLearning.configuration import FEATURE_COLUMNS, TARGET_COLUMNS
from machineLearning.dataset import DatasetError, SteadyStateDataset, create_dataset
from machineLearning.dataset.execution_roles import (
    held_out_validation_execution,
    regular_roles,
    regular_split,
)
from machineLearning.models.dummy import DummyRegressor
from machineLearning.protocols import (
    CombinatorialGeneralizationEvaluation,
    ExtrapolationEvaluation,
    InterpolationEvaluation,
    RegularEvaluation,
)
from machineLearning.protocols.evaluation import Evaluation
from machineLearning.protocols.fold import Fold
from utils.constants import LOAD_NOMINAL_LEVELS, REGULAR_EXECUTION_NUMBERS

# Ordered levels of every configuration factor, as the catalog collects them.
CPU_LEVELS = (0.5, 1.0, 1.5)
MEMORY_LEVELS = (536870912, 805306368, 1073741824)
REPLICA_LEVELS = (1, 2, 3)

# Complete factorial in catalog order, so s_NN names the configuration it names in data/scenarios.
CONFIGURATIONS = list(product(CPU_LEVELS, MEMORY_LEVELS, REPLICA_LEVELS, (True, False)))

# Factors with three ordered levels, the ones interpolation and extrapolation withhold.
ORDERED_FACTOR_LEVELS = {
    "cpu_limit_cores": CPU_LEVELS,
    "memory_limit_bytes": MEMORY_LEVELS,
    "replicas": REPLICA_LEVELS,
}

# Configurations sharing one level of one factor, over the whole factorial.
CONFIGURATIONS_PER_LEVEL = len(CONFIGURATIONS) // 3

BANDS = len(LOAD_NOMINAL_LEVELS)
EXECUTIONS = len(REGULAR_EXECUTION_NUMBERS)
TRAIN_EXECUTIONS = len(REGULAR_EXECUTION_NUMBERS) - 2
CONFIGURATION_IDS = {f"s_{index:02d}" for index in range(1, len(CONFIGURATIONS) + 1)}


def measurement_window(
    scenario_id: str, configuration: tuple, execution: int, band: int
) -> dict:
    """Build one measurement window of a run.

    :param scenario_id: Scenario identifier.
    :param configuration: Factor levels of the scenario.
    :param execution: Execution number.
    :param band: Nominal load band.
    :return: dict produced by the operation.
    """
    row = dict(zip(FEATURE_COLUMNS, (*configuration, band + execution)))
    row.update({target: 10.0 + band + execution for target in TARGET_COLUMNS})
    row.update(
        run_id=f"{scenario_id}_exec{execution}_band{band}",
        scenario_id=scenario_id,
        execution_number=execution,
        nominal_users=band,
        level_index=1,
        level_start=0,
        level_end=10,
    )
    return row


@pytest.fixture
def datasets() -> dict[str, SteadyStateDataset]:
    """Materialize every dataset group the way the dataset builder would.

    :return: dict[str, SteadyStateDataset] produced by the operation.
    """
    rows = []
    for index, configuration in enumerate(CONFIGURATIONS, start=1):
        scenario_id = f"s_{index:02d}"
        for execution, band in product(REGULAR_EXECUTION_NUMBERS, LOAD_NOMINAL_LEVELS):
            split = regular_split(scenario_id, execution)
            row = measurement_window(scenario_id, configuration, execution, band)
            rows.append(row | {"dataset_group": f"regular_{split}"})
    frame = pd.DataFrame(rows)
    return {
        group: create_dataset(part, group)
        for group, part in frame.groupby("dataset_group", sort=False)
    }


def without_selection_executions(
    datasets: dict[str, SteadyStateDataset],
) -> dict[str, SteadyStateDataset]:
    """Drop the execution every configuration reserved for selection.

    :param datasets: Datasets of the experiment, by group.
    :return: dict[str, SteadyStateDataset] produced by the operation.
    """
    reduced = {}
    for group, dataset in datasets.items():
        if not group.startswith("regular_"):
            reduced[group] = dataset
            continue
        kept = np.array(
            [
                held_out_validation_execution(scenario) != execution
                for scenario, execution in zip(
                    dataset.identifiers["scenario_id"],
                    dataset.identifiers["execution_number"],
                )
            ]
        )
        if kept.any():
            reduced[group] = Fold.subset(dataset, kept, group)
    return reduced


def selected_runs(dataset: SteadyStateDataset) -> set[tuple[str, int]]:
    """Name the configuration and execution of every row of a group.

    :param dataset: Group the rows belong to.
    :return: set[tuple[str, int]] produced by the operation.
    """
    return set(
        zip(
            dataset.identifiers["scenario_id"],
            dataset.identifiers["execution_number"],
        )
    )


def fold_summary(fold: str, sample_count: int, error: float | None) -> dict:
    """Build one per-fold summary record.

    :param fold: Fold name.
    :param sample_count: Samples the fold scored.
    :param error: Value reported for every error metric.
    :return: dict produced by the operation.
    """
    return {
        "model": "dummy",
        "dataset_group": "combinatorial_generalization_test",
        "status": "completed",
        "sample_count": sample_count,
        "duration_seconds": 1.0,
        "fold": fold,
        "metrics_by_target": {
            "cpu_usage_percent_avg": {
                "mape": error,
                "mdape": error,
                "mae": error,
                "positive_sample_count": sample_count,
            }
        },
    }


def record_training(monkeypatch, datasets, tmp_path) -> list[tuple]:
    """Train one cheap model per fold and record what each fold was given.

    :param monkeypatch: Pytest monkeypatch fixture.
    :param datasets: Datasets of the experiment, by group.
    :param tmp_path: Directory receiving the results.
    :return: list[tuple] produced by the operation.
    """
    calls: list[tuple] = []

    def train(model_class, training, validation, seconds, directory):
        calls.append(
            (
                seconds,
                set(training.identifiers["scenario_id"]),
                selected_runs(validation) if validation is not None else set(),
            )
        )
        model = model_class()
        model.train(training, validation)
        return model, None, None

    monkeypatch.setattr(run_models, "MODEL_CLASSES", [DummyRegressor])
    monkeypatch.setattr(run_models, "load_datasets", lambda *args: datasets)
    monkeypatch.setattr(
        run_models, "create_results_directory", lambda *args: ("test_run", tmp_path)
    )
    monkeypatch.setattr(run_models, "train_model", train)
    return calls


class TestRegularEvaluation:
    def test_reuses_the_split_the_builder_assigned(self, datasets) -> None:
        (fold,) = RegularEvaluation().folds(datasets)

        datasets = fold.datasets()

        assert {group: data.sample_count for group, data in datasets.items()} == {
            "regular_train": len(CONFIGURATIONS) * TRAIN_EXECUTIONS * BANDS,
            "regular_validation": len(CONFIGURATIONS) * BANDS,
            "regular_test": len(CONFIGURATIONS) * BANDS,
        }
        assert selected_runs(datasets["regular_test"]) == {
            (scenario, regular_roles(scenario)[1]) for scenario in CONFIGURATION_IDS
        }

    def test_refuses_data_without_the_materialized_splits(self, datasets) -> None:
        del datasets["regular_test"]

        with pytest.raises(DatasetError, match="regular_test"):
            RegularEvaluation().folds(datasets)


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


class TestFactorLevelProtocols:
    def test_extrapolation_withholds_both_extremes_of_every_ordered_factor(
        self, datasets
    ) -> None:
        folds = ExtrapolationEvaluation().folds(datasets)

        assert [fold.name for fold in folds] == [
            "cpu_limit_cores=0.5",
            "cpu_limit_cores=1.5",
            "memory_limit_bytes=536870912",
            "memory_limit_bytes=1073741824",
            "replicas=1",
            "replicas=3",
        ]

    def test_interpolation_withholds_the_central_level_of_every_ordered_factor(
        self, datasets
    ) -> None:
        folds = InterpolationEvaluation().folds(datasets)

        assert [fold.name for fold in folds] == [
            "cpu_limit_cores=1",
            "memory_limit_bytes=805306368",
            "replicas=2",
        ]

    @pytest.mark.parametrize(
        "protocol", [ExtrapolationEvaluation(), InterpolationEvaluation()]
    )
    def test_every_fold_tests_a_third_and_trains_on_the_rest(
        self, datasets, protocol
    ) -> None:
        held_out = CONFIGURATIONS_PER_LEVEL
        remaining = len(CONFIGURATIONS) - held_out

        for fold in protocol.folds(datasets):
            partitions = fold.datasets()

            assert partitions[protocol.test_group].sample_count == (
                held_out * EXECUTIONS * BANDS
            )
            assert partitions["regular_train"].sample_count == (
                remaining * (EXECUTIONS - 1) * BANDS
            )
            assert partitions["regular_validation"].sample_count == remaining * BANDS

    @pytest.mark.parametrize(
        ("protocol", "factor", "levels"),
        [
            (ExtrapolationEvaluation(), "cpu_limit_cores", {0.5, 1.5}),
            (InterpolationEvaluation(), "cpu_limit_cores", {1.0}),
            (ExtrapolationEvaluation(), "memory_limit_bytes", {536870912, 1073741824}),
            (InterpolationEvaluation(), "memory_limit_bytes", {805306368}),
            (ExtrapolationEvaluation(), "replicas", {1, 3}),
            (InterpolationEvaluation(), "replicas", {2}),
        ],
    )
    def test_the_withheld_level_never_reaches_training_or_selection(
        self, datasets, protocol, factor, levels
    ) -> None:
        index = FEATURE_COLUMNS.index(factor)
        folds = [
            fold for fold in protocol.folds(datasets) if fold.name.startswith(factor)
        ]

        assert {float(fold.name.split("=")[1]) for fold in folds} == levels
        for fold in folds:
            partitions = fold.datasets()
            withheld = float(fold.name.split("=")[1])

            assert set(partitions[protocol.test_group].features[:, index]) == {withheld}
            for group in ("regular_train", "regular_validation"):
                assert withheld not in set(partitions[group].features[:, index])

    @pytest.mark.parametrize(
        "protocol", [ExtrapolationEvaluation(), InterpolationEvaluation()]
    )
    def test_the_two_level_cache_produces_no_fold(self, datasets, protocol) -> None:
        names = [fold.name for fold in protocol.folds(datasets)]

        assert {name.split("=")[0] for name in names} == set(ORDERED_FACTOR_LEVELS)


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


class TestMeanFoldSummaries:
    def test_weighs_folds_equally_instead_of_pooling_predictions(self) -> None:
        summaries = [
            fold_summary("s_01", sample_count=1, error=90.0),
            fold_summary("s_02", sample_count=99, error=10.0),
        ]

        (result,) = CombinatorialGeneralizationEvaluation().mean_fold_summaries(
            summaries, 2
        )

        assert result["metrics_by_target"]["cpu_usage_percent_avg"]["mape"] == 50.0
        assert result["fold_count"] == 2

    def test_sums_the_sample_counts_it_carries(self) -> None:
        summaries = [
            fold_summary("s_01", sample_count=1, error=90.0),
            fold_summary("s_02", sample_count=99, error=10.0),
        ]

        (result,) = CombinatorialGeneralizationEvaluation().mean_fold_summaries(
            summaries, 2
        )

        assert result["sample_count"] == 100
        metrics = result["metrics_by_target"]["cpu_usage_percent_avg"]
        assert metrics["positive_sample_count"] == 100

    def test_refuses_to_rank_a_model_on_fewer_folds(self) -> None:
        summaries = [
            fold_summary("s_01", sample_count=1, error=None),
            fold_summary("s_02", sample_count=99, error=10.0),
        ]

        (result,) = CombinatorialGeneralizationEvaluation().mean_fold_summaries(
            summaries, 2
        )

        assert result["metrics_by_target"]["cpu_usage_percent_avg"]["mape"] is None

    def test_refuses_a_fold_count_that_does_not_match(self) -> None:
        summaries = [fold_summary("s_01", sample_count=1, error=1.0)]

        with pytest.raises(ValueError, match="distinct folds"):
            CombinatorialGeneralizationEvaluation().mean_fold_summaries(
                summaries, len(CONFIGURATIONS)
            )


class TestRun:
    def test_audits_the_partitions_with_one_row_per_run(self, datasets) -> None:
        partitions = RegularEvaluation().folds(datasets)[0].datasets()

        table = run_models.partition_table(partitions)

        assert len(table) == len(CONFIGURATIONS) * EXECUTIONS * BANDS
        assert table["run_id"].is_unique
        assert set(table["dataset_group"]) == set(partitions)

    def test_gives_every_fold_a_fresh_model_and_the_same_budget(
        self, datasets, monkeypatch, tmp_path
    ) -> None:
        calls = record_training(monkeypatch, datasets, tmp_path)

        run_models.run("experiment_1", skip_build=True, tuning_seconds=60)

        extremes = 2 * len(ORDERED_FACTOR_LEVELS)
        centres = len(ORDERED_FACTOR_LEVELS)
        assert len(calls) == 1 + len(CONFIGURATIONS) + extremes + centres
        assert {seconds for seconds, _, _ in calls} == {60}
        for _, fitted, selected in calls[1 : len(CONFIGURATIONS) + 1]:
            assert len(fitted) == len(CONFIGURATIONS) - 1
            assert selected == {
                (scenario, held_out_validation_execution(scenario))
                for scenario in fitted
            }

    def test_writes_one_directory_per_protocol_and_per_fold(
        self, datasets, monkeypatch, tmp_path
    ) -> None:
        record_training(monkeypatch, datasets, tmp_path)

        run_models.run("experiment_1", skip_build=True, tuning_seconds=0)

        assert (tmp_path / "regular" / "partitions.csv").is_file()
        assert (
            tmp_path / "extrapolation" / "cpu_limit_cores=0.5" / "partitions.csv"
        ).is_file()
        assert (
            tmp_path / "interpolation" / "cpu_limit_cores=1" / "partitions.csv"
        ).is_file()
        assert (
            tmp_path / "combinatorial_generalization" / "s_36" / "partitions.csv"
        ).is_file()
        assert not (
            tmp_path / "combinatorial_generalization" / "partitions.csv"
        ).exists()

    def test_a_single_fold_keeps_the_layout_of_its_protocol(
        self, datasets, monkeypatch, tmp_path
    ) -> None:
        record_training(monkeypatch, datasets, tmp_path)
        protocol = InterpolationEvaluation()
        (fold,) = protocol.folds(datasets)[:1]
        directory = tmp_path / protocol.name

        run_models.execute_protocol(
            "experiment_1", "test_run", protocol, [fold], directory, 0.0, True, 1, 1
        )

        assert (directory / fold.name / "partitions.csv").is_file()
        assert (directory / "fold_metrics.json").is_file()
        summary = json.loads((directory / "summary.json").read_text())
        assert {record["fold_count"] for record in summary["results"]} == {1}

    def test_counts_folds_and_trainings_over_the_whole_run(
        self, datasets, monkeypatch, tmp_path, capsys
    ) -> None:
        record_training(monkeypatch, datasets, tmp_path)
        total = 1 + len(CONFIGURATIONS) + 3 * len(ORDERED_FACTOR_LEVELS)

        run_models.run("experiment_1", skip_build=True, tuning_seconds=0)

        lines = capsys.readouterr().out.splitlines()
        folds = [line for line in lines if line.startswith("Fold ")]
        trainings = [line for line in lines if line.endswith("Training dummy...")]
        assert folds[0] == "Fold 1/%d: regular regular" % total
        assert folds[-1].startswith(f"Fold {total}/{total}: extrapolation ")
        assert trainings[0] == f"[1/{total}] Training dummy..."
        assert trainings[-1] == f"[{total}/{total}] Training dummy..."

    def test_archives_every_fold_without_serializing_its_estimator(
        self, datasets, monkeypatch, tmp_path
    ) -> None:
        record_training(monkeypatch, datasets, tmp_path)

        run_models.run("experiment_1", skip_build=True, tuning_seconds=0)

        fold = tmp_path / "combinatorial_generalization" / "s_01" / "models" / "dummy"
        assert (fold / "parameters.json").is_file()
        assert (fold / "combinatorial_generalization_test").is_dir()
        assert not list(fold.glob("*.joblib"))
        assert list((tmp_path / "regular" / "models" / "dummy").glob("*.joblib"))

    def test_scores_the_training_group_without_archiving_its_predictions(
        self, datasets, monkeypatch, tmp_path
    ) -> None:
        record_training(monkeypatch, datasets, tmp_path)

        run_models.run("experiment_1", skip_build=True, tuning_seconds=0)

        fold = tmp_path / "combinatorial_generalization" / "s_01" / "models" / "dummy"
        assert (fold / "regular_train" / "metrics.json").is_file()
        assert not (fold / "regular_train" / "predictions.csv").exists()
        assert (
            fold / "combinatorial_generalization_test" / "predictions.csv"
        ).is_file()
        regular = tmp_path / "regular" / "models" / "dummy"
        assert (regular / "regular_train" / "predictions.csv").is_file()

    def test_keeps_the_fold_metrics_behind_every_aggregate(
        self, datasets, monkeypatch, tmp_path
    ) -> None:
        record_training(monkeypatch, datasets, tmp_path)

        run_models.run("experiment_1", skip_build=True, tuning_seconds=0)

        per_fold = json.loads(
            (
                tmp_path / "combinatorial_generalization" / "fold_metrics.json"
            ).read_text()
        )
        aggregated = json.loads(
            (tmp_path / "combinatorial_generalization" / "summary.json").read_text()
        )
        scored = [
            record
            for record in per_fold["results"]
            if record["dataset_group"] == "combinatorial_generalization_test"
        ]

        assert {record["fold"] for record in scored} == CONFIGURATION_IDS
        assert all(
            record["fold_count"] == len(CONFIGURATIONS)
            for record in aggregated["results"]
        )
        assert all(
            record["aggregation"] == "arithmetic_mean_over_folds"
            for record in aggregated["results"]
        )

    def test_summarizes_the_training_run_with_one_row_per_protocol_test(
        self, datasets, monkeypatch, tmp_path
    ) -> None:
        record_training(monkeypatch, datasets, tmp_path)

        run_models.run("experiment_1", skip_build=True, tuning_seconds=0)

        summary = pd.read_csv(tmp_path / "summary.csv")
        manifest = json.loads((tmp_path / "run_manifest.json").read_text())

        assert set(summary["dataset_group"]) == {
            "regular_test",
            "combinatorial_generalization_test",
            "interpolation",
            "extrapolation",
        }
        assert list(manifest["protocols"]) == [
            "regular",
            "combinatorial_generalization",
            "interpolation",
            "extrapolation",
        ]
