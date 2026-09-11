from __future__ import annotations

import json
from itertools import product

import pandas as pd
import pytest

from machineLearning import run_models
from machineLearning.configuration import FEATURE_COLUMNS, TARGET_COLUMNS
from machineLearning.dataset import DatasetError, SteadyStateDataset, create_dataset
from machineLearning.models.dummy import DummyRegressor
from machineLearning.protocols import (
    ExtrapolationEvaluation,
    LeaveOneConfigurationOutEvaluation,
    RegularEvaluation,
)
from machineLearning.protocols.evaluation import Evaluation
from machineLearning.protocols.fold import Fold
from utils.constants import (
    LOAD_NOMINAL_LEVELS,
    REGULAR_EXECUTION_NUMBERS,
    REGULAR_SPLIT_SEQUENCE,
    REGULAR_VALIDATION_EXECUTION,
)

# Complete factorial of the collected levels, one configuration per cell.
CONFIGURATIONS = list(
    product((0.5, 1.0, 1.5), (536870912, 1073741824, 1610612736), (1, 2), (True, False))
)

# Factor values outside the collected range, carried by the external set.
EXTERNAL_CONFIGURATIONS = (
    (2.0, 1073741824, 1, False),
    (1.0, 2147483648, 2, True),
    (1.5, 1610612736, 3, False),
    (2.0, 2147483648, 3, True),
)

BANDS = len(LOAD_NOMINAL_LEVELS)
EXECUTIONS = len(REGULAR_EXECUTION_NUMBERS)
TRAIN_EXECUTIONS = REGULAR_SPLIT_SEQUENCE.count("train")
CONFIGURATION_IDS = {f"r_{index:02d}" for index in range(1, len(CONFIGURATIONS) + 1)}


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
        scenario_id = f"r_{index:02d}"
        for execution, band in product(REGULAR_EXECUTION_NUMBERS, LOAD_NOMINAL_LEVELS):
            split = REGULAR_SPLIT_SEQUENCE[execution - 1]
            row = measurement_window(scenario_id, configuration, execution, band)
            rows.append(row | {"dataset_group": f"regular_{split}"})
    for index, configuration in enumerate(EXTERNAL_CONFIGURATIONS, start=1):
        for band in LOAD_NOMINAL_LEVELS:
            row = measurement_window(f"e_{index:02d}", configuration, 1, band)
            rows.append(row | {"dataset_group": "extrapolation"})
    frame = pd.DataFrame(rows)
    return {
        group: create_dataset(part, group)
        for group, part in frame.groupby("dataset_group", sort=False)
    }


def without_execution(
    datasets: dict[str, SteadyStateDataset], execution: int
) -> dict[str, SteadyStateDataset]:
    """Drop one execution from every regular group of the data.

    :param datasets: Datasets of the experiment, by group.
    :param execution: Execution number to drop.
    :return: dict[str, SteadyStateDataset] produced by the operation.
    """
    reduced = {}
    for group, dataset in datasets.items():
        if not group.startswith("regular_"):
            reduced[group] = dataset
            continue
        kept = (dataset.identifiers["execution_number"] != execution).to_numpy()
        if kept.any():
            reduced[group] = Fold.subset(dataset, kept, group)
    return reduced


def fold_summary(fold: str, sample_count: int, error: float | None) -> dict:
    """Build one per-fold summary record.

    :param fold: Fold name.
    :param sample_count: Samples the fold scored.
    :param error: Value reported for every error metric.
    :return: dict produced by the operation.
    """
    return {
        "model": "dummy",
        "dataset_group": "loco_test",
        "status": "completed",
        "sample_count": sample_count,
        "duration_seconds": 1.0,
        "fold": fold,
        "metrics_by_target": {
            "throughput_rps": {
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
                (
                    set(validation.identifiers["execution_number"])
                    if validation is not None
                    else set()
                ),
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
        assert set(datasets["regular_test"].identifiers["execution_number"]) == {
            REGULAR_SPLIT_SEQUENCE.index("test") + 1
        }

    def test_refuses_data_without_the_materialized_splits(self, datasets) -> None:
        del datasets["regular_test"]

        with pytest.raises(DatasetError, match="regular_test"):
            RegularEvaluation().folds(datasets)


class TestLeaveOneConfigurationOutEvaluation:
    def test_produces_one_fold_per_configuration(self, datasets) -> None:
        folds = LeaveOneConfigurationOutEvaluation().folds(datasets)

        assert len(folds) == len(CONFIGURATIONS)
        assert [fold.name for fold in folds] == sorted(fold.name for fold in folds)
        assert {fold.held_out_configuration for fold in folds} == CONFIGURATION_IDS

    def test_partitions_every_fold_to_the_declared_sizes(self, datasets) -> None:
        remaining = len(CONFIGURATIONS) - 1

        for fold in LeaveOneConfigurationOutEvaluation().folds(datasets):
            datasets = fold.datasets()

            assert datasets["regular_train"].sample_count == (
                remaining * (EXECUTIONS - 1) * BANDS
            )
            assert datasets["regular_validation"].sample_count == remaining * BANDS
            assert datasets["loco_test"].sample_count == EXECUTIONS * BANDS

    def test_withholds_the_configuration_from_training_and_selection(
        self, datasets
    ) -> None:
        for fold in LeaveOneConfigurationOutEvaluation().folds(datasets):
            datasets = fold.datasets()
            fitted = set(datasets["regular_train"].identifiers["scenario_id"])
            selected = set(datasets["regular_validation"].identifiers["scenario_id"])

            assert fold.held_out_configuration not in fitted | selected
            assert set(datasets["loco_test"].identifiers["scenario_id"]) == {
                fold.held_out_configuration
            }
            assert set(datasets["loco_test"].identifiers["execution_number"]) == set(
                REGULAR_EXECUTION_NUMBERS
            )

    def test_selects_on_one_execution_never_used_for_training(self, datasets) -> None:
        for fold in LeaveOneConfigurationOutEvaluation().folds(datasets):
            datasets = fold.datasets()
            fitted = set(datasets["regular_train"].identifiers["execution_number"])

            assert set(
                datasets["regular_validation"].identifiers["execution_number"]
            ) == {REGULAR_VALIDATION_EXECUTION}
            assert fitted == set(REGULAR_EXECUTION_NUMBERS) - {
                REGULAR_VALIDATION_EXECUTION
            }

    def test_scores_every_run_exactly_once_across_the_folds(self, datasets) -> None:
        scored = [
            run_id
            for fold in LeaveOneConfigurationOutEvaluation().folds(datasets)
            for run_id in fold.datasets()["loco_test"].identifiers["run_id"]
        ]

        assert len(scored) == len(set(scored))
        assert len(scored) == len(CONFIGURATIONS) * EXECUTIONS * BANDS

    def test_runs_without_the_selection_execution(self, datasets) -> None:
        reduced = without_execution(datasets, REGULAR_VALIDATION_EXECUTION)

        folds = LeaveOneConfigurationOutEvaluation().folds(reduced)

        assert "regular_validation" not in folds[0].datasets()


class TestExtrapolationEvaluation:
    def test_trains_on_every_configuration_and_keeps_the_test_external(
        self, datasets
    ) -> None:
        (fold,) = ExtrapolationEvaluation().folds(datasets)

        datasets = fold.datasets()

        assert datasets["regular_train"].sample_count == (
            len(CONFIGURATIONS) * (EXECUTIONS - 1) * BANDS
        )
        assert datasets["regular_validation"].sample_count == (
            len(CONFIGURATIONS) * BANDS
        )
        assert datasets["extrapolation"].sample_count == (
            len(EXTERNAL_CONFIGURATIONS) * BANDS
        )
        assert set(datasets["regular_train"].identifiers["scenario_id"]) == (
            CONFIGURATION_IDS
        )

    def test_refuses_data_without_the_external_test_set(self, datasets) -> None:
        del datasets["extrapolation"]

        with pytest.raises(DatasetError, match="external test dataset"):
            ExtrapolationEvaluation().folds(datasets)


class TestFold:
    def test_refuses_to_cut_an_empty_partition_out_of_the_pool(self, datasets) -> None:
        pool = Evaluation.regular_pool(datasets)
        empty = (pool.identifiers["scenario_id"] == "r_99").to_numpy()

        with pytest.raises(DatasetError, match="no samples"):
            Fold.subset(pool, empty, "empty")

    def test_accepts_partitions_that_are_already_materialized(self, datasets) -> None:
        fold = Fold("regular", external=datasets)

        assert fold.datasets() == datasets

    def test_refuses_a_required_partition_that_is_empty(self, datasets) -> None:
        pool = Evaluation.regular_pool(datasets)
        empty = (pool.identifiers["scenario_id"] == "r_99").to_numpy()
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
            fold_summary("r_01", sample_count=1, error=90.0),
            fold_summary("r_02", sample_count=99, error=10.0),
        ]

        (result,) = LeaveOneConfigurationOutEvaluation().mean_fold_summaries(
            summaries, 2
        )

        assert result["metrics_by_target"]["throughput_rps"]["mape"] == 50.0
        assert result["fold_count"] == 2

    def test_sums_the_sample_counts_it_carries(self) -> None:
        summaries = [
            fold_summary("r_01", sample_count=1, error=90.0),
            fold_summary("r_02", sample_count=99, error=10.0),
        ]

        (result,) = LeaveOneConfigurationOutEvaluation().mean_fold_summaries(
            summaries, 2
        )

        assert result["sample_count"] == 100
        metrics = result["metrics_by_target"]["throughput_rps"]
        assert metrics["positive_sample_count"] == 100

    def test_refuses_to_rank_a_model_on_fewer_folds(self) -> None:
        summaries = [
            fold_summary("r_01", sample_count=1, error=None),
            fold_summary("r_02", sample_count=99, error=10.0),
        ]

        (result,) = LeaveOneConfigurationOutEvaluation().mean_fold_summaries(
            summaries, 2
        )

        assert result["metrics_by_target"]["throughput_rps"]["mape"] is None

    def test_refuses_a_fold_count_that_does_not_match(self) -> None:
        summaries = [fold_summary("r_01", sample_count=1, error=1.0)]

        with pytest.raises(ValueError, match="distinct folds"):
            LeaveOneConfigurationOutEvaluation().mean_fold_summaries(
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

        assert len(calls) == len(CONFIGURATIONS) + 2
        assert {seconds for seconds, _, _ in calls} == {60}
        for _, fitted, selected in calls[1 : len(CONFIGURATIONS) + 1]:
            assert len(fitted) == len(CONFIGURATIONS) - 1
            assert selected == {REGULAR_VALIDATION_EXECUTION}

    def test_writes_one_directory_per_protocol_and_per_fold(
        self, datasets, monkeypatch, tmp_path
    ) -> None:
        record_training(monkeypatch, datasets, tmp_path)

        run_models.run("experiment_1", skip_build=True, tuning_seconds=0)

        assert (tmp_path / "regular" / "partitions.csv").is_file()
        assert (tmp_path / "extrapolation" / "partitions.csv").is_file()
        assert (tmp_path / "loco" / "r_36" / "partitions.csv").is_file()
        assert not (tmp_path / "loco" / "partitions.csv").exists()

    def test_archives_every_fold_without_serializing_its_estimator(
        self, datasets, monkeypatch, tmp_path
    ) -> None:
        record_training(monkeypatch, datasets, tmp_path)

        run_models.run("experiment_1", skip_build=True, tuning_seconds=0)

        fold = tmp_path / "loco" / "r_01" / "models" / "dummy"
        assert (fold / "parameters.json").is_file()
        assert (fold / "loco_test").is_dir()
        assert not list(fold.glob("*.joblib"))
        assert list((tmp_path / "regular" / "models" / "dummy").glob("*.joblib"))

    def test_scores_the_training_group_without_archiving_its_predictions(
        self, datasets, monkeypatch, tmp_path
    ) -> None:
        record_training(monkeypatch, datasets, tmp_path)

        run_models.run("experiment_1", skip_build=True, tuning_seconds=0)

        fold = tmp_path / "loco" / "r_01" / "models" / "dummy"
        assert (fold / "regular_train" / "metrics.json").is_file()
        assert not (fold / "regular_train" / "predictions.csv").exists()
        assert (fold / "loco_test" / "predictions.csv").is_file()
        regular = tmp_path / "regular" / "models" / "dummy"
        assert (regular / "regular_train" / "predictions.csv").is_file()

    def test_keeps_the_fold_metrics_behind_every_aggregate(
        self, datasets, monkeypatch, tmp_path
    ) -> None:
        record_training(monkeypatch, datasets, tmp_path)

        run_models.run("experiment_1", skip_build=True, tuning_seconds=0)

        per_fold = json.loads((tmp_path / "loco" / "fold_metrics.json").read_text())
        aggregated = json.loads((tmp_path / "loco" / "summary.json").read_text())
        scored = [
            record
            for record in per_fold["results"]
            if record["dataset_group"] == "loco_test"
        ]

        assert {record["fold"] for record in scored} == CONFIGURATION_IDS
        assert all(
            record["fold_count"] == len(CONFIGURATIONS)
            for record in aggregated["results"]
        )
        assert (
            "arithmetic mean over folds"
            in (tmp_path / "loco" / "tables.txt").read_text()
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
            "loco_test",
            "extrapolation",
        }
        assert list(manifest["protocols"]) == ["regular", "loco", "extrapolation"]
