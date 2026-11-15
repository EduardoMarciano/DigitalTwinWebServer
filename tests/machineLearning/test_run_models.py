from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from machineLearning import run_models
from machineLearning.execution import cpus, folds, strategies
from machineLearning.dataset.execution_roles import held_out_validation_execution
from machineLearning.models import MODEL_CLASSES, DummyRegressor, RidgeModel
from tests.machineLearning.protocols.support import (
    CONFIGURATION_IDS,
    CONFIGURATIONS,
    ORDERED_FACTOR_LEVELS,
    record_training,
)
from utils import paths


class TestRunModels:
    def test_script_runs_from_any_working_directory(self, tmp_path: Path) -> None:
        script = paths.source_dir() / "machineLearning" / "run_models.py"
        completed = subprocess.run(
            [sys.executable, str(script), "--help"],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=False,
        )

        assert completed.returncode == 0, completed.stderr
        assert "Incremental experiment ID" in completed.stdout

    def test_registers_all_implemented_models(self) -> None:
        assert [model.name for model in MODEL_CLASSES] == [
            "dummy",
            "knn",
            "gam",
            "ridge",
            "svr",
            "mlp",
            "decision_tree",
            "random_forest",
            "xgboost",
        ]

    def test_skip_build_argument_is_accepted(self, monkeypatch) -> None:
        monkeypatch.setattr(
            sys, "argv", ["run_models.py", "experiment_1", "--skip-build"]
        )

        assert run_models.parse_arguments().skip_build is True

    def test_build_only_argument_is_accepted(self, monkeypatch) -> None:
        monkeypatch.setattr(
            sys, "argv", ["run_models.py", "experiment_1", "--build-only"]
        )

        assert run_models.parse_arguments().build_only is True

    def test_main_with_build_only_builds_without_training(
        self, monkeypatch, tmp_path: Path, capsys
    ) -> None:
        monkeypatch.setattr(
            sys, "argv", ["run_models.py", "experiment_1", "--build-only"]
        )
        built = []

        def build(experiment_id: str) -> Path:
            built.append(experiment_id)
            return tmp_path

        def refuse(*arguments, **keywords):
            raise AssertionError("training must not run with --build-only")

        monkeypatch.setattr(run_models, "build_dataset", build)
        monkeypatch.setattr(run_models, "run_and_report", refuse)

        assert run_models.main() == 0
        assert built == ["experiment_1"]
        assert capsys.readouterr().out == f"Dataset generated: {tmp_path}\n"

    def test_main_with_build_only_reports_a_dataset_failure(
        self, monkeypatch, capsys
    ) -> None:
        monkeypatch.setattr(
            sys, "argv", ["run_models.py", "experiment_1", "--build-only"]
        )

        def fail(experiment_id: str) -> Path:
            raise run_models.DatasetError("invalid dataset")

        monkeypatch.setattr(run_models, "build_dataset", fail)

        assert run_models.main() == 1
        assert capsys.readouterr().err == "Dataset build failed: invalid dataset\n"

    def test_main_with_build_only_reports_a_write_failure(
        self, monkeypatch, capsys
    ) -> None:
        monkeypatch.setattr(
            sys, "argv", ["run_models.py", "experiment_1", "--build-only"]
        )

        def fail(experiment_id: str) -> Path:
            raise OSError("No space left on device")

        monkeypatch.setattr(run_models, "build_dataset", fail)

        assert run_models.main() == 1
        assert (
            capsys.readouterr().err == "Dataset build failed: No space left on device\n"
        )

    def test_main_reports_a_dataset_failure(self, monkeypatch, capsys) -> None:
        monkeypatch.setattr(
            run_models,
            "parse_arguments",
            lambda: SimpleNamespace(
                experiment_id="experiment_1",
                skip_build=False,
                build_only=False,
                tuning_seconds=0,
                processes=1,
                memory_budget_gb=None,
            ),
        )

        def fail(experiment_id, skip_build, tuning_seconds, processes, budget):
            raise run_models.DatasetError("invalid dataset")

        monkeypatch.setattr(run_models, "run", fail)
        return_code = run_models.main()

        assert return_code == 1
        error_output = capsys.readouterr().err
        assert "Models not trained (DatasetError)" in error_output
        assert "run-models experiment_1" in error_output

    def test_main_reports_success(self, monkeypatch, tmp_path: Path, capsys) -> None:
        monkeypatch.setattr(
            run_models,
            "parse_arguments",
            lambda: SimpleNamespace(
                experiment_id="experiment_1",
                skip_build=False,
                build_only=False,
                tuning_seconds=0,
                processes=1,
                memory_budget_gb=None,
            ),
        )
        monkeypatch.setattr(
            run_models,
            "run",
            lambda experiment_id, skip_build, tuning_seconds, processes, budget: (
                tmp_path
            ),
        )
        observed = []
        monkeypatch.setattr(
            run_models,
            "generate_report",
            lambda report, source, experiment_id: observed.append(
                (report, source, experiment_id)
            ),
        )

        assert run_models.main() == 0
        output = capsys.readouterr().out
        assert "Training the models for experiment_1" in output
        assert str(tmp_path) in output
        assert observed[0] == (run_models.TABLES, tmp_path, "experiment_1")

    def test_run_and_report_writes_every_derived_report(
        self, monkeypatch, tmp_path: Path, capsys
    ) -> None:
        calls = []
        monkeypatch.setattr(
            run_models,
            "run",
            lambda experiment_id, skip_build, tuning_seconds, processes, budget: (
                calls.append(
                    (
                        "run",
                        experiment_id,
                        skip_build,
                        tuning_seconds,
                        processes,
                        budget,
                    )
                )
                or tmp_path
            ),
        )
        monkeypatch.setattr(
            run_models,
            "generate_report",
            lambda report, source, experiment_id: calls.append(
                (report.command, experiment_id)
            ),
        )

        assert run_models.run_and_report("experiment_1", True, 30.0, 4, 300.0) == 0
        assert calls == [
            ("run", "experiment_1", True, 30.0, 4, 300.0),
            ("table-report", "experiment_1"),
            ("matrix-report", "experiment_1"),
        ]
        assert str(tmp_path) in capsys.readouterr().out


class TestRun:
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

    def test_counts_folds_and_trainings_over_the_whole_run(
        self, datasets, monkeypatch, tmp_path, capsys
    ) -> None:
        record_training(monkeypatch, datasets, tmp_path)
        total = 1 + len(CONFIGURATIONS) + 3 * len(ORDERED_FACTOR_LEVELS)

        run_models.run("experiment_1", skip_build=True, tuning_seconds=0)

        lines = capsys.readouterr().out.splitlines()
        folds = [line for line in lines if line.startswith("Fold ")]
        trainings = [line for line in lines if line.endswith(" dummy...")]
        assert folds[0] == "Fold 1/%d: regular regular" % total
        assert folds[-1].startswith(f"Fold {total}/{total}: extrapolation ")
        assert trainings[0] == f"[1/{total}] Training regular dummy..."
        assert trainings[-1].startswith(f"[{total}/{total}] Training extrapolation ")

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


def single_core(monkeypatch) -> None:
    """Let two processes share the first core the test may run on.

    :param monkeypatch: Pytest monkeypatch fixture.
    """
    first = min(cpus.os.sched_getaffinity(0))
    monkeypatch.setattr(cpus, "physical_cpus", lambda: [first, first])
    monkeypatch.setattr(strategies, "physical_cpus", lambda: [first, first])


def comparable_files(directory: Path) -> dict[str, object]:
    """Read every result file without the fields that depend on the clock.

    :param directory: Directory of one training run.
    :return: dict[str, object] produced by the operation.
    """
    clock = {"duration_seconds", "started_at", "finished_at", "processes"}

    def without_clock(value):
        if isinstance(value, dict):
            return {
                key: without_clock(item)
                for key, item in value.items()
                if key not in clock
            }
        if isinstance(value, list):
            return [without_clock(item) for item in value]
        return value

    files: dict[str, object] = {}
    for path in sorted(directory.rglob("*")):
        relative = str(path.relative_to(directory))
        if path.suffix == ".json":
            files[relative] = without_clock(json.loads(path.read_text()))
        elif path.name == "summary.csv":
            frame = pd.read_csv(path)
            frame = frame.drop(columns=["duration_seconds"]).fillna("missing")
            files[relative] = frame.to_dict("list")
        elif path.is_file() and path.suffix != ".joblib":
            files[relative] = path.read_bytes()
        else:
            files[relative] = None
    return files


class TestParallelRun:
    def test_writes_the_same_results_as_the_sequential_run(
        self, datasets, monkeypatch, tmp_path
    ) -> None:
        record_training(monkeypatch, datasets, tmp_path)
        monkeypatch.setattr(strategies, "MODEL_CLASSES", [DummyRegressor, RidgeModel])
        monkeypatch.setattr(folds, "generate_report", lambda *args: None)
        single_core(monkeypatch)
        directories = {}
        for processes in (1, 2):
            directory = tmp_path / f"processes_{processes}"
            monkeypatch.setattr(
                run_models,
                "create_results_directory",
                lambda *args, directory=directory: ("test_run", directory),
            )
            run_models.run("experiment_1", True, 0, processes)
            directories[processes] = directory

        manifest = json.loads((directories[2] / "run_manifest.json").read_text())
        assert manifest["processes"] == 2
        assert comparable_files(directories[1]) == comparable_files(directories[2])

    def test_reports_every_failed_training_and_keeps_the_finished_folds(
        self, datasets, monkeypatch, tmp_path
    ) -> None:
        record_training(monkeypatch, datasets, tmp_path)
        monkeypatch.setattr(folds, "generate_report", lambda *args: None)
        single_core(monkeypatch)
        trained = folds.train_model

        def train(model_class, training, validation, seconds, directory, label):
            if directory.name == "s_01":
                raise RuntimeError("diverged")
            return trained(model_class, training, validation, seconds, directory, label)

        monkeypatch.setattr(folds, "train_model", train)

        try:
            run_models.run("experiment_1", True, 0, 2)
        except ValueError as error:
            message = str(error)
        else:
            raise AssertionError("A failed training must fail the run")

        assert message.startswith("1 of ")
        assert (
            "combinatorial_generalization s_01 dummy: RuntimeError: diverged" in message
        )
        protocol = tmp_path / "combinatorial_generalization"
        assert (protocol / "s_02" / "summary.json").is_file()
        assert not (protocol / "s_01" / "summary.json").exists()
        assert not (protocol / "summary.json").exists()
        assert not (tmp_path / "summary.json").exists()

    def test_a_killed_worker_fails_the_run_instead_of_hanging(
        self, datasets, monkeypatch, tmp_path
    ) -> None:
        record_training(monkeypatch, datasets, tmp_path)
        monkeypatch.setattr(folds, "generate_report", lambda *args: None)
        single_core(monkeypatch)
        trained = folds.train_model

        def train(model_class, training, validation, seconds, directory, label):
            if directory.name == "s_01":
                os._exit(1)
            return trained(model_class, training, validation, seconds, directory, label)

        monkeypatch.setattr(folds, "train_model", train)

        with pytest.raises(ValueError, match="BrokenProcessPool"):
            run_models.run("experiment_1", True, 0, 2)
        assert not (tmp_path / "summary.json").exists()

    def test_the_memory_budget_keeps_reservations_from_overlapping(
        self, datasets, monkeypatch, tmp_path
    ) -> None:
        record_training(monkeypatch, datasets, tmp_path)
        monkeypatch.setattr(strategies, "MODEL_CLASSES", [DummyRegressor, RidgeModel])
        monkeypatch.setattr(folds, "generate_report", lambda *args: None)
        monkeypatch.setattr(
            strategies, "MEMORY_RESERVATION_GB", {"dummy": 6.0, "ridge": 6.0}
        )
        single_core(monkeypatch)
        log = tmp_path / "intervals.log"
        trained = folds.train_model

        def train(model_class, training, validation, seconds, directory, label):
            started = time.monotonic()
            result = trained(
                model_class, training, validation, seconds, directory, label
            )
            with log.open("a") as output:
                output.write(f"{started} {time.monotonic()}\n")
            return result

        monkeypatch.setattr(folds, "train_model", train)
        directory = tmp_path / "budgeted"
        monkeypatch.setattr(
            run_models,
            "create_results_directory",
            lambda *args: ("test_run", directory),
        )

        run_models.run("experiment_1", True, 0, 2, 10.0)

        intervals = sorted(
            tuple(map(float, line.split())) for line in log.read_text().splitlines()
        )
        assert len(intervals) == 2 * 64
        assert all(
            previous[1] <= following[0]
            for previous, following in zip(intervals, intervals[1:])
        )
        manifest = json.loads((directory / "run_manifest.json").read_text())
        assert manifest["memory_budget_gb"] == 10.0

    def test_refuses_a_memory_budget_that_cannot_hold_a_training(
        self, monkeypatch
    ) -> None:
        assert strategies.require_memory_budget(None, 1) is None
        assert strategies.require_memory_budget(300.0, 64) == 300.0
        for budget, processes in ((300.0, 1), (4.0, 2), (float("inf"), 2)):
            with pytest.raises(ValueError, match="memory budget"):
                strategies.require_memory_budget(budget, processes)
        with pytest.raises(ValueError, match="memory budget"):
            run_models.run("experiment_1", True, 0, 1, 300.0)

    def test_refuses_more_processes_than_physical_cores(self, monkeypatch) -> None:
        monkeypatch.setattr(cpus, "physical_cpus", lambda: [0, 2])

        try:
            run_models.run("experiment_1", True, 0, 3)
        except ValueError as error:
            assert "only 2 physical cores" in str(error)
        else:
            raise AssertionError("Three processes cannot get a core each")
