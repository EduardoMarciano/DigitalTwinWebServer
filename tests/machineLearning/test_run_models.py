from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from machineLearning import run_models
from machineLearning.dataset.execution_roles import held_out_validation_execution
from machineLearning.protocols import InterpolationEvaluation, RegularEvaluation
from tests.machineLearning.protocols.support import (
    BANDS,
    CONFIGURATION_IDS,
    CONFIGURATIONS,
    EXECUTIONS,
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
        assert [model.name for model in run_models.MODEL_CLASSES] == [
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
        assert capsys.readouterr().err == "Dataset build failed: No space left on device\n"

    def test_main_reports_a_dataset_failure(self, monkeypatch, capsys) -> None:
        monkeypatch.setattr(
            run_models,
            "parse_arguments",
            lambda: SimpleNamespace(
                experiment_id="experiment_1",
                skip_build=False,
                build_only=False,
                tuning_seconds=0,
            ),
        )

        def fail(experiment_id, skip_build=False, tuning_seconds=0.0):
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
            ),
        )
        monkeypatch.setattr(
            run_models,
            "run",
            lambda experiment_id, skip_build=False, tuning_seconds=0.0: tmp_path,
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
            lambda experiment_id, skip_build=False, tuning_seconds=0.0: calls.append(
                ("run", experiment_id, skip_build, tuning_seconds)
            )
            or tmp_path,
        )
        monkeypatch.setattr(
            run_models,
            "generate_report",
            lambda report, source, experiment_id: calls.append(
                (report.command, experiment_id)
            ),
        )

        assert run_models.run_and_report("experiment_1", True, 30.0) == 0
        assert calls == [
            ("run", "experiment_1", True, 30.0),
            ("table-report", "experiment_1"),
            ("matrix-report", "experiment_1"),
        ]
        assert str(tmp_path) in capsys.readouterr().out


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
