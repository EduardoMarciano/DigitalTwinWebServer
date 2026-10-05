from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from machineLearning import run_models
from utils import paths


class TestRunModels:
    @pytest.mark.parametrize(
        "value", ["run_1", "experiment_0", "experiment_01", "invalid"]
    )
    def test_rejects_invalid_experiment_ids(self, value: str) -> None:
        with pytest.raises(Exception):
            run_models.parse_experiment_id(value)

    def test_parses_a_valid_experiment_id(self) -> None:
        assert run_models.parse_experiment_id("experiment_1") == "experiment_1"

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

    def test_main_reports_a_dataset_failure(self, monkeypatch, capsys) -> None:
        monkeypatch.setattr(
            run_models,
            "parse_arguments",
            lambda: SimpleNamespace(
                experiment_id="experiment_1", skip_build=False, tuning_seconds=0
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
                experiment_id="experiment_1", skip_build=False, tuning_seconds=0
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
            "build_tables_for",
            lambda results_directory, experiment_id: observed.append(
                (results_directory, experiment_id)
            ),
        )
        monkeypatch.setattr(run_models, "build_matrix_for", lambda experiment_id: None)

        assert run_models.main() == 0
        output = capsys.readouterr().out
        assert "Training the models for experiment_1" in output
        assert str(tmp_path) in output
        assert observed == [(tmp_path, "experiment_1")]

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
            "build_tables_for",
            lambda results_directory, experiment_id: calls.append(
                ("tables", experiment_id)
            ),
        )
        monkeypatch.setattr(
            run_models,
            "build_matrix_for",
            lambda experiment_id: calls.append(("matrix", experiment_id)),
        )

        assert run_models.run_and_report("experiment_1", True, 30.0) == 0
        assert calls == [
            ("run", "experiment_1", True, 30.0),
            ("tables", "experiment_1"),
            ("matrix", "experiment_1"),
        ]
        assert str(tmp_path) in capsys.readouterr().out

    def test_failing_tables_do_not_invalidate_the_training(
        self, monkeypatch, tmp_path: Path, capsys
    ) -> None:
        monkeypatch.setattr(
            run_models,
            "parse_arguments",
            lambda: SimpleNamespace(
                experiment_id="experiment_1", skip_build=False, tuning_seconds=0
            ),
        )
        monkeypatch.setattr(
            run_models,
            "run",
            lambda experiment_id, skip_build=False, tuning_seconds=0.0: tmp_path,
        )

        def explode(results_directory):
            raise IndexError("boom")

        monkeypatch.setattr(run_models, "build_tables", explode)
        monkeypatch.setattr(run_models, "build_matrix_for", lambda experiment_id: None)

        assert run_models.main() == 0

        captured = capsys.readouterr()
        assert str(tmp_path) in captured.out
        assert "Result tables not generated (IndexError)" in captured.err
        assert "can be rebuilt" in captured.err


def test_cli_has_no_protocol_selector(monkeypatch):
    monkeypatch.setattr(
        sys, "argv", ["run_models.py", "experiment_1", "--protocol", "regular"]
    )
    with pytest.raises(SystemExit):
        run_models.parse_arguments()
