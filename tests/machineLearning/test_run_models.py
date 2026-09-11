from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from machineLearning import run_models


class TestRunModels:
    @pytest.mark.parametrize(
        "value", ["run_1", "experiment_0", "experiment_01", "invalid"]
    )
    def test_rejects_invalid_experiment_ids(self, value: str) -> None:
        with pytest.raises(Exception):
            run_models.parse_experiment_id(value)

    def test_parses_a_valid_experiment_id(self) -> None:
        assert run_models.parse_experiment_id("experiment_1") == "experiment_1"

    def test_script_imports_from_the_machine_learning_directory(self) -> None:
        repository_directory = Path(__file__).resolve().parents[2]
        completed = subprocess.run(
            [sys.executable, "run_models.py", "--help"],
            cwd=repository_directory / "machineLearning",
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

    def test_main_reports_a_dataset_failure(self, monkeypatch) -> None:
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

        assert run_models.main() == 0
        assert str(tmp_path) in capsys.readouterr().out
        assert observed == [(tmp_path, "experiment_1")]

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
