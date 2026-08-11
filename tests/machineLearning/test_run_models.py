from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from machineLearning import run_models


class RecordingModel:
    name = "recording"
    trained_groups: list[str] = []
    predicted_groups: list[str] = []

    def train(self, dataset: SimpleNamespace) -> None:
        self.trained_groups.append(dataset.group)

    def predict(self, dataset: SimpleNamespace) -> np.ndarray:
        self.predicted_groups.append(dataset.group)
        return np.empty((0, 3))


def grouped_datasets() -> dict[str, list[SimpleNamespace]]:
    return {
        group: [
            SimpleNamespace(group=group, lookback_seconds=5),
            SimpleNamespace(group=group, lookback_seconds=10),
        ]
        for group in (
            "regular_train",
            "regular_validation",
            "regular_test",
            "generalization",
            "extrapolation",
        )
    }


@pytest.fixture(autouse=True)
def reset_recording_model() -> None:
    RecordingModel.trained_groups = []
    RecordingModel.predicted_groups = []


def configure_run(monkeypatch, tmp_path: Path, datasets):
    results_directory = tmp_path / "results"
    results_directory.mkdir()
    saved: dict[str, object] = {}

    monkeypatch.setattr(run_models, "MODEL_CLASSES", [RecordingModel])
    monkeypatch.setattr(run_models, "build_dataset", lambda date: None)
    monkeypatch.setattr(run_models, "load_window_datasets", lambda root, date: datasets)
    monkeypatch.setattr(
        run_models,
        "create_results_directory",
        lambda root, date: ("training_id", results_directory),
    )
    monkeypatch.setattr(run_models, "save_results", lambda *arguments: {})
    monkeypatch.setattr(
        run_models,
        "save_experiment_summary",
        lambda directory, manifest, summaries: saved.update(manifest=manifest),
    )
    return results_directory, saved


class TestRunModels:
    @pytest.mark.parametrize("value", ["2026_08_10", "31_02_2026", "invalid"])
    def test_rejects_invalid_dataset_dates(self, value: str) -> None:
        with pytest.raises(Exception):
            run_models.parse_date(value)

    def test_parses_a_valid_dataset_date(self) -> None:
        assert run_models.parse_date("10_08_2026") == "10_08_2026"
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
        assert "Dataset date" in completed.stdout

    def test_registers_all_implemented_models(self) -> None:
        assert [model.name for model in run_models.MODEL_CLASSES] == [
            "persistence",
            "moving_average",
            "ridge",
            "random_forest",
            "xgboost",
        ]

    def test_trains_on_regular_and_evaluates_all_three_groups(
        self, monkeypatch, tmp_path: Path
    ) -> None:
        results_directory, saved = configure_run(
            monkeypatch, tmp_path, grouped_datasets()
        )
        output_directory = run_models.run("10_08_2026")

        assert output_directory == results_directory
        assert RecordingModel.trained_groups == ["regular_train", "regular_train"]
        assert RecordingModel.predicted_groups == [
            "regular_train",
            "regular_validation",
            "regular_test",
            "generalization",
            "extrapolation",
            "regular_train",
            "regular_validation",
            "regular_test",
            "generalization",
            "extrapolation",
        ]
        manifest = saved["manifest"]
        assert manifest["training_dataset_group"] == "regular_train"
        assert manifest["evaluation_dataset_groups"] == [
            "regular_train",
            "regular_validation",
            "regular_test",
            "generalization",
            "extrapolation",
        ]

    def test_runs_only_regular_when_other_groups_have_no_data_for_the_date(
        self, monkeypatch, tmp_path: Path
    ) -> None:
        regular_only = {
            group: grouped_datasets()[group]
            for group in ("regular_train", "regular_validation", "regular_test")
        }
        _, saved = configure_run(monkeypatch, tmp_path, regular_only)
        run_models.run("10_08_2026")

        assert RecordingModel.trained_groups == ["regular_train", "regular_train"]
        assert RecordingModel.predicted_groups == [
            "regular_train",
            "regular_validation",
            "regular_test",
            "regular_train",
            "regular_validation",
            "regular_test",
        ]

    def test_main_reports_a_dataset_failure(self, monkeypatch) -> None:
        monkeypatch.setattr(
            run_models,
            "parse_arguments",
            lambda: SimpleNamespace(date="10_08_2026"),
        )

        def fail(date):
            raise run_models.DatasetError("invalid dataset")

        monkeypatch.setattr(run_models, "run", fail)
        return_code = run_models.main()

        assert return_code == 1

    def test_main_reports_success(self, monkeypatch, tmp_path: Path, capsys) -> None:
        monkeypatch.setattr(
            run_models,
            "parse_arguments",
            lambda: SimpleNamespace(date="10_08_2026"),
        )
        monkeypatch.setattr(run_models, "run", lambda date: tmp_path)

        assert run_models.main() == 0
        assert str(tmp_path) in capsys.readouterr().out
