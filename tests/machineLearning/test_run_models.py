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
    saved_directories: list[Path] = []

    def train(self, dataset: SimpleNamespace) -> None:
        self.trained_groups.append(dataset.group)

    def predict(self, dataset: SimpleNamespace) -> np.ndarray:
        self.predicted_groups.append(dataset.group)
        return np.empty((0, 2))

    def save_model(self, directory: Path) -> None:
        self.saved_directories.append(directory)


class RecordingValidationModel(RecordingModel):
    uses_validation_data = True
    validation_groups: list[str | None] = []

    def train(
        self,
        dataset: SimpleNamespace,
        validation_dataset: SimpleNamespace | None = None,
    ) -> None:
        super().train(dataset)
        self.validation_groups.append(
            validation_dataset.group if validation_dataset is not None else None
        )


def grouped_datasets() -> dict[str, list[SimpleNamespace]]:
    def dataset(
        group: str, lookback_windows: int, lookback_seconds: int, sample_count: int
    ):
        prediction_input = SimpleNamespace(
            group=group,
            lookback_windows=lookback_windows,
            lookback_seconds=lookback_seconds,
            sample_count=sample_count,
        )
        return SimpleNamespace(
            group=group,
            lookback_windows=lookback_windows,
            lookback_seconds=lookback_seconds,
            sample_count=sample_count,
            prediction_input=lambda: prediction_input,
        )

    return {
        group: [
            dataset(group, 1, 5, 1),
            dataset(group, 2, 10, 1),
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
    RecordingModel.saved_directories = []
    RecordingValidationModel.validation_groups = []


def configure_run(monkeypatch, tmp_path: Path, datasets):
    results_directory = tmp_path / "results"
    results_directory.mkdir()
    saved: dict[str, object] = {}

    monkeypatch.setattr(run_models, "MODEL_CLASSES", [RecordingModel])
    monkeypatch.setattr(run_models, "build_dataset", lambda experiment_id: None)
    monkeypatch.setattr(
        run_models,
        "load_window_datasets",
        lambda root, experiment_id: datasets,
    )
    monkeypatch.setattr(
        run_models,
        "create_results_directory",
        lambda root, experiment_id: ("training_id", results_directory),
    )
    monkeypatch.setattr(run_models, "save_results", lambda *arguments: {})
    monkeypatch.setattr(
        run_models,
        "save_experiment_summary",
        lambda directory, manifest, summaries: saved.update(manifest=manifest),
    )
    return results_directory, saved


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
            "persistence",
            "moving_average",
            "ridge",
            "svr",
            "mlp",
            "gru",
            "lstm",
            "tcn",
            "random_forest",
            "xgboost",
        ]

    def test_trains_on_regular_and_evaluates_all_three_groups(
        self, monkeypatch, tmp_path: Path
    ) -> None:
        results_directory, saved = configure_run(
            monkeypatch, tmp_path, grouped_datasets()
        )
        output_directory = run_models.run("experiment_1")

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
        assert manifest["lookbacks_seconds"] == [5, 10]
        assert manifest["skipped_lookbacks"] == []
        assert manifest["experiment_id"] == "experiment_1"
        assert RecordingModel.saved_directories == [
            results_directory / "lookbacks" / "5_seconds" / "recording",
            results_directory / "lookbacks" / "10_seconds" / "recording",
        ]

    def test_skips_every_lookback_without_training_samples(
        self, monkeypatch, tmp_path: Path
    ) -> None:
        datasets = grouped_datasets()
        for group_datasets in datasets.values():
            group = group_datasets[0].group
            prediction_input = SimpleNamespace(
                group=group,
                lookback_windows=16,
                lookback_seconds=80,
                sample_count=0,
            )
            group_datasets.append(
                SimpleNamespace(
                    group=group,
                    lookback_windows=16,
                    lookback_seconds=80,
                    sample_count=0,
                    prediction_input=lambda value=prediction_input: value,
                )
            )
        _, saved = configure_run(monkeypatch, tmp_path, datasets)

        run_models.run("experiment_1")

        assert RecordingModel.trained_groups == ["regular_train", "regular_train"]
        assert len(RecordingModel.predicted_groups) == 10
        manifest = saved["manifest"]
        assert manifest["configured_lookbacks_seconds"] == [5, 10, 80]
        assert manifest["lookbacks_seconds"] == [5, 10]
        assert manifest["skipped_lookbacks"] == [
            {
                "lookback_windows": 16,
                "lookback_seconds": 80,
                "reason": "regular_train has no samples for this lookback",
            }
        ]

    def test_passes_only_regular_validation_to_models_that_use_it(
        self, monkeypatch, tmp_path: Path
    ) -> None:
        datasets = grouped_datasets()
        configure_run(monkeypatch, tmp_path, datasets)
        monkeypatch.setattr(run_models, "MODEL_CLASSES", [RecordingValidationModel])

        run_models.run("experiment_1")

        assert RecordingValidationModel.trained_groups == [
            "regular_train",
            "regular_train",
        ]
        assert RecordingValidationModel.validation_groups == [
            "regular_validation",
            "regular_validation",
        ]

    def test_runs_only_regular_when_other_groups_have_no_data_for_the_experiment(
        self, monkeypatch, tmp_path: Path
    ) -> None:
        regular_only = {
            group: grouped_datasets()[group]
            for group in ("regular_train", "regular_validation", "regular_test")
        }
        _, saved = configure_run(monkeypatch, tmp_path, regular_only)
        run_models.run("experiment_1")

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
            lambda: SimpleNamespace(experiment_id="experiment_1"),
        )

        def fail(experiment_id):
            raise run_models.DatasetError("invalid dataset")

        monkeypatch.setattr(run_models, "run", fail)
        return_code = run_models.main()

        assert return_code == 1

    def test_main_reports_success(self, monkeypatch, tmp_path: Path, capsys) -> None:
        monkeypatch.setattr(
            run_models,
            "parse_arguments",
            lambda: SimpleNamespace(experiment_id="experiment_1"),
        )
        monkeypatch.setattr(run_models, "run", lambda experiment_id: tmp_path)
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
            lambda: SimpleNamespace(experiment_id="experiment_1"),
        )
        monkeypatch.setattr(run_models, "run", lambda experiment_id: tmp_path)

        def explode(results_directory):
            raise IndexError("boom")

        monkeypatch.setattr(run_models, "build_tables", explode)

        assert run_models.main() == 0

        captured = capsys.readouterr()
        assert str(tmp_path) in captured.out
        assert "Result tables not generated (IndexError)" in captured.err
        assert "can be rebuilt" in captured.err
