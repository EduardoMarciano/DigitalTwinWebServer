from __future__ import annotations

import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from machineLearning import results


class ResultModel:
    name = "result_model"

    def parameters(self) -> dict[str, object]:
        return {"alpha": 1.0}


class TestResults:
    def test_creates_a_unique_results_directory(self, tmp_path: Path) -> None:
        training_id, directory = results.create_results_directory(
            tmp_path, "experiment_1"
        )

        assert directory == tmp_path / "experiment_1" / training_id
        assert directory.is_dir()
        assert training_id.endswith("_utc")

    def test_saves_predictions_metrics_and_parameters(
        self, tmp_path: Path, regression_dataset_factory
    ) -> None:
        dataset = regression_dataset_factory("regular_test")
        predictions = dataset.targets + 1.0

        summary = results.save_results(
            tmp_path, dataset, ResultModel(), predictions, 0.25
        )

        result_directory = tmp_path / "models" / "result_model"
        parameters = json.loads((result_directory / "parameters.json").read_text())
        metrics = json.loads(
            (result_directory / "regular_test" / "metrics.json").read_text()
        )
        assert parameters == {"alpha": 1.0}
        assert metrics["sample_count"] == dataset.sample_count
        assert metrics["cell_count"] == dataset.cell_count
        assert summary["status"] == "completed"
        assert all(
            target_metrics["mae"] == pytest.approx(1.0)
            for target_metrics in summary["metrics_by_target"].values()
        )
        assert (result_directory / "regular_test" / "predictions.csv").is_file()

    def test_non_positive_targets_have_no_percentage(
        self, regression_dataset_factory
    ) -> None:
        dataset = regression_dataset_factory()
        actual = np.zeros_like(dataset.targets)

        metrics = results._metrics(actual, actual)

        assert all(item["mdape"] is None for item in metrics.values())
        assert all(item["mape"] is None for item in metrics.values())
        assert all(item["positive_sample_count"] == 0 for item in metrics.values())

    def test_rejects_prediction_shape_mismatch(
        self, tmp_path: Path, regression_dataset_factory
    ) -> None:
        dataset = regression_dataset_factory()
        with pytest.raises(ValueError, match="returned predictions"):
            results.save_results(
                tmp_path, dataset, ResultModel(), np.empty((1, 2)), 0.1
            )

    def test_saves_an_insufficient_data_result(self, tmp_path: Path) -> None:
        dataset = SimpleNamespace(
            targets=np.empty((0, 2)),
            identifiers=None,
            sample_count=0,
            group="generalization",
        )

        summary = results.save_results(
            tmp_path, dataset, ResultModel(), np.empty((0, 2)), 0.2
        )

        assert summary["status"] == "insufficient_data"
        assert summary["metrics_by_target"] is None

    def test_saves_experiment_manifests_and_flat_summary(self, tmp_path: Path) -> None:
        summaries = [
            {
                "model": "ridge",
                "dataset_group": "regular_test",
                "status": "completed",
                "sample_count": 2,
                "cell_count": 1,
                "duration_seconds": 0.1,
                "metrics_by_target": {"cpu": {"mae": 1.5}},
            },
            {
                "model": "ridge",
                "dataset_group": "generalization",
                "status": "insufficient_data",
                "sample_count": 0,
                "duration_seconds": 0.1,
                "metrics_by_target": None,
            },
        ]

        results.save_experiment_summary(tmp_path, {"status": "completed"}, summaries)

        assert (
            json.loads((tmp_path / "run_manifest.json").read_text())["status"]
            == "completed"
        )
        with (tmp_path / "summary.csv").open(newline="") as summary_file:
            rows = list(csv.DictReader(summary_file))
        assert rows[0]["cpu_mae"] == "1.5"
        assert rows[1]["cpu_mae"] == ""
