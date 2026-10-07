"""Shape of the manifests and metrics files a training run writes."""

from __future__ import annotations

from machineLearning.results.reporting import manifests


class TestEvaluationManifests:
    def test_metrics_file_carries_the_sample_count(self) -> None:
        assert manifests.build_evaluation_metrics(3, None) == {
            "sample_count": 3,
            "metrics_by_target": None,
        }

    def test_summary_names_the_model_and_the_group(self) -> None:
        summary = manifests.build_evaluation_summary(
            "dummy", "regular_test", "completed", 3, 1.5, {"cpu": {"mape": 1.0}}
        )

        assert summary == {
            "model": "dummy",
            "dataset_group": "regular_test",
            "status": "completed",
            "sample_count": 3,
            "duration_seconds": 1.5,
            "metrics_by_target": {"cpu": {"mape": 1.0}},
        }
