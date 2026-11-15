"""The order of the trainings: in turn in one process, or over pinned processes."""

from __future__ import annotations

import json

from machineLearning.execution import folds, strategies
from machineLearning.models import MODEL_CLASSES
from machineLearning.protocols import InterpolationEvaluation, RegularEvaluation
from tests.machineLearning.protocols.support import record_training


class TestStrategies:
    def test_a_single_fold_keeps_the_layout_of_its_protocol(
        self, datasets, monkeypatch, tmp_path
    ) -> None:
        record_training(monkeypatch, datasets, tmp_path)
        protocol = InterpolationEvaluation()
        (fold,) = protocol.folds(datasets)[:1]
        directory = tmp_path / protocol.name

        strategies.execute_protocol(
            "experiment_1", "test_run", protocol, [fold], directory, 0.0, True, 1, 1
        )

        assert (directory / fold.name / "partitions.csv").is_file()
        assert (directory / "fold_metrics.json").is_file()
        summary = json.loads((directory / "summary.json").read_text())
        assert {record["fold_count"] for record in summary["results"]} == {1}

    def test_dispatches_every_registered_model(self) -> None:
        assert {model.name for model in MODEL_CLASSES} == set(
            strategies.PARALLEL_DISPATCH_ORDER
        )

    def test_a_worker_returns_the_failure_instead_of_raising(
        self, datasets, monkeypatch, tmp_path
    ) -> None:
        record_training(monkeypatch, datasets, tmp_path)
        protocol = RegularEvaluation()
        plans = [(protocol, protocol.folds(datasets))]
        monkeypatch.setattr(
            strategies,
            "_parallel_run",
            {
                "experiment_id": "experiment_1",
                "plans": plans,
                "results_directory": tmp_path,
                "tuning_seconds": 0.0,
                "total_trainings": 1,
            },
        )
        (tmp_path / protocol.name).mkdir()

        released = []
        monkeypatch.setattr(
            strategies, "release_freed_memory", lambda: released.append(True)
        )
        task, outcome, error = strategies.train_task((0, 0, 0, 1))
        assert task == (0, 0, 0, 1) and error is None
        assert outcome["model"] == "dummy"

        def fail(*args):
            raise RuntimeError("diverged")

        monkeypatch.setattr(folds, "train_model", fail)
        assert strategies.train_task((0, 0, 0, 1)) == (
            (0, 0, 0, 1),
            None,
            "RuntimeError: diverged",
        )
        assert released == [True, True]

    def test_releasing_memory_hands_freed_heap_back(self) -> None:
        strategies.release_freed_memory()
