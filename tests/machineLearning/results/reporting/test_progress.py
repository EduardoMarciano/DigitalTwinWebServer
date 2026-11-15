"""Terminal messages printed while models are trained."""

from __future__ import annotations

from machineLearning.protocols import Fold, InterpolationEvaluation
from machineLearning.results.reporting import progress


class TestProgress:
    def test_parallel_messages_name_the_cores_and_each_finished_training(self) -> None:
        assert progress.parallel_plan(576, [0, 2, 4], None) == (
            "Running 576 trainings on 3 processes, pinned to CPUs 0, 2, 4, "
            "without a memory budget"
        )
        assert progress.parallel_plan(576, [0, 2], 300.0) == (
            "Running 576 trainings on 2 processes, pinned to CPUs 0, 2, "
            "within a memory budget of 300 GB"
        )
        assert progress.training_finished(
            3, 576, "interpolation", "replicas=2", "mlp", None
        ) == ("[3/576 finished] interpolation replicas=2 mlp done")
        assert progress.training_finished(
            4, 576, "regular", "regular", "svr", "RuntimeError: diverged"
        ) == ("[4/576 finished] regular regular svr failed (RuntimeError: diverged)")

    def test_protocol_plan_names_the_folds_and_the_tuning_state(self) -> None:
        plans = [(InterpolationEvaluation(), [Fold(name="a"), Fold(name="b")])]

        assert progress.protocol_plan(plans, 0.0) == (
            "Protocols: interpolation=2 fold(s), "
            "tuning disabled: every model trains with its defaults"
        )
        assert progress.protocol_plan(plans, 60.0) == (
            "Protocols: interpolation=2 fold(s), tuning 60s per model per fold"
        )

    def test_fold_and_model_messages(self) -> None:
        protocol = InterpolationEvaluation()

        assert progress.fold_started(protocol, 56, 64, Fold(name="replicas=2")) == (
            "Fold 56/64: interpolation replicas=2"
        )
        assert progress.training_label("regular", "regular", "knn") == "regular knn"
        label = progress.training_label("interpolation", "replicas=2", "knn")
        assert label == "interpolation replicas=2 knn"
        assert progress.model_started(2, 9, label) == (
            "[2/9] Training interpolation replicas=2 knn..."
        )
        assert progress.model_finished(2, 9, label, 1.24, None) == (
            "[2/9] interpolation replicas=2 knn done in 1.2s"
        )
        assert (
            progress.model_finished(
                2,
                9,
                "regular knn",
                1.24,
                {"trials": 7, "best_by_target": {"cpu": {"validation_mape": 4.5}}},
            )
            == "[2/9] regular knn done in 1.2s, 7 trials, best validation MAPE by target: cpu=4.500"
        )

    def test_report_not_generated_points_to_the_rebuild_command(self) -> None:
        message = progress.report_not_generated(
            "Matrix report",
            "report",
            "matrix-report",
            ValueError("empty"),
            "experiment_7",
        )

        assert message == (
            "Matrix report not generated (ValueError): empty. The training results "
            "were saved and the report can be rebuilt with matrix-report experiment_7"
        )

    def test_trial_messages(self) -> None:
        label = "combinatorial_generalization s_01 svr"
        assert progress.trial_failed(label, 0, "ValueError: bad", 2.04) == (
            f"{label}: trial 1 failed, ValueError: bad, elapsed=2.0s"
        )
        assert progress.trial_improved(
            label, 4, ["cpu"], {"cpu": 12.3456, "memory": 3.0}, 9.94
        ) == (f"{label}: trial 5, new best validation MAPE: cpu=12.346, elapsed=9.9s")
