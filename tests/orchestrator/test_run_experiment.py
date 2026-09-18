from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

from machineLearning.dataset import regular_roles
from orchestrator import http, orchestrator
from tests.orchestrator.support import arguments
from utils import paths
from utils.constants import (
    DEV_REGULAR_EXECUTION_NUMBERS,
    LOAD_NOMINAL_LEVELS,
    REGULAR_SCENARIO_ORDER,
)

import run_experiment


class TestRunExperiment:
    def test_dev_covers_a_sample_of_the_catalog(self) -> None:
        assert run_experiment.selected_scenario_ids("dev") == (
            "s_01",
            "s_02",
            "s_28",
            "s_31",
            "s_32",
        )
        assert run_experiment.build_experiment_plan("dev") == [
            (scenario_id, execution_number, nominal_users)
            for scenario_id, execution_number in (
                (scenario_id, execution_number)
                for scenario_id in run_experiment.DEV_SCENARIO_IDS
                for execution_number in run_experiment.DEV_REGULAR_EXECUTION_NUMBERS
            )
            for nominal_users in run_experiment.DEV_LOAD_NOMINAL_LEVELS
        ]

    def test_dev_all_covers_every_scenario_with_the_reduced_execution_plan(
        self,
    ) -> None:
        assert run_experiment.selected_scenario_ids(
            "dev_all"
        ) == run_experiment.selected_scenario_ids("all")

        plan = run_experiment.build_experiment_plan("dev_all")

        bands = len(run_experiment.DEV_LOAD_NOMINAL_LEVELS)
        assert len(plan) == 162 * bands
        assert {execution_number for _, execution_number, _ in plan} == set(
            run_experiment.DEV_REGULAR_EXECUTION_NUMBERS
        )
        assert {nominal_users for _, _, nominal_users in plan} == set(
            run_experiment.DEV_LOAD_NOMINAL_LEVELS
        )

    def test_development_modes_use_first_upper_median_and_last_bands(self) -> None:
        assert run_experiment.DEV_LOAD_NOMINAL_LEVELS == (
            LOAD_NOMINAL_LEVELS[0],
            LOAD_NOMINAL_LEVELS[len(LOAD_NOMINAL_LEVELS) // 2],
            LOAD_NOMINAL_LEVELS[-1],
        )

    @pytest.mark.parametrize(
        ("selection", "expected_runs"), (("dev", 30), ("dev_all", 324))
    )
    def test_no_validation_omits_only_regular_validation_runs(
        self, selection: str, expected_runs: int
    ) -> None:
        plan = run_experiment.build_experiment_plan(selection, no_validation=True)

        assert len(plan) == expected_runs
        assert {nominal_users for _, _, nominal_users in plan} == set(
            run_experiment.DEV_LOAD_NOMINAL_LEVELS
        )
        for scenario_id in {scenario_id for scenario_id, _, _ in plan}:
            validation, _ = regular_roles(scenario_id, DEV_REGULAR_EXECUTION_NUMBERS)

            assert {
                execution_number
                for planned, execution_number, _ in plan
                if planned == scenario_id
            } == set(DEV_REGULAR_EXECUTION_NUMBERS) - {validation}

    def test_dev_all_is_an_accepted_selection_mode(self) -> None:
        assert run_experiment.scenario_id("dev_all") == "dev_all"

    @pytest.mark.parametrize("selection", ["dev", "dev_all"])
    def test_no_validation_argument_is_accepted_for_development_modes(
        self, monkeypatch, selection: str
    ) -> None:
        monkeypatch.setattr(
            sys, "argv", ["run_experiment.py", selection, "--no-validation"]
        )

        parsed = run_experiment.parse_arguments()

        assert parsed.scenario_id == selection
        assert parsed.no_validation is True

    @pytest.mark.parametrize("selection", ["all", "s_01", "s_36"])
    def test_no_validation_argument_rejects_non_development_modes(
        self, monkeypatch, selection: str
    ) -> None:
        monkeypatch.setattr(
            sys, "argv", ["run_experiment.py", selection, "--no-validation"]
        )

        with pytest.raises(SystemExit) as error:
            run_experiment.parse_arguments()

        assert error.value.code == 2

    def test_regular_scenarios_run_eight_times_outside_dev(self) -> None:
        bands = len(run_experiment.LOAD_NOMINAL_LEVELS)
        assert run_experiment.build_experiment_plan("s_01") == [
            ("s_01", execution_number, nominal_users)
            for execution_number in range(1, 9)
            for nominal_users in run_experiment.LOAD_NOMINAL_LEVELS
        ]
        all_plan = run_experiment.build_experiment_plan("all")
        assert len(all_plan) == 432 * bands
        assert all(scenario_id.startswith("s_") for scenario_id, _, _ in all_plan)

    def test_dev_selects_only_known_scenarios(self) -> None:
        for identifier in run_experiment.DEV_SCENARIO_IDS:
            assert run_experiment.scenario_id(identifier) == identifier

    @pytest.mark.parametrize("value", ["0", "01", "-1", "x"])
    def test_positive_integer_rejects_invalid_values(self, value: str) -> None:
        with pytest.raises(argparse.ArgumentTypeError):
            run_experiment.positive_integer(value)

    @pytest.mark.parametrize("value", ["bad", "0", "nan", "inf"])
    def test_positive_float_rejects_invalid_values(self, value: str) -> None:
        with pytest.raises(argparse.ArgumentTypeError):
            run_experiment.positive_float(value)

    @pytest.mark.parametrize("value", ["all", "dev", "dev_all", "s_01", "s_36"])
    def test_scenario_id_accepts_known_values(self, value: str) -> None:
        assert run_experiment.scenario_id(value) == value

    @pytest.mark.parametrize("value", ["s_00", "s_55", "r_01", "g_01", "e_01", "s_99"])
    def test_scenario_id_rejects_unknown_values(self, value: str) -> None:
        with pytest.raises(argparse.ArgumentTypeError):
            run_experiment.scenario_id(value)

    @pytest.mark.parametrize("value", ["0s", "01s", "1.5s", "5d", "s"])
    def test_duration_rejects_invalid_values(self, value: str) -> None:
        with pytest.raises(argparse.ArgumentTypeError):
            run_experiment.duration(value)

    def test_all_selects_every_scenario_of_the_catalog(self) -> None:
        observed = run_experiment.selected_scenario_ids("all")

        assert observed == REGULAR_SCENARIO_ORDER
        assert len(observed) == 54
        assert set(observed) == {
            f"{group}_{index:02d}"
            for group, limit in run_experiment.SCENARIO_GROUP_LIMITS.items()
            for index in range(1, limit + 1)
        }

    def test_duration_and_timestamp_helpers(self) -> None:
        assert run_experiment.duration("5m") == "5m"
        assert orchestrator.duration_seconds("5m") == 300
        timestamp = datetime(2026, 8, 11, tzinfo=timezone.utc)
        assert orchestrator.timestamp_text(timestamp).endswith("Z")

    def test_banner_identifies_the_scenario_and_batch_progress(self, capsys) -> None:
        run_experiment.print_scenario_banner("s_11", 32, 40)

        banner = capsys.readouterr().out
        assert "DIGITAL TWIN" in banner
        assert "Scenario: s_11" in banner
        assert "Progress: 32/40" in banner

    def test_increments_the_experiment_id_in_a_text_file(self, tmp_path: Path) -> None:
        assert run_experiment.next_experiment_id(tmp_path) == "experiment_1"
        assert run_experiment.next_experiment_id(tmp_path) == "experiment_2"
        counter = tmp_path / run_experiment.EXPERIMENT_COUNTER_FILE
        assert counter.read_text(encoding="utf-8") == "2\n"

    def test_rejects_an_invalid_experiment_counter(self, tmp_path: Path) -> None:
        counter = tmp_path / run_experiment.EXPERIMENT_COUNTER_FILE
        counter.parent.mkdir(parents=True)
        counter.write_text("invalid\n", encoding="utf-8")

        with pytest.raises(run_experiment.ExperimentError, match="Invalid experiment"):
            run_experiment.next_experiment_id(tmp_path)

    def test_all_runs_the_complete_ordered_experimental_space(
        self, monkeypatch
    ) -> None:
        executed = []
        experiment_ids = []
        waits = []
        monkeypatch.setattr(run_experiment, "parse_arguments", arguments)
        monkeypatch.setattr(run_experiment, "verify_seed", lambda root: None)
        monkeypatch.setattr(
            run_experiment, "next_experiment_id", lambda root: "experiment_1"
        )

        def execute(item):
            executed.append(item.scenario_id)
            experiment_ids.append(item.experiment_id)
            return Path("data/raw") / item.scenario_id

        monkeypatch.setattr(run_experiment, "execute_run", execute)
        monkeypatch.setattr(http.time, "sleep", waits.append)
        monkeypatch.setattr(run_experiment, "train_models", lambda experiment_id: 0)
        return_code = run_experiment.main()

        bands = len(run_experiment.LOAD_NOMINAL_LEVELS)
        assert return_code == 0
        assert len(executed) == 432 * bands
        assert set(experiment_ids) == {"experiment_1"}
        expected = [
            scenario_id
            for scenario_id in REGULAR_SCENARIO_ORDER
            for _ in range(8 * bands)
        ]
        assert executed == expected
        assert executed[: 8 * bands] == [REGULAR_SCENARIO_ORDER[0]] * 8 * bands
        assert waits == []

    def test_refuses_to_start_a_campaign_on_a_stale_seed(
        self, monkeypatch, capsys
    ) -> None:
        executed = []

        def refuse(root) -> None:
            raise run_experiment.SeedError("seed.sql is out of date")

        monkeypatch.setattr(run_experiment, "parse_arguments", arguments)
        monkeypatch.setattr(run_experiment, "verify_seed", refuse)
        monkeypatch.setattr(
            run_experiment, "execute_run", lambda item: executed.append(item)
        )

        return_code = run_experiment.main()

        assert return_code == 1
        assert executed == []
        assert "seed.sql is out of date" in capsys.readouterr().err

    def test_checks_the_seed_before_starting_a_campaign(self, monkeypatch) -> None:
        checked = []

        monkeypatch.setattr(run_experiment, "SCENARIO_GROUP_LIMITS", {"s": 1})
        monkeypatch.setattr(run_experiment, "parse_arguments", arguments)
        monkeypatch.setattr(
            run_experiment, "verify_seed", lambda root: checked.append(root)
        )
        monkeypatch.setattr(
            run_experiment, "next_experiment_id", lambda root: "experiment_1"
        )
        monkeypatch.setattr(
            run_experiment, "execute_run", lambda parsed: Path("data/raw")
        )
        monkeypatch.setattr(http.time, "sleep", lambda seconds: None)
        monkeypatch.setattr(run_experiment, "train_models", lambda experiment_id: 0)

        assert run_experiment.main() == 0
        assert checked == [paths.repository_root()]

    def test_batch_continues_after_an_experiment_failure(
        self, monkeypatch, capsys
    ) -> None:
        completed = []

        def execute(item: argparse.Namespace) -> Path:
            if item.scenario_id == "s_02":
                raise run_experiment.ExperimentError("expected failure")
            completed.append(item.scenario_id)
            return Path("data/raw") / item.scenario_id

        monkeypatch.setattr(run_experiment, "SCENARIO_GROUP_LIMITS", {"s": 3})
        monkeypatch.setattr(run_experiment, "parse_arguments", arguments)
        monkeypatch.setattr(run_experiment, "verify_seed", lambda root: None)
        monkeypatch.setattr(
            run_experiment, "next_experiment_id", lambda root: "experiment_1"
        )
        monkeypatch.setattr(run_experiment, "execute_run", execute)
        monkeypatch.setattr(http.time, "sleep", lambda seconds: None)
        return_code = run_experiment.main()

        bands = len(run_experiment.LOAD_NOMINAL_LEVELS)
        assert return_code == 1
        assert completed == [
            scenario_id
            for scenario_id in REGULAR_SCENARIO_ORDER
            if scenario_id != "s_02"
            for _ in range(8 * bands)
        ]
        error_output = capsys.readouterr().out
        for execution_number in (1, 2, 3, 8):
            for nominal_users in run_experiment.LOAD_NOMINAL_LEVELS:
                assert (
                    f"- s_02 execution {execution_number} "
                    f"band {nominal_users}: expected failure"
                ) in error_output

    def test_trains_the_models_when_the_campaign_has_no_failures(
        self, monkeypatch
    ) -> None:
        trained = []

        def train(experiment_id: str) -> int:
            trained.append(experiment_id)
            return 0

        monkeypatch.setattr(run_experiment, "SCENARIO_GROUP_LIMITS", {"s": 1})
        monkeypatch.setattr(run_experiment, "parse_arguments", arguments)
        monkeypatch.setattr(run_experiment, "verify_seed", lambda root: None)
        monkeypatch.setattr(
            run_experiment, "next_experiment_id", lambda root: "experiment_1"
        )
        monkeypatch.setattr(
            run_experiment, "execute_run", lambda parsed: Path("data/raw")
        )
        monkeypatch.setattr(run_experiment, "train_models", train)

        assert run_experiment.main() == 0
        assert trained == ["experiment_1"]

    def test_does_not_train_a_campaign_that_has_a_failed_execution(
        self, monkeypatch, capsys
    ) -> None:
        trained = []

        def execute(item: argparse.Namespace) -> Path:
            if item.scenario_id == "s_02":
                raise run_experiment.ExperimentError("expected failure")
            return Path("data/raw") / item.scenario_id

        monkeypatch.setattr(run_experiment, "SCENARIO_GROUP_LIMITS", {"s": 3})
        monkeypatch.setattr(run_experiment, "parse_arguments", arguments)
        monkeypatch.setattr(run_experiment, "verify_seed", lambda root: None)
        monkeypatch.setattr(
            run_experiment, "next_experiment_id", lambda root: "experiment_1"
        )
        monkeypatch.setattr(run_experiment, "execute_run", execute)
        monkeypatch.setattr(http.time, "sleep", lambda seconds: None)
        monkeypatch.setattr(
            run_experiment, "train_models", lambda experiment_id: trained.append(1)
        )

        assert run_experiment.main() == 1
        assert trained == []
        assert "The models were not trained" in capsys.readouterr().out

    def test_training_reports_the_results_and_the_derived_reports(
        self, monkeypatch, capsys
    ) -> None:
        calls = []

        monkeypatch.setattr(
            run_experiment.run_models,
            "run",
            lambda experiment_id: calls.append(("run", experiment_id))
            or Path("data/results/experiment_1/training"),
        )
        monkeypatch.setattr(
            run_experiment.run_models,
            "build_tables_for",
            lambda directory, experiment_id: calls.append(("tables", experiment_id)),
        )
        monkeypatch.setattr(
            run_experiment.run_models,
            "build_matrix_for",
            lambda experiment_id: calls.append(("matrix", experiment_id)),
        )

        assert run_experiment.train_models("experiment_1") == 0
        assert calls == [
            ("run", "experiment_1"),
            ("tables", "experiment_1"),
            ("matrix", "experiment_1"),
        ]
        assert "data/results/experiment_1/training" in capsys.readouterr().out

    def test_training_failure_keeps_the_raw_data_of_the_campaign(
        self, monkeypatch, capsys
    ) -> None:
        def fail(experiment_id: str) -> Path:
            raise ValueError("regular_train.csv is missing")

        monkeypatch.setattr(run_experiment.run_models, "run", fail)

        assert run_experiment.train_models("experiment_1") == 1
        error_output = capsys.readouterr().err
        assert "Models not trained (ValueError)" in error_output
        assert "raw data of experiment_1 is complete" in error_output
        assert "run-models experiment_1" in error_output

    def test_the_estimate_includes_the_drain_of_every_run(self) -> None:
        plan = [
            ("s_01", 1, LOAD_NOMINAL_LEVELS[0]),
            ("s_01", 1, LOAD_NOMINAL_LEVELS[-1]),
        ]

        estimate = run_experiment.plan_duration_seconds(plan)

        assert estimate - len(plan) * run_experiment.LOAD_DRAIN_SECONDS == sum(
            run_experiment.load_duration_seconds(band)
            + run_experiment.LOAD_WARMUP_SECONDS
            + run_experiment.RUN_OVERHEAD_SECONDS
            for _, _, band in plan
        )
