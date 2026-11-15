from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pytest

from machineLearning.dataset import regular_roles
from orchestrator.services import http
from tests.orchestrator.support import arguments
from utils import paths
from utils.constants import LOAD_NOMINAL_LEVELS, REGULAR_SCENARIO_ORDER, SCENARIO_COUNT
from run_experiment import DEV_REGULAR_EXECUTION_NUMBERS

import run_experiment


class TestRunExperiment:
    def test_dev_covers_a_sample_of_the_catalog(self) -> None:
        assert run_experiment.selected_scenario_ids("dev") == (
            "s_01",
            "s_02",
            "s_28",
            "s_47",
            "s_48",
            "s_53",
            "s_54",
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
        ("selection", "expected_runs"), (("dev", 42), ("dev_all", 324))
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

    def test_dev_minimal_collects_the_center_configuration_in_the_median_band(
        self,
    ) -> None:
        validation, _ = regular_roles("s_28", DEV_REGULAR_EXECUTION_NUMBERS)
        median_band = LOAD_NOMINAL_LEVELS[len(LOAD_NOMINAL_LEVELS) // 2]

        plan = run_experiment.build_experiment_plan("dev_minimal")

        assert run_experiment.selected_scenario_ids("dev_minimal") == ("s_28",)
        assert run_experiment.DEV_MINIMAL_LOAD_NOMINAL_LEVELS == (median_band,)
        assert plan == [
            ("s_28", execution_number, median_band)
            for execution_number in DEV_REGULAR_EXECUTION_NUMBERS
            if execution_number != validation
        ]

    def test_dev_minimal_skips_validation_without_the_flag(self) -> None:
        assert run_experiment.build_experiment_plan(
            "dev_minimal"
        ) == run_experiment.build_experiment_plan("dev_minimal", no_validation=True)

    @pytest.mark.parametrize("selection", ["dev", "dev_all", "dev_minimal"])
    def test_no_validation_argument_is_accepted_for_development_modes(
        self, monkeypatch, selection: str
    ) -> None:
        monkeypatch.setattr(
            sys, "argv", ["run_experiment.py", selection, "--no-validation"]
        )

        parsed = run_experiment.parse_arguments()

        assert parsed.scenario_id == selection
        assert parsed.no_validation is True

    def test_no_training_argument_is_accepted_for_every_selection(
        self, monkeypatch
    ) -> None:
        monkeypatch.setattr(sys, "argv", ["run_experiment.py", "all", "--no-training"])

        parsed = run_experiment.parse_arguments()

        assert parsed.no_training is True
        assert parsed.no_validation is False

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

    def test_execution_keeps_one_execution_of_every_scenario_and_band(self) -> None:
        plan = run_experiment.build_experiment_plan("all", execution=3)

        assert plan == [
            (scenario_id, 3, nominal_users)
            for scenario_id in REGULAR_SCENARIO_ORDER
            for nominal_users in LOAD_NOMINAL_LEVELS
        ]

    def test_execution_argument_is_accepted_for_every_selection(
        self, monkeypatch
    ) -> None:
        monkeypatch.setattr(
            sys, "argv", ["run_experiment.py", "all", "--execution", "8"]
        )

        assert run_experiment.parse_arguments().execution == 8

    @pytest.mark.parametrize(
        ("selection", "execution"), (("all", "9"), ("dev", "2"), ("dev_all", "8"))
    )
    def test_execution_argument_rejects_executions_outside_the_selection(
        self, monkeypatch, selection: str, execution: str
    ) -> None:
        monkeypatch.setattr(
            sys, "argv", ["run_experiment.py", selection, "--execution", execution]
        )

        with pytest.raises(SystemExit) as error:
            run_experiment.parse_arguments()

        assert error.value.code == 2

    def test_execution_argument_rejects_an_execution_that_leaves_the_plan_empty(
        self, monkeypatch
    ) -> None:
        monkeypatch.setattr(
            sys, "argv", ["run_experiment.py", "dev_minimal", "--execution", "1"]
        )

        with pytest.raises(SystemExit) as error:
            run_experiment.parse_arguments()

        assert error.value.code == 2

    def test_execution_argument_accepts_an_execution_that_keeps_a_run(
        self, monkeypatch
    ) -> None:
        monkeypatch.setattr(
            sys, "argv", ["run_experiment.py", "dev_minimal", "--execution", "3"]
        )

        assert run_experiment.parse_arguments().execution == 3

    def test_dev_selects_only_known_scenarios(self) -> None:
        for identifier in run_experiment.DEV_SCENARIO_IDS:
            assert run_experiment.scenario_id(identifier) == identifier

    @pytest.mark.parametrize(
        "value", ["all", "dev", "dev_all", "dev_minimal", "s_01", "s_36"]
    )
    def test_scenario_id_accepts_known_values(self, value: str) -> None:
        assert run_experiment.scenario_id(value) == value

    @pytest.mark.parametrize("value", ["s_00", "s_55", "r_01", "g_01", "e_01", "s_99"])
    def test_scenario_id_rejects_unknown_values(self, value: str) -> None:
        with pytest.raises(argparse.ArgumentTypeError):
            run_experiment.scenario_id(value)

    def test_all_selects_every_scenario_of_the_catalog(self) -> None:
        observed = run_experiment.selected_scenario_ids("all")

        assert observed == REGULAR_SCENARIO_ORDER
        assert len(observed) == 54
        assert set(observed) == {
            f"s_{index:02d}" for index in range(1, SCENARIO_COUNT + 1)
        }

    def test_banner_identifies_the_scenario_and_batch_progress(self, capsys) -> None:
        run_experiment.print_scenario_banner("s_11", 32, 40)

        banner = capsys.readouterr().out
        assert "DIGITAL TWIN" in banner
        assert "Scenario: s_11" in banner
        assert "Progress: 32/40" in banner

    def test_increments_the_experiment_id_in_a_text_file(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        monkeypatch.delenv(run_experiment.MACHINE_VARIABLE, raising=False)
        assert run_experiment.next_experiment_id(tmp_path) == "experiment_1_desktop"
        assert run_experiment.next_experiment_id(tmp_path) == "experiment_2_desktop"
        counter = tmp_path / run_experiment.EXPERIMENT_COUNTER_FILE
        assert counter.read_text(encoding="utf-8") == "2\n"

    def test_suffixes_the_experiment_id_with_the_provisioned_vm(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        monkeypatch.setenv(run_experiment.MACHINE_VARIABLE, "vm3")

        assert run_experiment.next_experiment_id(tmp_path) == "experiment_1_vm3"

    @pytest.mark.parametrize("machine", ["vm9", "vm0", "laptop", ""])
    def test_rejects_a_machine_outside_the_campaign_before_counting(
        self, tmp_path: Path, monkeypatch, machine: str
    ) -> None:
        monkeypatch.setenv(run_experiment.MACHINE_VARIABLE, machine)

        with pytest.raises(run_experiment.ExperimentError, match="vm1 to vm8"):
            run_experiment.next_experiment_id(tmp_path)
        assert not (tmp_path / run_experiment.EXPERIMENT_COUNTER_FILE).exists()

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
        monkeypatch.setattr(
            run_experiment.run_models, "run_and_report", lambda experiment_id: 0
        )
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

    def test_every_run_carries_the_executions_of_its_campaign(
        self, monkeypatch
    ) -> None:
        campaigns = set()
        monkeypatch.setattr(run_experiment, "parse_arguments", lambda: arguments("dev"))
        monkeypatch.setattr(run_experiment, "verify_seed", lambda root: None)
        monkeypatch.setattr(
            run_experiment, "next_experiment_id", lambda root: "experiment_1"
        )

        def execute(item):
            campaigns.add(item.campaign_executions)
            return Path("data/raw") / item.scenario_id

        monkeypatch.setattr(run_experiment, "execute_run", execute)
        monkeypatch.setattr(
            run_experiment.run_models, "run_and_report", lambda experiment_id: 0
        )

        assert run_experiment.main() == 0
        assert campaigns == {DEV_REGULAR_EXECUTION_NUMBERS}

    def test_a_single_execution_keeps_the_split_of_the_whole_campaign(
        self, monkeypatch
    ) -> None:
        runs = set()
        single = arguments("all")
        single.execution = 5
        monkeypatch.setattr(run_experiment, "parse_arguments", lambda: single)
        monkeypatch.setattr(run_experiment, "verify_seed", lambda root: None)
        monkeypatch.setattr(
            run_experiment, "next_experiment_id", lambda root: "experiment_1"
        )

        def execute(item):
            runs.add((item.execution_number, item.campaign_executions))
            return Path("data/raw") / item.scenario_id

        monkeypatch.setattr(run_experiment, "execute_run", execute)
        monkeypatch.setattr(
            run_experiment.run_models, "run_and_report", lambda experiment_id: 0
        )

        assert run_experiment.main() == 0
        assert runs == {(5, run_experiment.REGULAR_EXECUTION_NUMBERS)}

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
        monkeypatch.setattr(
            run_experiment.run_models, "run_and_report", lambda experiment_id: 0
        )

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

        monkeypatch.setattr(run_experiment, "parse_arguments", arguments)
        monkeypatch.setattr(run_experiment, "verify_seed", lambda root: None)
        monkeypatch.setattr(
            run_experiment, "next_experiment_id", lambda root: "experiment_1"
        )
        monkeypatch.setattr(
            run_experiment, "execute_run", lambda parsed: Path("data/raw")
        )
        monkeypatch.setattr(run_experiment.run_models, "run_and_report", train)

        assert run_experiment.main() == 0
        assert trained == ["experiment_1"]

    def test_does_not_train_when_training_was_declined(
        self, monkeypatch, capsys
    ) -> None:
        trained = []
        declined = arguments()
        declined.no_training = True

        monkeypatch.setattr(run_experiment, "parse_arguments", lambda: declined)
        monkeypatch.setattr(run_experiment, "verify_seed", lambda root: None)
        monkeypatch.setattr(
            run_experiment, "next_experiment_id", lambda root: "experiment_1"
        )
        monkeypatch.setattr(
            run_experiment, "execute_run", lambda parsed: Path("data/raw")
        )
        monkeypatch.setattr(
            run_experiment.run_models,
            "run_and_report",
            lambda experiment_id: trained.append(1),
        )

        assert run_experiment.main() == 0
        assert trained == []
        assert "--no-training" in capsys.readouterr().out

    def test_does_not_train_a_campaign_that_has_a_failed_execution(
        self, monkeypatch, capsys
    ) -> None:
        trained = []

        def execute(item: argparse.Namespace) -> Path:
            if item.scenario_id == "s_02":
                raise run_experiment.ExperimentError("expected failure")
            return Path("data/raw") / item.scenario_id

        monkeypatch.setattr(run_experiment, "parse_arguments", arguments)
        monkeypatch.setattr(run_experiment, "verify_seed", lambda root: None)
        monkeypatch.setattr(
            run_experiment, "next_experiment_id", lambda root: "experiment_1"
        )
        monkeypatch.setattr(run_experiment, "execute_run", execute)
        monkeypatch.setattr(http.time, "sleep", lambda seconds: None)
        monkeypatch.setattr(
            run_experiment.run_models,
            "run_and_report",
            lambda experiment_id: trained.append(1),
        )

        assert run_experiment.main() == 1
        assert trained == []
        assert "The models were not trained" in capsys.readouterr().out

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
