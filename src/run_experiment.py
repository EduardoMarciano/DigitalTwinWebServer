#!/usr/bin/env python3

"""Campaign entry point: validated input, planned runs and the resulting models."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from machineLearning import run_models
from machineLearning.dataset import regular_split
from orchestrator.orchestrator import ExperimentError, execute_run
from seed.generate_seed_sql import SeedError, verify_seed
from utils import paths
from utils.constants import (
    LOAD_DRAIN_SECONDS,
    LOAD_NOMINAL_LEVELS,
    LOAD_WARMUP_SECONDS,
    MACHINE_EXPERIMENT_ID_PATTERN,
    REGULAR_EXECUTION_NUMBERS,
    REGULAR_SCENARIO_ORDER,
)
from utils.functions import Utils

load_duration_seconds = Utils.load_duration_seconds


# Representative regular executions retained by the reduced development plan.
DEV_REGULAR_EXECUTION_NUMBERS = (1, 3, 6)

# Scenarios covered by the reduced development selection.
DEV_SCENARIO_IDS = ("s_01", "s_02", "s_28", "s_47", "s_48", "s_53", "s_54")

# Representative load-band nominals used by the reduced development selection.
DEV_LOAD_NOMINAL_LEVELS = (
    LOAD_NOMINAL_LEVELS[0],
    LOAD_NOMINAL_LEVELS[len(LOAD_NOMINAL_LEVELS) // 2],
    LOAD_NOMINAL_LEVELS[-1],
)

# Center configuration of the matrix, CPU 1, 768 MiB and two replicas, already in dev.
DEV_MINIMAL_SCENARIO_ID = "s_28"

# Central load band, the one dev keeps between the first and the last.
DEV_MINIMAL_LOAD_NOMINAL_LEVELS = (DEV_LOAD_NOMINAL_LEVELS[1],)

# Command-line selections accepted for scenario execution.
SCENARIO_SELECTION_MODES = ("all", "dev", "dev_all", "dev_minimal")

# Selections that use reduced execution numbers for regular scenarios.
REDUCED_EXECUTION_MODES = ("dev", "dev_all", "dev_minimal")

# File used as the monotonic experiment identifier counter.
EXPERIMENT_COUNTER_FILE = Path("data") / "raw" / "last_experiment_id.txt"

# Variable set by provisioning that names the VM, vm1 to vm8, suffixed to the experiment.
MACHINE_VARIABLE = "DIGITAL_TWIN_MACHINE"

# Machine suffix of an experiment collected where provisioning set no machine name.
DESKTOP_MACHINE = "desktop"

# Estimated per-run orchestration overhead included in plan-duration reporting.
RUN_OVERHEAD_SECONDS = 35

# ASCII art printed by the experiment orchestrator at startup.
DIGITAL_TWIN_BANNER = r"""
                         DIGITAL TWIN
  ____  _       _ _        _   _____          _
 |  _ \(_) __ _(_) |_ __ _| | |_   _|_      _(_)_ __
 | | | | |/ _` | | __/ _` | |   | | \ \ /\ / / | '_ \
 | |_| | | (_| | | || (_| | |   | |  \ V  V /| | | | |
 |____/|_|\__, |_|\__\__,_|_|   |_|   \_/\_/ |_|_| |_|
          |___/
""".strip("\n")


class ArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        """Report a command-line parsing error.

        :param message: Error message to display.
        """
        self.print_usage()
        print(f"{self.prog}: error: {message}")
        print("Example: run-experiment s_01")
        self.exit(2)


def scenario_id(value: str) -> str:
    """
    :param value: Value received from the caller.
    :return: str produced by the operation.
    """
    if value in SCENARIO_SELECTION_MODES:
        return value
    try:
        return Utils.scenario_id(value)
    except argparse.ArgumentTypeError:
        raise argparse.ArgumentTypeError(
            "must be all, dev, dev_all, dev_minimal, "
            "or a known scenario ID such as s_01"
        ) from None


def parse_arguments() -> argparse.Namespace:
    """
    :return: argparse.Namespace produced by the operation.
    """
    parser = ArgumentParser(
        description="Run a scenario and workload, then collect Prometheus data for the load interval."
    )
    parser.add_argument(
        "scenario_id",
        type=scenario_id,
        help=(
            "Scenario ID, such as s_01; use dev for "
            f"{', '.join(DEV_SCENARIO_IDS)}, dev_all for every scenario with "
            "the reduced execution plan; both development modes use only the "
            "first, median, and last load bands; dev_minimal collects "
            f"{DEV_MINIMAL_SCENARIO_ID} in the median band without validation "
            "runs; use all for every scenario."
        ),
    )
    parser.add_argument(
        "--no-validation",
        action="store_true",
        help=(
            "Skip validation-split regular runs in dev and dev_all modes; "
            "dev_minimal always skips them."
        ),
    )
    parser.add_argument(
        "--no-training",
        action="store_true",
        help="Collect the campaign without training the models at the end.",
    )
    parser.add_argument(
        "--execution",
        type=int,
        choices=REGULAR_EXECUTION_NUMBERS,
        help="Collect only this execution number of the selection.",
    )
    arguments = parser.parse_args()
    if arguments.no_validation and arguments.scenario_id not in REDUCED_EXECUTION_MODES:
        parser.error(
            "--no-validation is only supported with dev, dev_all and dev_minimal"
        )
    executions = campaign_executions(arguments.scenario_id)
    if arguments.execution is not None and arguments.execution not in executions:
        parser.error(
            f"--execution must be one of {executions} for {arguments.scenario_id}"
        )
    if not build_experiment_plan(
        arguments.scenario_id, arguments.no_validation, arguments.execution
    ):
        parser.error(
            f"--execution {arguments.execution} is a validation run for every "
            f"configuration of {arguments.scenario_id}, so the plan is empty"
        )
    return arguments


def plan_duration_seconds(plan: list[tuple[str, int, int]]) -> int:
    """Return the seconds the given runs are expected to take.

    :param plan: Runs as scenario, execution number and load band.
    :return: int produced by the operation.
    """
    return sum(
        load_duration_seconds(nominal_users)
        + LOAD_WARMUP_SECONDS
        + LOAD_DRAIN_SECONDS
        + RUN_OVERHEAD_SECONDS
        for _, _, nominal_users in plan
    )


def format_duration(seconds: int) -> str:
    """Return the seconds as hours and minutes.

    :param seconds: Seconds to format.
    :return: str produced by the operation.
    """
    hours, remainder = divmod(int(seconds), 3600)
    return f"{hours}h{remainder // 60:02d}m"


def print_scenario_banner(
    scenario_id: str,
    position: int,
    total: int,
    execution_number: int = 1,
    nominal_users: int = 0,
    elapsed_seconds: int = 0,
    total_seconds: int = 0,
) -> None:
    """
    :param scenario_id: Scenario identifier.
    :param position: Position used by the operation.
    :param total: Total used by the operation.
    :param execution_number: Execution number used by the operation.
    :param nominal_users: Load band collected by the run.
    :param elapsed_seconds: Seconds the runs already executed were expected to take.
    :param total_seconds: Seconds the whole plan is expected to take.
    """
    separator = "=" * 58
    print(
        f"\n{separator}\n"
        f"{DIGITAL_TWIN_BANNER}\n\n"
        f"Scenario: {scenario_id}\n"
        f"Execution: {execution_number}\n"
        f"Load band: {nominal_users}\n"
        f"Progress: {position}/{total}\n"
        f"Time: {format_duration(elapsed_seconds)}/{format_duration(total_seconds)}\n"
        f"{separator}",
        flush=True,
    )


def next_experiment_id(repository_dir: Path) -> str:
    """Return the next experiment id, suffixed with the machine that collects it.

    :param repository_dir: Repository dir used by the operation.
    :return: str produced by the operation.
    """
    machine = os.environ.get(MACHINE_VARIABLE, DESKTOP_MACHINE)
    if MACHINE_EXPERIMENT_ID_PATTERN.fullmatch(f"experiment_1_{machine}") is None:
        raise ExperimentError(
            f"{MACHINE_VARIABLE} must be vm1 to vm8 when set, got {machine!r}"
        )
    counter_path = repository_dir / EXPERIMENT_COUNTER_FILE
    counter_path.parent.mkdir(parents=True, exist_ok=True)
    last_id = 0
    if counter_path.exists():
        value = counter_path.read_text(encoding="utf-8").strip()
        if not value.isdigit():
            raise ExperimentError(
                f"Invalid experiment counter in {counter_path}: {value!r}"
            )
        last_id = int(value)
    next_id = last_id + 1
    counter_path.write_text(f"{next_id}\n", encoding="utf-8")
    return f"experiment_{next_id}_{machine}"


def build_experiment_plan(
    selection: str, no_validation: bool = False, execution: int | None = None
) -> list[tuple[str, int, int]]:
    """Expand the selection into one run per scenario, execution and load band.

    :param selection: Selection used by the operation.
    :param no_validation: Whether development modes omit validation runs.
    :param execution: Single execution number to collect, or None for all of them.
    :return: list[tuple[str, int, int]] produced by the operation.
    """
    scenario_ids = selected_scenario_ids(selection)
    executions = campaign_executions(selection)
    planned_executions = executions if execution is None else (execution,)
    skip_validation = no_validation or selection == "dev_minimal"
    if selection == "dev_minimal":
        nominal_levels = DEV_MINIMAL_LOAD_NOMINAL_LEVELS
    elif selection in REDUCED_EXECUTION_MODES:
        nominal_levels = DEV_LOAD_NOMINAL_LEVELS
    else:
        nominal_levels = LOAD_NOMINAL_LEVELS
    return [
        (scenario_id, execution_number, nominal_users)
        for scenario_id in scenario_ids
        for execution_number in planned_executions
        if not skip_validation
        or regular_split(scenario_id, execution_number, executions) != "validation"
        for nominal_users in nominal_levels
    ]


def campaign_executions(selection: str) -> tuple[int, ...]:
    """Return the execution numbers the selection collects for every configuration.

    :param selection: Selection used by the operation.
    :return: tuple[int, ...] produced by the operation.
    """
    if selection in REDUCED_EXECUTION_MODES:
        return DEV_REGULAR_EXECUTION_NUMBERS
    return REGULAR_EXECUTION_NUMBERS


def selected_scenario_ids(selection: str) -> tuple[str, ...]:
    """
    :param selection: Selection used by the operation.
    :return: tuple[str, ...] produced by the operation.
    """
    if selection in ("all", "dev_all"):
        return REGULAR_SCENARIO_ORDER
    if selection == "dev":
        return DEV_SCENARIO_IDS
    if selection == "dev_minimal":
        return (DEV_MINIMAL_SCENARIO_ID,)
    return (selection,)


def main() -> int:
    """Run the command-line entry point.

    :return: int produced by the operation.
    """
    arguments = parse_arguments()
    try:
        verify_seed(paths.repository_root())
    except SeedError as error:
        print(f"Experiment failed: {error}", file=sys.stderr)
        return 1
    experiment_plan = build_experiment_plan(
        arguments.scenario_id, arguments.no_validation, arguments.execution
    )
    total_seconds = plan_duration_seconds(experiment_plan)
    elapsed_seconds = 0
    output_dirs = []
    failures = []
    try:
        experiment_id = next_experiment_id(paths.repository_root())
        for position, (scenario_id, execution_number, nominal_users) in enumerate(
            experiment_plan, start=1
        ):
            print_scenario_banner(
                scenario_id,
                position,
                len(experiment_plan),
                execution_number,
                nominal_users,
                elapsed_seconds,
                total_seconds,
            )
            elapsed_seconds += (
                load_duration_seconds(nominal_users)
                + LOAD_WARMUP_SECONDS
                + LOAD_DRAIN_SECONDS
                + RUN_OVERHEAD_SECONDS
            )
            scenario_arguments = argparse.Namespace(**vars(arguments))
            scenario_arguments.experiment_id = experiment_id
            scenario_arguments.scenario_id = scenario_id
            scenario_arguments.execution_number = execution_number
            scenario_arguments.campaign_executions = campaign_executions(
                arguments.scenario_id
            )
            scenario_arguments.nominal_users = nominal_users
            try:
                output_dirs.append(execute_run(scenario_arguments))
            except (ExperimentError, OSError, ValueError) as error:
                if len(experiment_plan) == 1:
                    raise
                failures.append(
                    (scenario_id, execution_number, nominal_users, str(error))
                )
                print(
                    f"Experiment {scenario_id} execution {execution_number} "
                    f"band {nominal_users} failed: {error}",
                )
                print("Environment destroyed.", flush=True)

    except Exception as error:
        print(f"Experiment failed: {error}")
        return 1

    if failures:
        print(
            f"Batch completed with {len(output_dirs)} successful and "
            f"{len(failures)} failed executions for {experiment_id}. "
            "Raw data: data/raw/",
        )
        for scenario_id, execution_number, nominal_users, reason in failures:
            print(
                f"- {scenario_id} execution {execution_number} "
                f"band {nominal_users}: {reason}",
            )
        print(
            "The models were not trained: a partial campaign would produce a "
            f"dataset that looks complete. Rerun the failed executions, or train "
            f"{experiment_id} explicitly with run-models.",
        )
        return 1

    if len(output_dirs) == 1:
        print(f"Experiment completed. Raw data: {output_dirs[0]}")
    else:
        print(
            f"All {len(output_dirs)} executions for {experiment_id} completed. "
            "Raw data: data/raw/"
        )
    if arguments.no_training:
        print(
            f"The models were not trained because --no-training was requested. "
            f"Train {experiment_id} with run-models when the data is reviewed.",
        )
        return 0
    return run_models.run_and_report(experiment_id)


if __name__ == "__main__":
    raise SystemExit(main())
