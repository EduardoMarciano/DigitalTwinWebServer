#!/usr/bin/env python3

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from utils import paths
from utils.constants import (
    EVENT_LOG_VARIABLE,
    LOAD_DRAIN_SECONDS,
    LOAD_GENERATOR_CONTAINER_NAME,
    LOAD_GENERATOR_PROCESS_COUNT,
    LOAD_HOLD_SECONDS,
    LOAD_REQUEST_PERIOD_SECONDS,
    LOAD_WARMUP_SECONDS,
)
from utils.functions import Utils

# Directory the run event file is mounted at inside the Locust container.
CONTAINER_EVENT_LOG_DIRECTORY = "/mnt/locust/events"

positive_float = Utils.positive_float
positive_integer = Utils.positive_integer
duration = Utils.duration
duration_seconds = Utils.duration_seconds
format_number = Utils.format_number
locust_spawn_rate = Utils.locust_spawn_rate
load_population = Utils.load_population


class ArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        """Report a command-line parsing error.

        :param message: Error message to display.
        """
        self.print_usage(sys.stderr)
        print(f"{self.prog}: error: {message}", file=sys.stderr)
        print(f"Example: python {self.prog} 5m", file=sys.stderr)
        self.exit(2)


def parse_arguments() -> argparse.Namespace:
    """
    :return: argparse.Namespace produced by the operation.
    """
    parser = ArgumentParser(description="Run the Locust workload in headless mode.")
    parser.add_argument(
        "duration", type=duration, help="Run time with an s, m, or h suffix."
    )
    parser.add_argument(
        "--nominal-users",
        type=positive_integer,
        required=True,
        help="Load band the AR(1) process oscillates around.",
    )
    parser.add_argument(
        "--scenario-id",
        required=True,
        help="Scenario the run belongs to, selecting the frozen trajectory.",
    )
    parser.add_argument(
        "--execution-number",
        type=positive_integer,
        required=True,
        help="Execution number selecting the frozen trajectory.",
    )
    parser.add_argument(
        "--load-hold-seconds",
        type=positive_integer,
        default=LOAD_HOLD_SECONDS,
        help="Seconds each user level is held before the next draw.",
    )
    parser.add_argument(
        "--warmup-seconds",
        type=positive_float,
        default=LOAD_WARMUP_SECONDS,
        help="Reset Locust statistics after this warm-up interval.",
    )
    parser.add_argument(
        "--preserve-container",
        action="store_true",
        help="Keep the Locust container so its Docker log can be collected.",
    )
    return parser.parse_args()


def event_log_mount() -> list[str]:
    """Mount the event file into the container when one was asked for.

    The host path arrives in the environment, which is also how the locustfile
    learns where to write: without it the events are only printed.

    :return: list[str] produced by the operation.
    """
    destination = os.environ.get(EVENT_LOG_VARIABLE)
    if not destination:
        return []
    host_path = Path(destination).resolve()
    host_path.parent.mkdir(parents=True, exist_ok=True)
    return [
        "-v",
        f"{host_path.parent}:{CONTAINER_EVENT_LOG_DIRECTORY}:rw",
        "-e",
        f"{EVENT_LOG_VARIABLE}={CONTAINER_EVENT_LOG_DIRECTORY}/{host_path.name}",
    ]


def run_workload(arguments: argparse.Namespace) -> None:
    """
    :param arguments: Parsed command-line arguments.
    """
    load_generator_dir = paths.load_generator_dir()
    population = load_population(arguments.nominal_users)
    spawn_rate = format_number(locust_spawn_rate(population))
    request_period = format_number(LOAD_REQUEST_PERIOD_SECONDS)
    total_duration = (
        format_number(
            float(
                duration_seconds(arguments.duration)
                + arguments.warmup_seconds
                + LOAD_DRAIN_SECONDS
            )
        )
        + "s"
    )

    print(
        f"Starting load test: nominal={arguments.nominal_users}, "
        f"population={population}, "
        f"spawn_rate={spawn_rate}/s, "
        f"measured_duration={arguments.duration}, "
        f"warmup={format_number(float(arguments.warmup_seconds))}s, "
        f"drain={LOAD_DRAIN_SECONDS}s, "
        f"total_duration={total_duration}, request_period={request_period}s.",
        flush=True,
    )
    command = [
        "docker",
        "compose",
        "--project-directory",
        str(load_generator_dir),
        "run",
    ]
    if arguments.preserve_container:
        command.extend(["--name", LOAD_GENERATOR_CONTAINER_NAME])
    else:
        command.append("--rm")
    command.extend(event_log_mount())
    command.extend(
        [
            "locust",
            "-f",
            "/mnt/locust/src/loadGenerator/locustfile.py",
            "--host",
            "http://nginx:80",
            "--headless",
            "--users",
            str(population),
            "--spawn-rate",
            spawn_rate,
            "--run-time",
            total_duration,
            "--exit-code-on-error",
            "0",
            "--processes",
            str(LOAD_GENERATOR_PROCESS_COUNT),
            "--request-period-seconds",
            request_period,
            "--nominal-users",
            str(arguments.nominal_users),
            "--scenario-id",
            arguments.scenario_id,
            "--execution-number",
            str(arguments.execution_number),
            "--load-hold-seconds",
            str(arguments.load_hold_seconds),
        ]
    )
    if arguments.warmup_seconds is not None:
        command.extend(["--warmup-seconds", format_number(arguments.warmup_seconds)])
    subprocess.run(command, check=True)


def main() -> int:
    """Run the command-line entry point.

    :return: int produced by the operation.
    """
    arguments = parse_arguments()
    try:
        run_workload(arguments)
    except FileNotFoundError as error:
        print(f"Required executable not found: {error.filename}", file=sys.stderr)
        return 1
    except subprocess.CalledProcessError as error:
        return error.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
