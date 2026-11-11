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
    LOAD_NOMINAL_LEVELS,
    LOAD_WARMUP_SECONDS,
    REGULAR_EXECUTION_NUMBERS,
)
from utils.functions import Utils

# Directory the run event file is mounted at inside the Locust container.
CONTAINER_EVENT_LOG_DIRECTORY = "/mnt/locust/events"

load_duration_seconds = Utils.load_duration_seconds
format_number = Utils.format_number
locust_spawn_rate = Utils.locust_spawn_rate
load_population = Utils.load_population
locust_population = Utils.locust_population


class ArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        """Report a command-line parsing error.

        :param message: Error message to display.
        """
        self.print_usage(sys.stderr)
        print(f"{self.prog}: error: {message}", file=sys.stderr)
        print(
            "Example: run-workload --nominal-users 563 --execution-number 1",
            file=sys.stderr,
        )
        self.exit(2)


def parse_arguments() -> argparse.Namespace:
    """
    :return: argparse.Namespace produced by the operation.
    """
    parser = ArgumentParser(description="Run the Locust workload in headless mode.")
    parser.add_argument(
        "--nominal-users",
        type=int,
        choices=LOAD_NOMINAL_LEVELS,
        required=True,
        help="Load band the AR(1) process oscillates around.",
    )
    parser.add_argument(
        "--execution-number",
        type=int,
        choices=REGULAR_EXECUTION_NUMBERS,
        required=True,
        help="Execution number selecting the frozen trajectory.",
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


def remove_stale_container() -> None:
    """Remove a generator an earlier run left behind, which holds the fixed name."""
    subprocess.run(
        ["docker", "rm", "--force", LOAD_GENERATOR_CONTAINER_NAME],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )


def run_workload(arguments: argparse.Namespace) -> None:
    """
    :param arguments: Parsed command-line arguments.
    """
    load_generator_dir = paths.load_generator_dir()
    population = load_population(arguments.nominal_users)
    created = locust_population(arguments.nominal_users)
    spawn_rate = format_number(locust_spawn_rate(created))
    measured_seconds = load_duration_seconds(arguments.nominal_users)
    total_duration = (
        format_number(
            float(measured_seconds + LOAD_WARMUP_SECONDS + LOAD_DRAIN_SECONDS)
        )
        + "s"
    )

    print(
        f"Starting load test: nominal={arguments.nominal_users}, "
        f"population={population}, "
        f"created={created}, "
        f"spawn_rate={spawn_rate}/s, "
        f"measured_duration={measured_seconds}s, "
        f"warmup={format_number(float(LOAD_WARMUP_SECONDS))}s, "
        f"drain={LOAD_DRAIN_SECONDS}s, "
        f"total_duration={total_duration}.",
        flush=True,
    )
    remove_stale_container()
    command = [
        "docker",
        "compose",
        "--project-directory",
        str(load_generator_dir),
        "run",
        "--name",
        LOAD_GENERATOR_CONTAINER_NAME,
        # Run as the host user so the generator can write the mounted event file.
        "--user",
        f"{os.getuid()}:{os.getgid()}",
    ]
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
            str(created),
            "--spawn-rate",
            spawn_rate,
            "--run-time",
            total_duration,
            "--exit-code-on-error",
            "0",
            "--processes",
            str(LOAD_GENERATOR_PROCESS_COUNT),
            "--nominal-users",
            str(arguments.nominal_users),
            "--execution-number",
            str(arguments.execution_number),
        ]
    )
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
