#!/usr/bin/env python3

from __future__ import annotations

import argparse
import math
import re
import subprocess
import sys
from pathlib import Path

DURATION_PATTERN = re.compile(r"^[1-9][0-9]*[smh]$")


class ArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        self.print_usage(sys.stderr)
        print(f"{self.prog}: error: {message}", file=sys.stderr)
        print(f"Example3: python {self.prog} 10 2 5m 1", file=sys.stderr)
        self.exit(2)


def positive_float(value: str) -> float:
    try:
        parsed_value = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "must be a number greater than zero"
        ) from error
    if not math.isfinite(parsed_value) or parsed_value <= 0:
        raise argparse.ArgumentTypeError("must be a number greater than zero")
    return parsed_value


def positive_integer(value: str) -> int:
    if not value.isdigit() or value.startswith("0"):
        raise argparse.ArgumentTypeError("must be a positive integer")
    return int(value)


def duration(value: str) -> str:
    if DURATION_PATTERN.fullmatch(value) is None:
        raise argparse.ArgumentTypeError(
            "must be a positive value followed by s, m, or h"
        )
    return value


def parse_arguments() -> argparse.Namespace:
    parser = ArgumentParser(description="Run the Locust workload in headless mode.")
    parser.add_argument(
        "users", type=positive_integer, help="Number of concurrent users."
    )
    parser.add_argument(
        "spawn_rate", type=positive_float, help="Users spawned per second."
    )
    parser.add_argument(
        "duration", type=duration, help="Run time with an s, m, or h suffix."
    )
    parser.add_argument(
        "request_period_seconds",
        type=positive_float,
        help="Target period between request starts for each user.",
    )
    parser.add_argument(
        "--warmup-seconds",
        type=positive_float,
        help="Reset Locust statistics after this warm-up interval.",
    )
    return parser.parse_args()


def format_number(value: float) -> str:
    return str(int(value)) if value.is_integer() else str(value)


def run_load_test(arguments: argparse.Namespace) -> None:
    load_generator_dir = Path(__file__).resolve().parent
    spawn_rate = format_number(arguments.spawn_rate)
    request_period = format_number(arguments.request_period_seconds)

    print(
        f"Starting load test: users={arguments.users}, spawn_rate={spawn_rate}/s, "
        f"duration={arguments.duration}, request_period={request_period}s.",
        flush=True,
    )
    command = [
        "docker",
        "compose",
        "--project-directory",
        str(load_generator_dir),
        "run",
        "--rm",
        "locust",
        "-f",
        "/mnt/locust/locustfile.py",
        "--host",
        "http://nginx:80",
        "--headless",
        "--users",
        str(arguments.users),
        "--spawn-rate",
        spawn_rate,
        "--run-time",
        arguments.duration,
        "--exit-code-on-error",
        "0",
        "--processes",
        "2",
        "--request-period-seconds",
        request_period,
    ]
    if arguments.warmup_seconds is not None:
        command.extend(["--warmup-seconds", format_number(arguments.warmup_seconds)])
    subprocess.run(command, check=True)


def main() -> int:
    arguments = parse_arguments()
    try:
        run_load_test(arguments)
    except FileNotFoundError as error:
        print(f"Required executable not found: {error.filename}", file=sys.stderr)
        return 1
    except subprocess.CalledProcessError as error:
        return error.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
