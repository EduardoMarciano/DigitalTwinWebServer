#!/usr/bin/env python3

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils.functions import Utils

positive_float = Utils.positive_float
positive_integer = Utils.positive_integer
duration = Utils.duration
format_number = Utils.format_number


class ArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        self.print_usage(sys.stderr)
        print(f"{self.prog}: error: {message}", file=sys.stderr)
        print(f"Example3: python {self.prog} 10 2 5m 1", file=sys.stderr)
        self.exit(2)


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
