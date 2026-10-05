#!/usr/bin/env python3

from __future__ import annotations

import argparse
import math
import signal
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import yaml

from utils import paths
from utils.constants import (
    CACHE_BASE_ENTRIES_BY_MEMORY_LIMIT_BYTES,
    CACHE_REGION_ENTRY_MULTIPLIERS,
    CACHE_UPDATE_TIMESTAMPS_ENTRIES,
    INITIAL_AUTHOR_COUNT,
    SCENARIO_FILE_STEM,
    SCENARIO_ID_PATTERN,
)
from utils.functions import Utils

format_cpu_limit = Utils.format_number

DEFAULT_RUN_DIRECTORY_NAME = "digital-twin-run"
REQUEST_LOG_DIRECTORY_NAME = "nginx"
APPLICATION_LOG_DIRECTORY_NAME = "application"
PROMETHEUS_LOG_DIRECTORY_NAME = "prometheus"
CADVISOR_LOG_DIRECTORY_NAME = "cadvisor"


class ScenarioError(ValueError):
    pass


class ArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        """Report a command-line parsing error.

        :param message: Error message to display.
        """
        self.print_usage(sys.stderr)
        print(f"{self.prog}: error: {message}", file=sys.stderr)
        print("Example: run-scenario s_03", file=sys.stderr)
        self.exit(2)


def parse_arguments() -> argparse.Namespace:
    """
    :return: argparse.Namespace produced by the operation.
    """
    parser = ArgumentParser(
        description="Start the web server using a versioned experimental scenario."
    )
    parser.add_argument(
        "scenario_id", type=Utils.scenario_id, help="Scenario ID, such as s_03."
    )
    parser.add_argument(
        "--run-directory",
        type=Path,
        help="Run directory receiving the Nginx and container logs.",
    )
    return parser.parse_args()


def resolve_scenario_file(repository_dir: Path, scenario_id: str) -> Path:
    """
    :param repository_dir: Repository dir used by the operation.
    :param scenario_id: Scenario identifier.
    :return: Path produced by the operation.
    """
    match = SCENARIO_ID_PATTERN.fullmatch(scenario_id)
    if match is None:
        raise ScenarioError(
            f"Invalid scenario ID: {scenario_id}. Expected format: s_03."
        )

    scenario_file = (
        paths.scenarios_dir(root=repository_dir)
        / f"{SCENARIO_FILE_STEM}_{match.group('number')}.yaml"
    )
    if not scenario_file.is_file():
        raise ScenarioError(f"Scenario not found: {scenario_file}")
    return scenario_file


def require_mapping(value: Any, field: str) -> dict[str, Any]:
    """
    :param value: Value received from the caller.
    :param field: Field used by the operation.
    :return: dict[str, Any] produced by the operation.
    """
    if not isinstance(value, dict):
        raise ScenarioError(f"Invalid scenario: {field} must be a mapping.")
    return value


def load_scenario(
    scenario_file: Path, requested_scenario_id: str
) -> tuple[float, int, int, bool]:
    """
    :param scenario_file: Scenario file used by the operation.
    :param requested_scenario_id: Identifier of the requested scenario.
    :return: tuple[float, int, int, bool] produced by the operation.
    """
    try:
        document = yaml.safe_load(scenario_file.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        raise ScenarioError(
            f"Unable to read scenario {scenario_file}: {error}"
        ) from error

    root = require_mapping(document, "document")
    scenario = require_mapping(root.get("scenario"), "scenario")
    resources = require_mapping(root.get("resources"), "resources")
    deployment = require_mapping(root.get("deployment"), "deployment")

    scenario_id = scenario.get("id")
    cpu_limit = resources.get("cpu_limit_cores")
    memory_limit = resources.get("memory_limit_bytes")
    replicas = deployment.get("replicas")

    if scenario_id != requested_scenario_id:
        raise ScenarioError(
            f"Invalid scenario: expected id {requested_scenario_id}, found {scenario_id!r}."
        )
    if (
        isinstance(cpu_limit, bool)
        or not isinstance(cpu_limit, (int, float))
        or not math.isfinite(cpu_limit)
        or cpu_limit <= 0
    ):
        raise ScenarioError(
            "Invalid scenario: cpu_limit_cores must be a number greater than zero."
        )
    if (
        isinstance(memory_limit, bool)
        or not isinstance(memory_limit, int)
        or memory_limit <= 0
    ):
        raise ScenarioError(
            "Invalid scenario: memory_limit_bytes must be a positive integer."
        )
    if isinstance(replicas, bool) or not isinstance(replicas, int) or replicas <= 0:
        raise ScenarioError(
            "Invalid scenario: deployment.replicas must be a positive integer."
        )

    application = require_mapping(root.get("application"), "application")
    cache = require_mapping(application.get("cache"), "application.cache")
    cache_enabled = cache.get("enabled")
    if not isinstance(cache_enabled, bool):
        raise ScenarioError(
            "Invalid scenario: application.cache.enabled must be a boolean."
        )

    return float(cpu_limit), memory_limit, replicas, cache_enabled


def format_memory_limit(memory_limit: int) -> str:
    """
    :param memory_limit: Memory limit in bytes.
    :return: str produced by the operation.
    """
    bytes_per_mb = 1024 * 1024
    bytes_per_gb = 1024 * bytes_per_mb
    if memory_limit >= bytes_per_gb:
        readable_value = format(memory_limit / bytes_per_gb, "g")
        readable_unit = "GB"
    else:
        readable_value = format(memory_limit / bytes_per_mb, "g")
        readable_unit = "MB"
    return f"{readable_value} {readable_unit} ({memory_limit} bytes)"


def cache_entries_for_memory(memory_limit: int) -> dict[str, int]:
    """Return the entry capacity of every cache region for a memory limit.

    :param memory_limit: Memory limit in bytes.
    :return: dict[str, int] produced by the operation.
    """
    try:
        base_entries = CACHE_BASE_ENTRIES_BY_MEMORY_LIMIT_BYTES[memory_limit]
    except KeyError as error:
        supported_limits = ", ".join(
            str(limit) for limit in CACHE_BASE_ENTRIES_BY_MEMORY_LIMIT_BYTES
        )
        raise ScenarioError(
            "Unsupported memory_limit_bytes for cache sizing: "
            f"{memory_limit}. Expected one of: {supported_limits}."
        ) from error

    entries = {
        "default-update-timestamps-region": CACHE_UPDATE_TIMESTAMPS_ENTRIES,
    }
    entries.update(
        {
            region: base_entries * multiplier
            for region, multiplier in CACHE_REGION_ENTRY_MULTIPLIERS.items()
        }
    )
    entries["author"] = max(entries["author"], INITIAL_AUTHOR_COUNT)
    return entries


def cache_environment_variable(region: str) -> str:
    """Return the Compose environment variable used by a cache region.

    :param region: Cache region name.
    :return: str produced by the operation.
    """
    normalized_region = region.upper().replace("-", "_")
    return f"SCENARIO_CACHE_{normalized_region}_ENTRIES"


def store_container_logs(
    compose_prefix: list[str], destination: Path, services: tuple[str, ...] = ()
) -> None:
    """Store the container logs, which teardown would otherwise discard.

    Docker already wrote them through its logging driver, so reading them back
    costs nothing while the workload is running.

    :param compose_prefix: Compose command prefix identifying the project.
    :param destination: File receiving the collected logs.
    :param services: Optional Compose services whose logs should be selected.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    completed = subprocess.run(
        [*compose_prefix, "logs", "--no-color", "--timestamps", *services],
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        print(
            f"Unable to store the container logs: {completed.stderr.strip()}",
            flush=True,
        )
        return
    destination.write_text(completed.stdout, encoding="utf-8")
    print(f"Container logs stored in {destination}.", flush=True)


def prepare_run_log_directories(run_directory: Path | None) -> dict[str, Path]:
    """Create the log directories of a run, falling back to a temporary one.

    :param run_directory: Run directory, or None when invoked outside a run.
    :return: dict produced by the operation, keyed by log directory name.
    """
    if run_directory is None:
        run_directory = Path(tempfile.gettempdir()) / DEFAULT_RUN_DIRECTORY_NAME
    run_directory = run_directory.resolve()
    directories = {
        name: run_directory / name
        for name in (
            REQUEST_LOG_DIRECTORY_NAME,
            APPLICATION_LOG_DIRECTORY_NAME,
            PROMETHEUS_LOG_DIRECTORY_NAME,
            CADVISOR_LOG_DIRECTORY_NAME,
        )
    }
    for directory in directories.values():
        directory.mkdir(parents=True, exist_ok=True)
    return directories


def run_scenario(scenario_id: str, run_directory: Path | None = None) -> None:
    """
    :param scenario_id: Scenario identifier.
    :param run_directory: Run directory receiving the Nginx and container logs.
    """
    web_server_dir = paths.web_server_dir()
    repository_dir = paths.repository_root()
    scenario_file = resolve_scenario_file(repository_dir, scenario_id)
    cpu_limit, memory_limit, replicas, cache_enabled = load_scenario(
        scenario_file, scenario_id
    )
    cpu_limit_text = format_cpu_limit(cpu_limit)
    memory_limit_text = format_memory_limit(memory_limit)
    cache_entries = cache_entries_for_memory(memory_limit)

    log_directories = prepare_run_log_directories(run_directory)

    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", prefix="scenario-", suffix=".env"
    ) as env_file:
        env_file.write(f"SCENARIO_FILE={scenario_file}\n")
        env_file.write(f"SCENARIO_CPU_LIMIT_CORES={cpu_limit_text}\n")
        env_file.write(f"SCENARIO_MEMORY_LIMIT_BYTES={memory_limit}\n")
        env_file.write(
            "SCENARIO_REQUEST_LOG_DIRECTORY="
            f"{log_directories[REQUEST_LOG_DIRECTORY_NAME]}\n"
        )
        for region in cache_entries:
            environment_variable = cache_environment_variable(region)
            env_file.write(f"{environment_variable}={cache_entries[region]}\n")
        env_file.flush()

        print(
            f"Starting {scenario_id}: CPU={cpu_limit_text} cores, "
            f"memory={memory_limit_text}, replicas={replicas}, "
            f"cache={'on' if cache_enabled else 'off'}, "
            f"Nginx request logs={log_directories[REQUEST_LOG_DIRECTORY_NAME]}.",
            flush=True,
        )
        compose_prefix = [
            "docker",
            "compose",
            "--project-directory",
            str(web_server_dir),
            "--file",
            str(web_server_dir / "docker-compose.yml"),
            "--env-file",
            str(web_server_dir / ".env"),
            "--env-file",
            env_file.name,
        ]
        destroy_command = [
            *compose_prefix,
            "down",
            "--volumes",
            "--remove-orphans",
        ]
        print("Removing any environment left by an earlier execution.", flush=True)
        subprocess.run(destroy_command, check=True)
        compose_process = subprocess.Popen(
            [
                *compose_prefix,
                "up",
                "--build",
                "--scale",
                f"web-server={replicas}",
            ]
        )
        previous_sigint_handler = signal.signal(signal.SIGINT, signal.SIG_IGN)
        try:
            return_code = compose_process.wait()
        finally:
            signal.signal(signal.SIGINT, previous_sigint_handler)
            store_container_logs(
                compose_prefix,
                log_directories[APPLICATION_LOG_DIRECTORY_NAME] / "containers.log",
            )
            store_container_logs(
                compose_prefix,
                log_directories[PROMETHEUS_LOG_DIRECTORY_NAME] / "terminal.log",
                ("prometheus",),
            )
            store_container_logs(
                compose_prefix,
                log_directories[CADVISOR_LOG_DIRECTORY_NAME] / "terminal.log",
                ("cadvisor",),
            )
            print(
                f"Destroying the isolated environment for {scenario_id}.",
                flush=True,
            )
            subprocess.run(destroy_command, check=True)

        if return_code not in (0, 130):
            raise subprocess.CalledProcessError(return_code, compose_process.args)


def main() -> int:
    """Run the command-line entry point.

    :return: int produced by the operation.
    """
    arguments = parse_arguments()
    try:
        run_scenario(arguments.scenario_id, arguments.run_directory)
    except ScenarioError as error:
        print(error, file=sys.stderr)
        return 1
    except FileNotFoundError as error:
        print(f"Required executable not found: {error.filename}", file=sys.stderr)
        return 1
    except subprocess.CalledProcessError as error:
        return error.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
