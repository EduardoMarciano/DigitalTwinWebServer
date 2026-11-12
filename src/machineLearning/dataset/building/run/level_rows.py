"""One raw run turned into one dataset row per measured level."""

from __future__ import annotations

import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from machineLearning.configuration import MEASUREMENT_WINDOW_SECONDS, REGULAR_SPLITS
from machineLearning.dataset.building.run.documents import (
    read_json,
    read_scenario,
    required_mapping,
)
from machineLearning.dataset.building.run.measured_levels import measured_interval
from machineLearning.dataset.building.sources.prometheus_series import (
    CPU_FILE,
    MEMORY_FILE,
    mean_cpu_rates,
    mean_memory_usage,
    metric_series,
)
from machineLearning.dataset.building.sources.request_log import (
    REQUEST_LOG,
    aggregate_responses,
    completions_by_measurement_window,
)
from machineLearning.dataset.building.sources.windows import (
    average,
    group_by_measurement_window,
)
from machineLearning.dataset.dataset_error import DatasetError
from utils.constants import MACHINE_EXPERIMENT_ID_SYNTAX
from utils.functions import Utils

# Accepted directory syntax for one scenario, execution, and load-band run.
RUN_DIRECTORY_PATTERN = re.compile(
    rf"^(?P<experiment_id>{MACHINE_EXPERIMENT_ID_SYNTAX})_"
    r"(?P<scenario>s_[0-9]{2})_exec(?P<execution>[1-9][0-9]*)"
    r"_band(?P<band>[1-9][0-9]*)$"
)


# Scenario implementation name for Hibernate's second-level cache.
HIBERNATE_SECOND_LEVEL_CACHE = "hibernate_second_level_cache"


# Scenario implementation name when caching is disabled.
NO_CACHE = "none"


def iso_timestamp(timestamp: float) -> str:
    """
    :param timestamp: Timestamp used by the operation.
    :return: str produced by the operation.
    """
    return Utils.utc_timestamp(datetime.fromtimestamp(timestamp, timezone.utc))


def run_identity(
    run_directory: Path,
    metadata: dict[str, Any],
    scenario: dict[str, Any],
    load: dict[str, Any],
) -> dict[str, Any]:
    """Return the identifier columns, once the directory, metadata and YAML agree.

    :param run_directory: Directory containing the run.
    :param metadata: Run metadata.
    :param scenario: The scenario mapping of the run YAML.
    :param load: Load metadata recorded by the experiment orchestrator.
    :return: dict[str, Any] produced by the operation.
    """
    directory_match = RUN_DIRECTORY_PATTERN.fullmatch(run_directory.name)
    if directory_match is None:
        raise DatasetError(f"Invalid run directory name: {run_directory.name}")
    scenario_id = directory_match.group("scenario")
    experiment_id = directory_match.group("experiment_id")
    execution_number = int(directory_match.group("execution"))
    if metadata.get("experiment_id") != experiment_id:
        raise DatasetError(
            "experiment_id is inconsistent between directory and metadata"
        )
    if metadata.get("run_id") != run_directory.name:
        raise DatasetError("run_id does not match the run directory")
    if metadata.get("scenario_id") != scenario_id or scenario.get("id") != scenario_id:
        raise DatasetError(
            "scenario_id is inconsistent between directory, metadata, and YAML"
        )
    if metadata.get("execution_number") != execution_number:
        raise DatasetError(
            "execution_number is inconsistent between directory and metadata"
        )
    nominal_users = int(directory_match.group("band"))
    if load.get("nominal_users") != nominal_users:
        raise DatasetError(
            "nominal_users is inconsistent between directory and metadata"
        )
    recorded_regular_split = metadata.get("regular_split")
    if recorded_regular_split not in REGULAR_SPLITS:
        raise DatasetError(
            "regular_split must be recorded as train, validation, or test"
        )
    return {
        "run_id": run_directory.name,
        "scenario_id": scenario_id,
        "execution_number": execution_number,
        "_regular_split": recorded_regular_split,
        "nominal_users": nominal_users,
    }


def scenario_factors(
    resources: dict[str, Any], deployment: dict[str, Any], cache: dict[str, Any]
) -> dict[str, Any]:
    """Return the configuration columns of X, once the scenario YAML is coherent.

    :param resources: The resources mapping of the run YAML.
    :param deployment: The deployment mapping of the run YAML.
    :param cache: The application.cache mapping of the run YAML.
    :return: dict[str, Any] produced by the operation.
    """
    cpu_limit_value = resources.get("cpu_limit_cores")
    if isinstance(cpu_limit_value, bool):
        raise DatasetError("cpu_limit_cores must be greater than zero")
    cpu_limit = float(cpu_limit_value)
    if not math.isfinite(cpu_limit) or cpu_limit <= 0:
        raise DatasetError("cpu_limit_cores must be greater than zero")
    memory_limit = resources.get("memory_limit_bytes")
    if (
        isinstance(memory_limit, bool)
        or not isinstance(memory_limit, int)
        or memory_limit <= 0
    ):
        raise DatasetError("memory_limit_bytes must be a positive integer")
    replicas = deployment.get("replicas")
    if isinstance(replicas, bool) or not isinstance(replicas, int) or replicas <= 0:
        raise DatasetError("deployment.replicas must be a positive integer")
    cache_enabled = cache.get("enabled")
    if not isinstance(cache_enabled, bool):
        raise DatasetError("application.cache.enabled must be a boolean")
    cache_implementation = cache.get("implementation")
    expected_cache_implementation = (
        HIBERNATE_SECOND_LEVEL_CACHE if cache_enabled else NO_CACHE
    )
    if cache_implementation != expected_cache_implementation:
        raise DatasetError(
            "application.cache.implementation must be "
            f"{expected_cache_implementation} when application.cache.enabled is "
            f"{cache_enabled}"
        )
    return {
        "cpu_limit_cores": cpu_limit_value,
        "memory_limit_bytes": memory_limit,
        "replicas": replicas,
        "cache_enabled": cache_enabled,
    }


def build_execution_rows(run_directory: Path) -> list[dict[str, Any]]:
    """
    :param run_directory: Directory containing the run.
    :return: list[dict[str, Any]] produced by the operation.
    """
    metadata_path = run_directory / "metadata.json"
    scenario_path = run_directory / "scenario.yaml"
    cpu_path = run_directory / "prometheus" / CPU_FILE
    memory_path = run_directory / "prometheus" / MEMORY_FILE
    request_log_path = run_directory / REQUEST_LOG
    failure_path = run_directory / "failure.json"
    if failure_path.is_file():
        failure = read_json(failure_path)
        reason = failure.get("error")
        if isinstance(reason, str) and reason:
            raise DatasetError(f"Execution failed: {reason}")
        raise DatasetError("Execution contains failure.json")
    for required_path in (
        metadata_path,
        scenario_path,
        cpu_path,
        memory_path,
        request_log_path,
    ):
        if not required_path.is_file():
            raise DatasetError(f"Missing required file: {required_path}")

    metadata = read_json(metadata_path)
    scenario_document = read_scenario(scenario_path)
    scenario = required_mapping(scenario_document, "scenario", scenario_path)
    resources = required_mapping(scenario_document, "resources", scenario_path)
    deployment = required_mapping(scenario_document, "deployment", scenario_path)
    application = required_mapping(scenario_document, "application", scenario_path)
    cache = required_mapping(application, "cache", scenario_path)
    load = required_mapping(metadata, "load", metadata_path)

    identity = run_identity(run_directory, metadata, scenario, load)
    start, end, levels = measured_interval(
        load, identity["nominal_users"], metadata_path
    )
    factors = scenario_factors(resources, deployment, cache)
    cpu_limit = float(factors["cpu_limit_cores"])
    replicas = factors["replicas"]

    cpu_windows = group_by_measurement_window(
        mean_cpu_rates(metric_series(cpu_path), replicas), start, end
    )
    memory_windows = group_by_measurement_window(
        mean_memory_usage(metric_series(memory_path), replicas), start, end
    )
    completions_by_window = completions_by_measurement_window(
        request_log_path, start, end
    )
    measured = cpu_windows.keys() & memory_windows.keys()
    missing = sorted(set(range(len(levels))) - measured)
    if missing:
        raise DatasetError(f"Execution is missing measurement windows {missing}")

    states: dict[int, dict[str, float]] = {}
    for index in sorted(measured):
        states[index] = {
            "cpu_usage_percent_avg": average(cpu_windows[index]) / cpu_limit * 100,
            "memory_usage_bytes_avg": average(memory_windows[index]),
            **aggregate_responses(completions_by_window.get(index, [])),
        }

    rows: list[dict[str, Any]] = []
    for index in sorted(states):
        level_start = start + index * MEASUREMENT_WINDOW_SECONDS
        level = levels[index]
        rows.append(
            {
                **identity,
                "_hold_seconds": load["hold_seconds"],
                "_warmup_seconds": load["warmup_seconds"],
                "level_index": level["level_index"],
                "level_start": iso_timestamp(level_start),
                "level_end": iso_timestamp(level_start + MEASUREMENT_WINDOW_SECONDS),
                "previous_users": level["previous_users"],
                "users_step": level["users_step"],
                **factors,
                "users": level["users"],
                **states[index],
            }
        )
    if not rows:
        raise DatasetError("Execution has no complete measurement window")
    return rows
