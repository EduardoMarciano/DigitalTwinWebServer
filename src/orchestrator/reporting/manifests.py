"""Shapes of the JSON a run leaves behind, successful or interrupted."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from typing import Any

from machineLearning.dataset import regular_split
from orchestrator.services.prometheus import (
    HOST_SELECTOR,
    PROMETHEUS_STEP_SECONDS,
    PROMETHEUS_URL,
    SUPPORTING_CONTAINERS_SELECTOR,
)
from utils.constants import (
    LOAD_GENERATOR_PROCESS_COUNT,
    LOAD_REQUEST_PERIOD_SECONDS,
    LOAD_WARMUP_SECONDS,
)
from orchestrator.configuration import LOAD_LEVEL_CONFIRMATION_TOLERANCE_SECONDS
from utils.functions import Utils

locust_spawn_rate = Utils.locust_spawn_rate
load_population = Utils.load_population
locust_population = Utils.locust_population
load_levels = Utils.load_levels
utc_now = Utils.utc_now
timestamp_text = Utils.utc_timestamp


def build_run_manifest(
    arguments: argparse.Namespace,
    run_id: str,
    output_dir: Path,
    orchestrator_started_at: datetime,
    started_event: dict[str, Any],
    schedule_event: dict[str, Any] | None,
    observed_levels: list[dict[str, Any]],
    load_started_at: datetime,
    load_finished_at: datetime,
    request_log_path: Path,
    series_counts: dict[str, int],
    supporting_series_counts: dict[str, int],
    host_series_counts: dict[str, int],
    machine: dict[str, Any],
) -> dict[str, Any]:
    """Describe a finished run: identity, applied load, series and artifacts.

    :param arguments: Parsed command-line arguments.
    :param run_id: Run identifier.
    :param output_dir: Directory holding the run artifacts.
    :param orchestrator_started_at: Instant the orchestration started.
    :param started_event: Workload start event reported by Locust.
    :param schedule_event: Absolute schedule event reported by Locust.
    :param observed_levels: Load-level confirmations reported by the workers.
    :param load_started_at: Instant the measured interval started.
    :param load_finished_at: Instant the measured interval finished.
    :param request_log_path: Raw Nginx request log of the run.
    :param series_counts: Collected series count per modelling metric.
    :param supporting_series_counts: Collected series count per diagnostic metric.
    :param host_series_counts: Collected series count per host metric.
    :param machine: Identity of the machine, from build_machine_identity.
    :return: dict[str, Any] produced by the operation.
    """
    return {
        "schema_version": 13,
        "experiment_id": arguments.experiment_id,
        "run_id": run_id,
        "scenario_id": arguments.scenario_id,
        "execution_number": arguments.execution_number,
        "regular_split": regular_split(
            arguments.scenario_id,
            arguments.execution_number,
            arguments.campaign_executions,
        ),
        "seed_strategy": "seed-sql",
        "orchestrator_started_at": timestamp_text(orchestrator_started_at),
        "orchestrator_finished_at": timestamp_text(utc_now()),
        "warmup_seconds": LOAD_WARMUP_SECONDS,
        "load": {
            "nominal_users": arguments.nominal_users,
            "band": Utils.load_band(arguments.nominal_users),
            "spawn_rate": locust_spawn_rate(locust_population(arguments.nominal_users)),
            "population": load_population(arguments.nominal_users),
            "created_users": locust_population(arguments.nominal_users),
            "frozen_levels": load_levels(
                arguments.nominal_users, arguments.execution_number
            ),
            "worker_processes": LOAD_GENERATOR_PROCESS_COUNT,
            "duration_seconds": Utils.load_duration_seconds(arguments.nominal_users),
            "request_period_seconds": LOAD_REQUEST_PERIOD_SECONDS,
            "hold_seconds": (schedule_event or {}).get("hold_seconds"),
            "warmup_seconds": LOAD_WARMUP_SECONDS,
            "schedule": (schedule_event or {}).get("levels", []),
            "applied_levels": observed_levels,
            "confirmation_tolerance_seconds": (
                LOAD_LEVEL_CONFIRMATION_TOLERANCE_SECONDS
            ),
            "workload_started_at": started_event["timestamp"],
            "started_at": timestamp_text(load_started_at),
            "finished_at": timestamp_text(load_finished_at),
        },
        "prometheus": {
            "url": PROMETHEUS_URL,
            "step_seconds": PROMETHEUS_STEP_SECONDS,
            "series_counts": series_counts,
        },
        "supporting_containers": {
            "purpose": "diagnostics_only_not_for_modeling",
            "directory": "prometheus/diagnostics",
            "selector": SUPPORTING_CONTAINERS_SELECTOR,
            "series_counts": supporting_series_counts,
        },
        "host": {
            "purpose": "diagnostics_only_not_for_modeling",
            "directory": "prometheus/host",
            "selector": HOST_SELECTOR,
            "series_counts": host_series_counts,
        },
        "machine": machine,
        "requests": {
            "source": "nginx_access_log",
            "raw_file": str(request_log_path.relative_to(output_dir)),
            "format": "json_lines",
            "timestamp_semantics": "request_completion_time",
            "processing": "deferred_to_dataset_builder",
            "request_size_semantics": "complete_client_request_including_headers",
            "response_size_semantics": "response_body_only",
        },
        "terminal_logs": {
            "locust": "locust/terminal.log",
            "prometheus": "prometheus/terminal.log",
            "cadvisor": "cadvisor/terminal.log",
            "all_system_containers": "application/containers.log",
        },
    }


def build_machine_identity(
    processor: dict[str, Any], instance: dict[str, str | None], software: dict[str, str]
) -> dict[str, Any]:
    """Describe the host a run ran on, for audit and never as a feature.

    :param processor: Processor and kernel of the host.
    :param instance: Cloud instance profile, region, zone and image.
    :param software: Repository commit and Docker and Compose versions.
    :return: dict[str, Any] produced by the operation.
    """
    return {
        "purpose": "audit_only_not_for_modeling",
        "processor": processor,
        "instance": instance,
        "software": software,
    }


def build_failure_manifest(
    arguments: argparse.Namespace, run_id: str, error_message: str
) -> dict[str, Any]:
    """Describe a run that did not finish, next to the artifacts it did produce.

    :param arguments: Parsed command-line arguments.
    :param run_id: Run identifier.
    :param error_message: Reason the run was interrupted or rejected.
    :return: dict[str, Any] produced by the operation.
    """
    return {
        "experiment_id": arguments.experiment_id,
        "run_id": run_id,
        "scenario_id": arguments.scenario_id,
        "execution_number": arguments.execution_number,
        "failed_at": timestamp_text(utc_now()),
        "error": error_message,
    }
