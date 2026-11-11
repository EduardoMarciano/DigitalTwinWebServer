"""The host a run ran on: processor, kernel, cloud instance and software versions."""

from __future__ import annotations

import json
import os
import platform
import subprocess
from typing import Any

from orchestrator.configuration import INSTANCE_VARIABLES, LSCPU_FIELDS
from utils import paths


def command_output(command: list[str]) -> str:
    """Return the standard output of a command that must succeed.

    :param command: Command and its arguments.
    :return: str produced by the operation.
    """
    return subprocess.run(
        command, check=True, capture_output=True, text=True
    ).stdout.strip()


def lscpu_entries(entries: list[dict[str, Any]]) -> dict[str, str]:
    """Flatten the lscpu JSON, which newer util-linux nests under children.

    :param entries: Entries of the lscpu JSON document.
    :return: dict[str, str] produced by the operation.
    """
    flat: dict[str, str] = {}
    for entry in entries:
        flat[entry["field"].rstrip(":")] = entry.get("data")
        flat.update(lscpu_entries(entry.get("children", [])))
    return flat


def processor() -> dict[str, Any]:
    """Describe the processor and kernel of the host.

    :return: dict[str, Any] produced by the operation.
    """
    entries = lscpu_entries(json.loads(command_output(["lscpu", "--json"]))["lscpu"])
    description: dict[str, Any] = {
        name: entries.get(field) for name, field in LSCPU_FIELDS.items()
    }
    description["kernel"] = platform.release()
    return description


def instance() -> dict[str, str | None]:
    """Describe the cloud instance from provisioning, null outside a provisioned VM.

    :return: dict[str, str | None] produced by the operation.
    """
    return {
        name: os.environ.get(variable)
        for name, variable in INSTANCE_VARIABLES.items()
    }


def software() -> dict[str, str]:
    """Describe the repository commit and the Docker and Compose versions of the host.

    :return: dict[str, str] produced by the operation.
    """
    return {
        "commit": command_output(
            ["git", "-C", str(paths.repository_root()), "rev-parse", "HEAD"]
        ),
        "docker": command_output(
            ["docker", "version", "--format", "{{.Server.Version}}"]
        ),
        "compose": command_output(["docker", "compose", "version", "--short"]),
    }
