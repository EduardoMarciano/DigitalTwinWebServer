"""Reading the JSON and YAML documents a run carries."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from machineLearning.dataset.dataset_error import DatasetError


def read_json(path: Path) -> dict[str, Any]:
    """
    :param path: Input or output path.
    :return: dict[str, Any] produced by the operation.
    """
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise DatasetError(f"Unable to read {path}: {error}") from error
    if not isinstance(document, dict):
        raise DatasetError(f"Expected a JSON object in {path}")
    return document


def read_scenario(path: Path) -> dict[str, Any]:
    """
    :param path: Input or output path.
    :return: dict[str, Any] produced by the operation.
    """
    try:
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        raise DatasetError(f"Unable to read {path}: {error}") from error
    if not isinstance(document, dict):
        raise DatasetError(f"Expected a YAML mapping in {path}")
    return document


def required_mapping(
    document: dict[str, Any], key: str, source: Path
) -> dict[str, Any]:
    """
    :param document: JSON document.
    :param key: Key used by the operation.
    :param source: Source used by the operation.
    :return: dict[str, Any] produced by the operation.
    """
    value = document.get(key)
    if not isinstance(value, dict):
        raise DatasetError(f"Missing mapping {key!r} in {source}")
    return value
