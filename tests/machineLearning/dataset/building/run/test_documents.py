"""Reading the JSON and YAML documents of a run."""

from __future__ import annotations

from pathlib import Path

import pytest

from machineLearning.dataset.building.run import documents
from machineLearning.dataset.dataset_error import DatasetError


class TestDocuments:
    def test_rejects_invalid_json(self, tmp_path: Path) -> None:
        invalid = tmp_path / "invalid.json"
        invalid.write_text("{")
        with pytest.raises(DatasetError, match="Unable to read"):
            documents.read_json(invalid)

        array = tmp_path / "array.json"
        array.write_text("[]")
        with pytest.raises(DatasetError, match="JSON object"):
            documents.read_json(array)

    def test_rejects_invalid_yaml_and_required_mappings(self, tmp_path: Path) -> None:
        invalid = tmp_path / "invalid.yaml"
        invalid.write_text("mapping: [")
        with pytest.raises(DatasetError, match="Unable to read"):
            documents.read_scenario(invalid)

        sequence = tmp_path / "sequence.yaml"
        sequence.write_text("- item\n")
        with pytest.raises(DatasetError, match="YAML mapping"):
            documents.read_scenario(sequence)

        with pytest.raises(DatasetError, match="Missing mapping"):
            documents.required_mapping({}, "resources", sequence)
