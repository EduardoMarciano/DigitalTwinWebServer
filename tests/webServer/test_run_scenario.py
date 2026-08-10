from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from webServer import run_scenario


class TestRunScenario:
    def test_resolves_a_generalization_scenario(self, tmp_path: Path) -> None:
        scenario = (
            tmp_path
            / "data"
            / "scenarios"
            / "generalization"
            / "generalization_02.yaml"
        )
        scenario.parent.mkdir(parents=True)
        scenario.touch()

        resolved = run_scenario.resolve_scenario_file(tmp_path, "g_02")

        assert resolved == scenario

    def test_rejects_an_invalid_scenario_id(self) -> None:
        with pytest.raises(run_scenario.ScenarioError):
            run_scenario.resolve_scenario_file(Path("/repository"), "invalid")

    def test_removes_containers_and_volumes_before_and_after_the_scenario(
        self, monkeypatch
    ) -> None:
        compose_process = MagicMock()
        compose_process.wait.return_value = 0
        compose_calls: list[tuple[list[str], bool]] = []

        monkeypatch.setattr(
            run_scenario, "resolve_scenario_file", lambda root, scenario: Path("scenario.yaml")
        )
        monkeypatch.setattr(run_scenario, "load_scenario", lambda path, scenario: (1.0, 536870912))
        monkeypatch.setattr(run_scenario.subprocess, "Popen", lambda command: compose_process)
        monkeypatch.setattr(
            run_scenario.subprocess,
            "run",
            lambda command, check: compose_calls.append((command, check)),
        )
        run_scenario.run_scenario("r_01")

        assert len(compose_calls) == 2
        for command, check in compose_calls:
            assert "down" in command
            assert "--volumes" in command
            assert "--remove-orphans" in command
            assert check is True
