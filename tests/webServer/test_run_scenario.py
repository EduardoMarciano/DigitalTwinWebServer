from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock
import subprocess

import pytest
import yaml

from webServer import run_scenario


class TestRunScenario:
    def test_serializes_database_migration_before_starting_replicas(self) -> None:
        compose_path = Path(__file__).parents[2] / "webServer" / "docker-compose.yml"
        compose = yaml.safe_load(compose_path.read_text(encoding="utf-8"))
        services = compose["services"]

        mariadb = services["mariadb"]
        migration = services["database-migration"]
        web_server = services["web-server"]

        assert mariadb["healthcheck"]["test"] == [
            "CMD-SHELL",
            "mariadb-admin ping --protocol=tcp -h 127.0.0.1 -u root "
            "-p$${MARIADB_ROOT_PASSWORD} --silent",
        ]
        assert migration["depends_on"]["mariadb"]["condition"] == "service_healthy"
        assert migration["environment"]["SPRING_MAIN_WEB_APPLICATION_TYPE"] == "none"
        assert (
            web_server["depends_on"]["database-migration"]["condition"]
            == "service_completed_successfully"
        )
        assert web_server["environment"]["SPRING_LIQUIBASE_ENABLED"] == "false"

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

    def test_rejects_a_missing_scenario(self, tmp_path: Path) -> None:
        with pytest.raises(run_scenario.ScenarioError, match="Scenario not found"):
            run_scenario.resolve_scenario_file(tmp_path, "e_01")

    @pytest.mark.parametrize(
        ("document", "message"),
        [
            (None, "document must be a mapping"),
            ({"scenario": {}, "resources": {}, "deployment": {}}, "expected id"),
            (
                {
                    "scenario": {"id": "r_01"},
                    "resources": {"cpu_limit_cores": 0, "memory_limit_bytes": 1},
                    "deployment": {"replicas": 1},
                },
                "cpu_limit",
            ),
            (
                {
                    "scenario": {"id": "r_01"},
                    "resources": {"cpu_limit_cores": 1, "memory_limit_bytes": True},
                    "deployment": {"replicas": 1},
                },
                "memory_limit",
            ),
            (
                {
                    "scenario": {"id": "r_01"},
                    "resources": {"cpu_limit_cores": 1, "memory_limit_bytes": 512},
                    "deployment": {"replicas": 0},
                },
                "deployment.replicas",
            ),
            (
                {
                    "scenario": {"id": "r_01"},
                    "resources": {"cpu_limit_cores": 1, "memory_limit_bytes": 512},
                    "deployment": {"replicas": True},
                },
                "deployment.replicas",
            ),
        ],
    )
    def test_validates_scenario_documents(
        self, tmp_path: Path, document, message
    ) -> None:
        scenario = tmp_path / "scenario.yaml"
        scenario.write_text(
            "null" if document is None else __import__("yaml").safe_dump(document)
        )

        with pytest.raises(run_scenario.ScenarioError, match=message):
            run_scenario.load_scenario(scenario, "r_01")

    def test_loads_and_formats_valid_resources(self, tmp_path: Path) -> None:
        scenario = tmp_path / "scenario.yaml"
        scenario.write_text(
            "scenario:\n  id: r_01\nresources:\n  cpu_limit_cores: 1.5\n"
            "  memory_limit_bytes: 512\ndeployment:\n  replicas: 2\n"
        )
        assert run_scenario.load_scenario(scenario, "r_01") == (1.5, 512, 2)
        assert run_scenario.format_cpu_limit(1.0) == "1"
        assert run_scenario.format_cpu_limit(1.5) == "1.5"

    def test_removes_containers_and_volumes_before_and_after_the_scenario(
        self, monkeypatch
    ) -> None:
        compose_process = MagicMock()
        compose_process.wait.return_value = 0
        compose_calls: list[tuple[list[str], bool]] = []
        up_commands: list[list[str]] = []

        monkeypatch.setattr(
            run_scenario,
            "resolve_scenario_file",
            lambda root, scenario: Path("scenario.yaml"),
        )
        monkeypatch.setattr(
            run_scenario,
            "load_scenario",
            lambda path, scenario: (1.0, 536870912, 2),
        )
        monkeypatch.setattr(
            run_scenario.subprocess,
            "Popen",
            lambda command: up_commands.append(command) or compose_process,
        )
        monkeypatch.setattr(
            run_scenario.subprocess,
            "run",
            lambda command, check: compose_calls.append((command, check)),
        )
        run_scenario.run_scenario(
            "r_01", request_log_directory=Path("/tmp/test-nginx-logs")
        )

        assert len(compose_calls) == 2
        for command, check in compose_calls:
            assert "down" in command
            assert "--volumes" in command
            assert "--remove-orphans" in command
            assert check is True
        assert "--profile" not in up_commands[0]
        assert up_commands[0][-2:] == ["--scale", "web-server=2"]

    def test_enables_grafana_profile_only_for_up_when_requested(
        self, monkeypatch
    ) -> None:
        compose_process = MagicMock()
        compose_process.wait.return_value = 0
        up_commands = []
        monkeypatch.setattr(
            run_scenario, "resolve_scenario_file", lambda *_: Path("scenario.yaml")
        )
        monkeypatch.setattr(run_scenario, "load_scenario", lambda *_: (1.0, 512, 1))
        monkeypatch.setattr(
            run_scenario.subprocess,
            "Popen",
            lambda command: up_commands.append(command) or compose_process,
        )
        monkeypatch.setattr(
            run_scenario.subprocess, "run", lambda *args, **kwargs: None
        )

        run_scenario.run_scenario(
            "r_01",
            enable_grafana=True,
            request_log_directory=Path("/tmp/test-nginx-logs"),
        )

        assert "--profile" in up_commands[0]
        assert "grafana" in up_commands[0]

    def test_raises_when_compose_exits_unsuccessfully(self, monkeypatch) -> None:
        compose_process = MagicMock(args=["docker", "compose"])
        compose_process.wait.return_value = 2
        monkeypatch.setattr(
            run_scenario, "resolve_scenario_file", lambda *_: Path("scenario.yaml")
        )
        monkeypatch.setattr(run_scenario, "load_scenario", lambda *_: (1.0, 512, 1))
        monkeypatch.setattr(
            run_scenario.subprocess, "Popen", lambda command: compose_process
        )
        monkeypatch.setattr(
            run_scenario.subprocess, "run", lambda *args, **kwargs: None
        )

        with pytest.raises(subprocess.CalledProcessError) as error:
            run_scenario.run_scenario(
                "r_01", request_log_directory=Path("/tmp/test-nginx-logs")
            )
        assert error.value.returncode == 2

    @pytest.mark.parametrize(
        ("error", "expected"),
        [
            (run_scenario.ScenarioError("bad scenario"), 1),
            (FileNotFoundError(2, "missing", "docker"), 1),
            (subprocess.CalledProcessError(7, ["docker"]), 7),
        ],
    )
    def test_main_handles_expected_failures(self, monkeypatch, error, expected) -> None:
        monkeypatch.setattr(
            run_scenario,
            "parse_arguments",
            lambda: type(
                "Args",
                (),
                {
                    "scenario_id": "r_01",
                    "grafana": False,
                    "request_log_directory": None,
                },
            )(),
        )
        monkeypatch.setattr(
            run_scenario, "run_scenario", lambda *_: (_ for _ in ()).throw(error)
        )
        assert run_scenario.main() == expected

    def test_main_returns_success(self, monkeypatch) -> None:
        monkeypatch.setattr(
            run_scenario,
            "parse_arguments",
            lambda: type(
                "Args",
                (),
                {
                    "scenario_id": "r_01",
                    "grafana": False,
                    "request_log_directory": None,
                },
            )(),
        )
        monkeypatch.setattr(run_scenario, "run_scenario", lambda *_: None)
        assert run_scenario.main() == 0
