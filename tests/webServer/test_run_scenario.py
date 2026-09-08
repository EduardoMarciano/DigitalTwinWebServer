from __future__ import annotations

import subprocess
import xml.etree.ElementTree as ET
from itertools import product
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import yaml

from utils.constants import INITIAL_AUTHOR_COUNT
from webServer import run_scenario


class TestRunScenario:
    def test_configures_nginx_connection_capacity(self) -> None:
        repository_path = Path(__file__).parents[2]
        nginx_configuration = (
            repository_path / "webServer" / "nginx" / "nginx.conf"
        ).read_text(encoding="utf-8")
        compose = yaml.safe_load(
            (repository_path / "webServer" / "docker-compose.yml").read_text(
                encoding="utf-8"
            )
        )

        assert "least_conn;" in nginx_configuration
        assert "worker_processes 1;" in nginx_configuration
        assert "worker_connections 4096;" in nginx_configuration
        assert "worker_rlimit_nofile 8192;" in nginx_configuration
        assert compose["services"]["nginx"]["ulimits"]["nofile"] == {
            "soft": 8192,
            "hard": 8192,
        }

    def test_versioned_scenarios_match_the_experimental_factor_space(self) -> None:
        scenarios_path = Path(__file__).parents[2] / "data" / "scenarios"
        group_sizes = {"regular": 30, "generalization": 6, "extrapolation": 4}
        scenarios: dict[str, dict[str, tuple[float, int, int, bool]]] = {}

        for group, expected_size in group_sizes.items():
            group_scenarios: dict[str, tuple[float, int, int, bool]] = {}
            scenario_files = sorted((scenarios_path / group).glob("*.yaml"))
            assert len(scenario_files) == expected_size

            for scenario_file in scenario_files:
                document = yaml.safe_load(scenario_file.read_text(encoding="utf-8"))
                scenario = document["scenario"]
                resources = document["resources"]
                deployment = document["deployment"]
                cache = document["application"]["cache"]
                cpu = float(resources["cpu_limit_cores"])
                memory_bytes = resources["memory_limit_bytes"]
                memory_mb = memory_bytes // (1024 * 1024)
                replicas = deployment["replicas"]
                cache_enabled = cache["enabled"]
                cpu_name = format(cpu, "g").replace(".", "_")

                assert memory_bytes % (1024 * 1024) == 0
                assert resources["memory_limit_label"] == f"{memory_mb} MB"
                assert scenario["name"] == (
                    f"cpu{cpu_name}_ram{memory_mb}mb_rep{replicas}_"
                    f"cache_{'on' if cache_enabled else 'off'}"
                )
                assert cache["implementation"] == (
                    "hibernate_second_level_cache" if cache_enabled else "none"
                )
                group_scenarios[scenario["id"]] = (
                    cpu,
                    memory_mb,
                    replicas,
                    cache_enabled,
                )

            assert len(group_scenarios) == expected_size
            scenarios[group] = group_scenarios

        primary_space = set(scenarios["regular"].values()) | set(
            scenarios["generalization"].values()
        )
        assert set(scenarios["regular"].values()).isdisjoint(
            scenarios["generalization"].values()
        )
        assert primary_space == set(
            product(
                (0.5, 1.0, 1.5),
                (512, 1024, 1536),
                (1, 2),
                (False, True),
            )
        )
        assert scenarios["extrapolation"] == {
            "e_01": (2.0, 1024, 1, False),
            "e_02": (1.0, 2048, 2, True),
            "e_03": (1.5, 1536, 3, False),
            "e_04": (2.0, 2048, 3, True),
        }

    def test_serializes_database_migration_before_starting_replicas(self) -> None:
        compose_path = Path(__file__).parents[2] / "webServer" / "docker-compose.yml"
        compose = yaml.safe_load(compose_path.read_text(encoding="utf-8"))
        services = compose["services"]

        mariadb = services["mariadb"]

        assert mariadb["cpus"] == 3.0
        migration = services["database-migration"]
        web_server = services["web-server"]

        assert mariadb["healthcheck"]["test"] == [
            "CMD-SHELL",
            "mariadb-admin ping --protocol=tcp -h 127.0.0.1 -u root "
            "-p$${MARIADB_ROOT_PASSWORD} --silent",
        ]
        latency = services["database-latency"]

        assert latency["depends_on"]["mariadb"]["condition"] == "service_healthy"
        assert latency["network_mode"] == "service:mariadb"
        assert latency["cap_add"] == ["NET_ADMIN"]
        assert (
            migration["depends_on"]["database-latency"]["condition"]
            == "service_completed_successfully"
        )
        assert migration["environment"]["SPRING_MAIN_WEB_APPLICATION_TYPE"] == "none"
        assert (
            web_server["depends_on"]["database-migration"]["condition"]
            == "service_completed_successfully"
        )
        assert web_server["environment"]["SPRING_LIQUIBASE_ENABLED"] == "false"

    def test_passes_cache_capacities_to_every_application_process(self) -> None:
        compose_path = Path(__file__).parents[2] / "webServer" / "docker-compose.yml"
        compose = yaml.safe_load(compose_path.read_text(encoding="utf-8"))
        expected_options = compose["x-cache-java-options"]

        assert (
            compose["services"]["database-migration"]["environment"][
                "JAVA_TOOL_OPTIONS"
            ]
            == expected_options
        )
        assert (
            compose["services"]["web-server"]["environment"]["JAVA_TOOL_OPTIONS"]
            == expected_options
        )

    def test_declares_only_the_required_cache_regions(self) -> None:
        repository_path = Path(__file__).parents[2]
        cache_configuration = (
            repository_path / "webServer" / "src" / "main" / "resources" / "ehcache.xml"
        )
        root = ET.parse(cache_configuration).getroot()
        namespace = {"ehcache": "http://www.ehcache.org/v3"}
        aliases = {
            cache.attrib["alias"] for cache in root.findall("ehcache:cache", namespace)
        }

        assert aliases == {
            "author",
            "article",
            "tag",
            "article-tags",
            "default-query-results-region",
            "default-update-timestamps-region",
        }

    def test_sizes_every_declared_region_from_the_shared_constants(self) -> None:
        repository_path = Path(__file__).parents[2]
        cache_configuration = (
            repository_path / "webServer" / "src" / "main" / "resources" / "ehcache.xml"
        )
        root = ET.parse(cache_configuration).getroot()
        namespace = {"ehcache": "http://www.ehcache.org/v3"}
        heaps = {
            cache.attrib["alias"]: cache.find(
                "ehcache:resources/ehcache:heap", namespace
            ).text
            for cache in root.findall("ehcache:cache", namespace)
        }
        entries = run_scenario.cache_entries_for_memory(512 * 1024 * 1024)

        assert set(heaps) == set(entries)
        for alias, heap in heaps.items():
            assert heap == f"${{digital.twin.cache.{alias}.entries}}"

    @pytest.mark.parametrize(
        ("memory_limit", "base_entries"),
        [
            (512 * 1024 * 1024, 800),
            (1024 * 1024 * 1024, 1_600),
            (1536 * 1024 * 1024, 2_400),
            (2048 * 1024 * 1024, 3_200),
        ],
    )
    def test_sizes_cache_regions_by_scenario_memory(
        self, memory_limit: int, base_entries: int
    ) -> None:
        assert run_scenario.cache_entries_for_memory(memory_limit) == {
            "default-update-timestamps-region": 1_000,
            "author": max(base_entries, INITIAL_AUTHOR_COUNT),
            "article": 4 * base_entries,
            "tag": 2 * base_entries,
            "article-tags": 2 * base_entries,
            "default-query-results-region": base_entries,
        }

    def test_stores_the_container_logs_before_teardown(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        destination = tmp_path / "application" / "containers.log"
        observed: dict[str, object] = {}

        def capture(command, capture_output, text, check):
            observed["command"] = command
            return subprocess.CompletedProcess(command, 0, "container output", "")

        monkeypatch.setattr(run_scenario.subprocess, "run", capture)
        run_scenario.store_container_logs(["docker", "compose"], destination)

        assert observed["command"][-3:] == ["logs", "--no-color", "--timestamps"]
        assert destination.read_text(encoding="utf-8") == "container output"

    def test_reports_a_failure_to_store_the_container_logs(
        self, tmp_path: Path, monkeypatch, capsys
    ) -> None:
        destination = tmp_path / "application" / "containers.log"
        monkeypatch.setattr(
            run_scenario.subprocess,
            "run",
            lambda command, capture_output, text, check: subprocess.CompletedProcess(
                command, 1, "", "no such project"
            ),
        )

        run_scenario.store_container_logs(["docker", "compose"], destination)

        assert "no such project" in capsys.readouterr().out
        assert not destination.exists()

    def test_selects_one_service_for_a_dedicated_terminal_log(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        destination = tmp_path / "prometheus" / "terminal.log"
        commands = []
        monkeypatch.setattr(
            run_scenario.subprocess,
            "run",
            lambda command, **kwargs: commands.append(command)
            or subprocess.CompletedProcess(command, 0, "prometheus output", ""),
        )

        run_scenario.store_container_logs(
            ["docker", "compose"], destination, ("prometheus",)
        )

        assert commands[0][-4:] == [
            "logs",
            "--no-color",
            "--timestamps",
            "prometheus",
        ]
        assert destination.read_text(encoding="utf-8") == "prometheus output"

    def test_rejects_an_unsupported_memory_limit_for_cache_sizing(self) -> None:
        with pytest.raises(run_scenario.ScenarioError, match="cache sizing"):
            run_scenario.cache_entries_for_memory(768 * 1024 * 1024)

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

    @pytest.mark.parametrize("cache_enabled", [True, False])
    def test_reports_the_cache_state_when_starting_a_scenario(
        self, monkeypatch, capsys, cache_enabled
    ) -> None:
        monkeypatch.setattr(
            run_scenario, "resolve_scenario_file", lambda *_: Path("scenario.yaml")
        )
        monkeypatch.setattr(
            run_scenario,
            "load_scenario",
            lambda *_: (1.5, 536870912, 1, cache_enabled),
        )
        compose_process = MagicMock()
        compose_process.wait.return_value = 0
        monkeypatch.setattr(
            run_scenario.subprocess,
            "run",
            lambda command, **_: subprocess.CompletedProcess(command, 0, "", ""),
        )
        monkeypatch.setattr(
            run_scenario.subprocess, "Popen", lambda command: compose_process
        )

        run_scenario.run_scenario("r_21")

        banner = next(
            line
            for line in capsys.readouterr().out.splitlines()
            if line.startswith("Starting r_21:")
        )
        assert f"cache={'on' if cache_enabled else 'off'}" in banner

    def test_rejects_a_scenario_without_a_cache_flag(self, tmp_path: Path) -> None:
        scenario = tmp_path / "scenario.yaml"
        scenario.write_text(
            "scenario:\n  id: r_01\nresources:\n  cpu_limit_cores: 1\n"
            "  memory_limit_bytes: 512\ndeployment:\n  replicas: 1\n"
            "application:\n  cache:\n    enabled: yes please\n"
        )

        with pytest.raises(
            run_scenario.ScenarioError, match="application.cache.enabled"
        ):
            run_scenario.load_scenario(scenario, "r_01")

    def test_loads_and_formats_valid_resources(self, tmp_path: Path) -> None:
        scenario = tmp_path / "scenario.yaml"
        scenario.write_text(
            "scenario:\n  id: r_01\nresources:\n  cpu_limit_cores: 1.5\n"
            "  memory_limit_bytes: 512\ndeployment:\n  replicas: 2\n"
            "application:\n  cache:\n    enabled: true\n"
        )
        assert run_scenario.load_scenario(scenario, "r_01") == (1.5, 512, 2, True)
        assert run_scenario.format_cpu_limit(1.0) == "1"
        assert run_scenario.format_cpu_limit(1.5) == "1.5"
        assert run_scenario.format_memory_limit(536870912) == (
            "512 MB (536870912 bytes)"
        )
        assert run_scenario.format_memory_limit(1073741824) == (
            "1 GB (1073741824 bytes)"
        )
        assert run_scenario.format_memory_limit(1610612736) == (
            "1.5 GB (1610612736 bytes)"
        )

    def test_removes_containers_and_volumes_before_and_after_the_scenario(
        self, monkeypatch, tmp_path: Path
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
            lambda path, scenario: (1.0, 536870912, 2, True),
        )
        monkeypatch.setattr(
            run_scenario.subprocess,
            "Popen",
            lambda command: up_commands.append(command) or compose_process,
        )
        monkeypatch.setattr(
            run_scenario.subprocess,
            "run",
            lambda command, **kwargs: compose_calls.append(
                (command, kwargs.get("check"))
            )
            or subprocess.CompletedProcess(command, 0, "", ""),
        )
        run_scenario.run_scenario(
            "r_01",
            request_log_directory=Path("/tmp/test-nginx-logs"),
            application_log_directory=tmp_path / "application",
            prometheus_log_directory=tmp_path / "prometheus",
            cadvisor_log_directory=tmp_path / "cadvisor",
        )

        destroy_calls = [call for call in compose_calls if "down" in call[0]]
        assert len(destroy_calls) == 2
        for command, check in destroy_calls:
            assert "--volumes" in command
            assert "--remove-orphans" in command
            assert check is True
        log_calls = [call for call in compose_calls if "logs" in call[0]]
        assert len(log_calls) == 3
        assert log_calls[1][0][-1] == "prometheus"
        assert log_calls[2][0][-1] == "cadvisor"
        final_down_index = max(
            index for index, call in enumerate(compose_calls) if "down" in call[0]
        )
        assert all(
            index < final_down_index
            for index, call in enumerate(compose_calls)
            if "logs" in call[0]
        )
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
        monkeypatch.setattr(
            run_scenario,
            "load_scenario",
            lambda *_: (1.0, 536870912, 1, True),
        )
        monkeypatch.setattr(
            run_scenario.subprocess,
            "Popen",
            lambda command: up_commands.append(command) or compose_process,
        )
        monkeypatch.setattr(
            run_scenario.subprocess,
            "run",
            lambda command, **_: subprocess.CompletedProcess(command, 0, "", ""),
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
        monkeypatch.setattr(
            run_scenario,
            "load_scenario",
            lambda *_: (1.0, 536870912, 1, True),
        )
        monkeypatch.setattr(
            run_scenario.subprocess, "Popen", lambda command: compose_process
        )
        monkeypatch.setattr(
            run_scenario.subprocess,
            "run",
            lambda command, **_: subprocess.CompletedProcess(command, 0, "", ""),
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
                    "application_log_directory": None,
                    "prometheus_log_directory": None,
                    "cadvisor_log_directory": None,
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
                    "application_log_directory": None,
                    "prometheus_log_directory": None,
                    "cadvisor_log_directory": None,
                },
            )(),
        )
        monkeypatch.setattr(run_scenario, "run_scenario", lambda *_: None)
        assert run_scenario.main() == 0
