from __future__ import annotations

import argparse
import subprocess

import pytest

from loadGenerator import workload_runner


def arguments() -> argparse.Namespace:
    return argparse.Namespace(
        duration="30s",
        nominal_users=550,
        scenario_id="r_01",
        execution_number=1,
        load_hold_seconds=workload_runner.LOAD_HOLD_SECONDS,
        warmup_seconds=workload_runner.LOAD_WARMUP_SECONDS,
        preserve_container=False,
    )


class TestRunLoadTest:
    def test_builds_the_reproducible_locust_command(self, monkeypatch) -> None:
        observed: dict[str, object] = {}

        def capture(command, check):
            observed["command"] = command
            observed["check"] = check

        monkeypatch.setattr(workload_runner.subprocess, "run", capture)
        workload_runner.run_workload(arguments())

        command = observed["command"]
        assert command[:3] == ["docker", "compose", "--project-directory"]
        assert "--rm" in command
        assert command[command.index("--host") + 1] == "http://nginx:80"
        population = workload_runner.load_population(550)

        assert command[command.index("--users") + 1] == str(population)
        assert command[command.index("--nominal-users") + 1] == "550"
        assert command[command.index("--scenario-id") + 1] == "r_01"
        assert command[command.index("--execution-number") + 1] == "1"
        assert command[command.index("--load-hold-seconds") + 1] == str(
            workload_runner.LOAD_HOLD_SECONDS
        )
        expected_spawn_rate = workload_runner.format_number(
            workload_runner.locust_spawn_rate(population)
        )
        assert command[command.index("--spawn-rate") + 1] == expected_spawn_rate
        assert command[command.index("--run-time") + 1] == "90s"
        assert command[command.index("--exit-code-on-error") + 1] == "0"
        assert command[command.index("--request-period-seconds") + 1] == str(
            workload_runner.LOAD_REQUEST_PERIOD_SECONDS
        )
        assert command[command.index("--warmup-seconds") + 1] == str(
            workload_runner.LOAD_WARMUP_SECONDS
        )
        assert observed["check"] is True

    def test_preserves_the_named_container_for_docker_log_collection(
        self, monkeypatch
    ) -> None:
        observed: dict[str, object] = {}
        item = arguments()
        item.preserve_container = True
        monkeypatch.setattr(
            workload_runner.subprocess,
            "run",
            lambda command, check: observed.update(command=command, check=check),
        )

        workload_runner.run_workload(item)

        command = observed["command"]
        assert "--rm" not in command
        assert command[command.index("--name") + 1] == (
            workload_runner.LOAD_GENERATOR_CONTAINER_NAME
        )

    def test_passes_the_warmup_interval_to_locust(self, monkeypatch) -> None:
        observed: dict[str, object] = {}
        item = arguments()
        item.warmup_seconds = 45.0

        monkeypatch.setattr(
            workload_runner.subprocess,
            "run",
            lambda command, check: observed.update(command=command, check=check),
        )

        workload_runner.run_workload(item)

        command = observed["command"]
        assert command[command.index("--warmup-seconds") + 1] == "45"
        assert command[command.index("--run-time") + 1] == "75s"

    def test_main_returns_the_compose_failure_code(self, monkeypatch) -> None:
        error = subprocess.CalledProcessError(7, ["docker", "compose"])
        monkeypatch.setattr(workload_runner, "parse_arguments", arguments)

        def fail(_arguments):
            raise error

        monkeypatch.setattr(workload_runner, "run_workload", fail)
        return_code = workload_runner.main()

        assert return_code == 7

    @pytest.mark.parametrize("value", ["0", "-1", "nan", "inf"])
    def test_argument_validators_reject_non_positive_values(self, value: str) -> None:
        with pytest.raises(argparse.ArgumentTypeError):
            workload_runner.positive_float(value)

    @pytest.mark.parametrize("value", ["0", "01", "-1", "one"])
    def test_positive_integer_rejects_invalid_values(self, value: str) -> None:
        with pytest.raises(argparse.ArgumentTypeError):
            workload_runner.positive_integer(value)

    @pytest.mark.parametrize("value", ["0s", "5", "1d", "abc"])
    def test_duration_rejects_invalid_values(self, value: str) -> None:
        with pytest.raises(argparse.ArgumentTypeError):
            workload_runner.duration(value)

    def test_parses_valid_arguments(self, monkeypatch) -> None:
        monkeypatch.setattr(
            workload_runner.sys,
            "argv",
            [
                "workload_runner.py",
                "30s",
                "--nominal-users",
                "550",
                "--scenario-id",
                "r_01",
                "--execution-number",
                "1",
            ],
        )
        parsed = workload_runner.parse_arguments()

        assert vars(parsed) == vars(arguments())
        assert workload_runner.format_number(2.0) == "2"
        assert workload_runner.format_number(2.5) == "2.5"

    def test_main_reports_a_missing_executable(self, monkeypatch, capsys) -> None:
        monkeypatch.setattr(workload_runner, "parse_arguments", arguments)
        monkeypatch.setattr(
            workload_runner,
            "run_workload",
            lambda _: (_ for _ in ()).throw(FileNotFoundError(2, "missing", "docker")),
        )

        assert workload_runner.main() == 1
        assert "docker" in capsys.readouterr().err

    def test_main_returns_success(self, monkeypatch) -> None:
        monkeypatch.setattr(workload_runner, "parse_arguments", arguments)
        monkeypatch.setattr(workload_runner, "run_workload", lambda _: None)
        assert workload_runner.main() == 0


class TestComposeLimits:
    def test_the_generator_can_open_a_socket_per_virtual_user(self) -> None:
        from pathlib import Path

        import yaml

        compose = yaml.safe_load(
            (Path(workload_runner.__file__).parent / "docker-compose.yml").read_text()
        )
        nofile = compose["services"]["locust"]["ulimits"]["nofile"]

        assert nofile["soft"] >= 65536
        assert nofile["hard"] >= 65536
        assert compose["services"]["locust"]["container_name"] == (
            workload_runner.LOAD_GENERATOR_CONTAINER_NAME
        )
