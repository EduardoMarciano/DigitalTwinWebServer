from __future__ import annotations

import argparse
import subprocess

import pytest

from loadGenerator import run_load_test


def arguments() -> argparse.Namespace:
    return argparse.Namespace(
        duration="30s",
        load_hold_seconds=run_load_test.LOAD_HOLD_SECONDS,
        warmup_seconds=None,
        preserve_container=False,
    )


class TestRunLoadTest:
    def test_builds_the_reproducible_locust_command(self, monkeypatch) -> None:
        observed: dict[str, object] = {}

        def capture(command, check):
            observed["command"] = command
            observed["check"] = check

        monkeypatch.setattr(run_load_test.subprocess, "run", capture)
        run_load_test.run_load_test(arguments())

        command = observed["command"]
        assert command[:3] == ["docker", "compose", "--project-directory"]
        assert "--rm" in command
        assert command[command.index("--host") + 1] == "http://nginx:80"
        population = run_load_test.load_population(run_load_test.LOAD_NOMINAL_USERS)

        assert command[command.index("--users") + 1] == str(population)
        assert command[command.index("--nominal-users") + 1] == str(
            run_load_test.LOAD_NOMINAL_USERS
        )
        assert command[command.index("--load-hold-seconds") + 1] == str(
            run_load_test.LOAD_HOLD_SECONDS
        )
        assert command[
            command.index("--spawn-rate") + 1
        ] == run_load_test.format_number(run_load_test.locust_spawn_rate(population))
        assert command[command.index("--run-time") + 1] == "30s"
        assert command[command.index("--exit-code-on-error") + 1] == "0"
        assert command[command.index("--request-period-seconds") + 1] == str(
            run_load_test.LOAD_REQUEST_PERIOD_SECONDS
        )
        assert "--warmup-seconds" not in command
        assert observed["check"] is True

    def test_preserves_the_named_container_for_docker_log_collection(
        self, monkeypatch
    ) -> None:
        observed: dict[str, object] = {}
        item = arguments()
        item.preserve_container = True
        monkeypatch.setattr(
            run_load_test.subprocess,
            "run",
            lambda command, check: observed.update(command=command, check=check),
        )

        run_load_test.run_load_test(item)

        command = observed["command"]
        assert "--rm" not in command
        assert command[command.index("--name") + 1] == (
            run_load_test.LOAD_GENERATOR_CONTAINER_NAME
        )

    def test_passes_the_warmup_interval_to_locust(self, monkeypatch) -> None:
        observed: dict[str, object] = {}
        item = arguments()
        item.warmup_seconds = 45.0

        monkeypatch.setattr(
            run_load_test.subprocess,
            "run",
            lambda command, check: observed.update(command=command, check=check),
        )

        run_load_test.run_load_test(item)

        command = observed["command"]
        assert command[command.index("--warmup-seconds") + 1] == "45"

    def test_main_returns_the_compose_failure_code(self, monkeypatch) -> None:
        error = subprocess.CalledProcessError(7, ["docker", "compose"])
        monkeypatch.setattr(run_load_test, "parse_arguments", arguments)

        def fail(_arguments):
            raise error

        monkeypatch.setattr(run_load_test, "run_load_test", fail)
        return_code = run_load_test.main()

        assert return_code == 7

    @pytest.mark.parametrize("value", ["0", "-1", "nan", "inf"])
    def test_argument_validators_reject_non_positive_values(self, value: str) -> None:
        with pytest.raises(argparse.ArgumentTypeError):
            run_load_test.positive_float(value)

    @pytest.mark.parametrize("value", ["0", "01", "-1", "one"])
    def test_positive_integer_rejects_invalid_values(self, value: str) -> None:
        with pytest.raises(argparse.ArgumentTypeError):
            run_load_test.positive_integer(value)

    @pytest.mark.parametrize("value", ["0s", "5", "1d", "abc"])
    def test_duration_rejects_invalid_values(self, value: str) -> None:
        with pytest.raises(argparse.ArgumentTypeError):
            run_load_test.duration(value)

    def test_parses_valid_arguments(self, monkeypatch) -> None:
        monkeypatch.setattr(
            run_load_test.sys,
            "argv",
            ["run_load_test.py", "30s"],
        )
        parsed = run_load_test.parse_arguments()

        assert vars(parsed) == vars(arguments())
        assert run_load_test.format_number(2.0) == "2"
        assert run_load_test.format_number(2.5) == "2.5"

    def test_main_reports_a_missing_executable(self, monkeypatch, capsys) -> None:
        monkeypatch.setattr(run_load_test, "parse_arguments", arguments)
        monkeypatch.setattr(
            run_load_test,
            "run_load_test",
            lambda _: (_ for _ in ()).throw(FileNotFoundError(2, "missing", "docker")),
        )

        assert run_load_test.main() == 1
        assert "docker" in capsys.readouterr().err

    def test_main_returns_success(self, monkeypatch) -> None:
        monkeypatch.setattr(run_load_test, "parse_arguments", arguments)
        monkeypatch.setattr(run_load_test, "run_load_test", lambda _: None)
        assert run_load_test.main() == 0


class TestComposeLimits:
    def test_the_generator_can_open_a_socket_per_virtual_user(self) -> None:
        from pathlib import Path

        import yaml

        compose = yaml.safe_load(
            (Path(run_load_test.__file__).parent / "docker-compose.yml").read_text()
        )
        nofile = compose["services"]["locust"]["ulimits"]["nofile"]

        assert nofile["soft"] >= 65536
        assert nofile["hard"] >= 65536
        assert compose["services"]["locust"]["container_name"] == (
            run_load_test.LOAD_GENERATOR_CONTAINER_NAME
        )
