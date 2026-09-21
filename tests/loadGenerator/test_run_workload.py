from __future__ import annotations

import argparse
import subprocess

import pytest

from loadGenerator import run_workload
from utils.constants import LOAD_NOMINAL_LEVELS

# Band the tests exercise; taken from the catalog so a change of bands does not
# require editing every assertion.
NOMINAL = LOAD_NOMINAL_LEVELS[len(LOAD_NOMINAL_LEVELS) // 2]


def arguments() -> argparse.Namespace:
    return argparse.Namespace(
        duration="30s",
        nominal_users=NOMINAL,
        execution_number=1,
    )


class TestRunLoadTest:
    def test_builds_the_reproducible_locust_command(self, monkeypatch) -> None:
        observed: dict[str, object] = {}

        def capture(command, **keywords):
            observed["command"] = command
            observed["check"] = keywords.get("check")

        monkeypatch.setattr(run_workload.subprocess, "run", capture)
        run_workload.run_workload(arguments())

        command = observed["command"]
        assert command[:3] == ["docker", "compose", "--project-directory"]
        assert "--rm" not in command
        assert command[command.index("--name") + 1] == (
            run_workload.LOAD_GENERATOR_CONTAINER_NAME
        )
        assert command[command.index("--host") + 1] == "http://nginx:80"
        created = run_workload.locust_population(NOMINAL)

        assert created % run_workload.LOAD_GENERATOR_PROCESS_COUNT == 0
        assert created >= run_workload.load_population(NOMINAL)
        assert command[command.index("--users") + 1] == str(created)
        assert command[command.index("--nominal-users") + 1] == str(NOMINAL)
        assert command[command.index("--execution-number") + 1] == "1"
        assert "--load-hold-seconds" not in command
        expected_spawn_rate = run_workload.format_number(
            run_workload.locust_spawn_rate(created)
        )
        assert command[command.index("--spawn-rate") + 1] == expected_spawn_rate
        assert command[command.index("--run-time") + 1] == (
            f"{30 + run_workload.LOAD_WARMUP_SECONDS + run_workload.LOAD_DRAIN_SECONDS}s"
        )
        assert command[command.index("--exit-code-on-error") + 1] == "0"
        assert "--request-period-seconds" not in command
        assert "--warmup-seconds" not in command
        assert observed["check"] is True

    def test_removes_a_stale_generator_before_starting_the_workload(
        self, monkeypatch
    ) -> None:
        observed: list[list[str]] = []
        monkeypatch.setattr(
            run_workload.subprocess,
            "run",
            lambda command, **_: observed.append(command),
        )

        run_workload.run_workload(arguments())

        assert observed[0] == [
            "docker",
            "rm",
            "--force",
            run_workload.LOAD_GENERATOR_CONTAINER_NAME,
        ]
        assert observed[1][:3] == ["docker", "compose", "--project-directory"]

    def test_adds_the_warmup_and_the_drain_to_the_measured_duration(
        self, monkeypatch
    ) -> None:
        observed: dict[str, object] = {}
        monkeypatch.setattr(
            run_workload.subprocess,
            "run",
            lambda command, **_: observed.update(command=command),
        )

        run_workload.run_workload(arguments())

        expected = (
            30 + run_workload.LOAD_WARMUP_SECONDS + run_workload.LOAD_DRAIN_SECONDS
        )
        assert (
            observed["command"][observed["command"].index("--run-time") + 1]
            == f"{expected}s"
        )

    def test_main_returns_the_compose_failure_code(self, monkeypatch) -> None:
        error = subprocess.CalledProcessError(7, ["docker", "compose"])
        monkeypatch.setattr(run_workload, "parse_arguments", arguments)

        def fail(_arguments):
            raise error

        monkeypatch.setattr(run_workload, "run_workload", fail)
        return_code = run_workload.main()

        assert return_code == 7

    @pytest.mark.parametrize("value", ["0", "01", "-1", "one"])
    def test_positive_integer_rejects_invalid_values(self, value: str) -> None:
        with pytest.raises(argparse.ArgumentTypeError):
            run_workload.positive_integer(value)

    @pytest.mark.parametrize("value", ["0s", "5", "1d", "abc"])
    def test_duration_rejects_invalid_values(self, value: str) -> None:
        with pytest.raises(argparse.ArgumentTypeError):
            run_workload.duration(value)

    def test_parses_valid_arguments(self, monkeypatch) -> None:
        monkeypatch.setattr(
            run_workload.sys,
            "argv",
            [
                "run_workload.py",
                "30s",
                "--nominal-users",
                str(NOMINAL),
                "--execution-number",
                "1",
            ],
        )
        parsed = run_workload.parse_arguments()

        assert vars(parsed) == vars(arguments())
        assert run_workload.format_number(2.0) == "2"
        assert run_workload.format_number(2.5) == "2.5"

    def test_main_reports_a_missing_executable(self, monkeypatch, capsys) -> None:
        monkeypatch.setattr(run_workload, "parse_arguments", arguments)
        monkeypatch.setattr(
            run_workload,
            "run_workload",
            lambda _: (_ for _ in ()).throw(FileNotFoundError(2, "missing", "docker")),
        )

        assert run_workload.main() == 1
        assert "docker" in capsys.readouterr().err

    def test_main_returns_success(self, monkeypatch) -> None:
        monkeypatch.setattr(run_workload, "parse_arguments", arguments)
        monkeypatch.setattr(run_workload, "run_workload", lambda _: None)
        assert run_workload.main() == 0


class TestComposeLimits:
    def test_the_generator_can_open_a_socket_per_virtual_user(self) -> None:
        from pathlib import Path

        import yaml

        compose = yaml.safe_load(
            (Path(run_workload.__file__).parent / "docker-compose.yml").read_text()
        )
        nofile = compose["services"]["locust"]["ulimits"]["nofile"]

        assert nofile["soft"] >= 65536
        assert nofile["hard"] >= 65536
        assert compose["services"]["locust"]["container_name"] == (
            run_workload.LOAD_GENERATOR_CONTAINER_NAME
        )


class TestEventLog:
    def test_mounts_the_file_named_by_the_environment(
        self, monkeypatch, tmp_path
    ) -> None:
        observed = []
        monkeypatch.setattr(
            run_workload.subprocess,
            "run",
            lambda command, **_: observed.append(command),
        )
        destination = tmp_path / "locust" / "events.jsonl"
        monkeypatch.setenv(run_workload.EVENT_LOG_VARIABLE, str(destination))

        run_workload.run_workload(arguments())

        command = observed[-1]
        assert "-v" in command
        assert f"{tmp_path / 'locust'}:/mnt/locust/events:rw" in command
        assert (
            f"{run_workload.EVENT_LOG_VARIABLE}=/mnt/locust/events/events.jsonl"
            in command
        )
        assert (tmp_path / "locust").is_dir()

    def test_mounts_nothing_without_the_variable(self, monkeypatch) -> None:
        observed = []
        monkeypatch.setattr(
            run_workload.subprocess,
            "run",
            lambda command, **_: observed.append(command),
        )
        monkeypatch.delenv(run_workload.EVENT_LOG_VARIABLE, raising=False)

        run_workload.run_workload(arguments())

        assert "-v" not in observed[-1]
        assert run_workload.EVENT_LOG_VARIABLE not in " ".join(observed[-1])
