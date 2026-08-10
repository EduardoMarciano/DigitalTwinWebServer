from __future__ import annotations

import argparse
import subprocess

import pytest

from loadGenerator import run_load_test


def arguments() -> argparse.Namespace:
    return argparse.Namespace(
        users=10,
        spawn_rate=2.5,
        duration="30s",
        request_period_seconds=0.5,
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
        assert command[command.index("--users") + 1] == "10"
        assert command[command.index("--spawn-rate") + 1] == "2.5"
        assert command[command.index("--run-time") + 1] == "30s"
        assert command[command.index("--request-period-seconds") + 1] == "0.5"
        assert observed["check"] is True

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
