from __future__ import annotations

import json

from orchestrator.configuration import INSTANCE_VARIABLES
from orchestrator.services import machine
from utils import paths


class TestMachine:
    def test_processor_reads_nested_lscpu_fields_and_leaves_absent_ones_empty(
        self, monkeypatch
    ) -> None:
        document = {
            "lscpu": [
                {"field": "Architecture:", "data": "x86_64"},
                {
                    "field": "Vendor ID:",
                    "data": "GenuineIntel",
                    "children": [
                        {"field": "Model name:", "data": "Xeon"},
                        {"field": "Thread(s) per core:", "data": "2"},
                    ],
                },
                {"field": "CPU(s):", "data": "16"},
            ]
        }
        monkeypatch.setattr(machine, "command_output", lambda _: json.dumps(document))
        monkeypatch.setattr(machine.platform, "release", lambda: "6.8.0")

        assert machine.processor() == {
            "architecture": "x86_64",
            "model_name": "Xeon",
            "cpus": "16",
            "threads_per_core": "2",
            "cores_per_socket": None,
            "sockets": None,
            "hypervisor_vendor": None,
            "kernel": "6.8.0",
        }

    def test_instance_reads_provisioning_variables_and_records_absent_ones_as_null(
        self, monkeypatch
    ) -> None:
        for variable in INSTANCE_VARIABLES.values():
            monkeypatch.delenv(variable, raising=False)
        monkeypatch.setenv("DIGITAL_TWIN_INSTANCE_PROFILE", "cx2-16x32")
        monkeypatch.setenv("DIGITAL_TWIN_INSTANCE_ZONE", "br-sao-1")

        assert machine.instance() == {
            "profile": "cx2-16x32",
            "region": None,
            "zone": "br-sao-1",
            "image": None,
        }

    def test_software_reads_commit_and_docker_versions(self, monkeypatch) -> None:
        outputs = {
            "git": "abc123",
            "version": "28.3.0",
            "compose": "2.39.1",
        }
        commands = []

        def command_output(command: list[str]) -> str:
            commands.append(command)
            return outputs[command[0] if command[0] == "git" else command[1]]

        monkeypatch.setattr(machine, "command_output", command_output)

        assert machine.software() == {
            "commit": "abc123",
            "docker": "28.3.0",
            "compose": "2.39.1",
        }
        assert commands[0] == [
            "git",
            "-C",
            str(paths.repository_root()),
            "rev-parse",
            "HEAD",
        ]
