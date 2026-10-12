from __future__ import annotations

import json

from orchestrator.services import machine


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
