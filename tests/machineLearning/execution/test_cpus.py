"""Physical cores of the training and the pinning of each worker."""

from __future__ import annotations

from pathlib import Path

import pytest
from threadpoolctl import threadpool_info

from machineLearning.execution import cpus


def write_topology(directory: Path, cores: dict[int, tuple[int, int]]) -> None:
    """Write the sysfs topology of fake logical CPUs.

    :param directory: Directory standing for the kernel CPU directory.
    :param cores: Package and core of every logical CPU.
    """
    for cpu, (package, core) in cores.items():
        topology = directory / f"cpu{cpu}" / "topology"
        topology.mkdir(parents=True)
        (topology / "physical_package_id").write_text(f"{package}\n")
        (topology / "core_id").write_text(f"{core}\n")


class TestParallelism:
    def test_keeps_the_first_logical_cpu_of_every_physical_core(
        self, monkeypatch, tmp_path
    ) -> None:
        write_topology(
            tmp_path, {0: (0, 0), 1: (0, 0), 2: (0, 1), 3: (0, 1), 4: (1, 0), 5: (1, 0)}
        )
        monkeypatch.setattr(cpus, "CPU_TOPOLOGY_DIRECTORY", tmp_path)
        monkeypatch.setattr(cpus.os, "sched_getaffinity", lambda pid: {5, 1, 3})

        assert cpus.physical_cpus() == [1, 3, 5]

    def test_accepts_one_process_per_physical_core_at_most(self, monkeypatch) -> None:
        monkeypatch.setattr(cpus, "physical_cpus", lambda: [0, 2])

        assert cpus.require_processes(2) == 2
        with pytest.raises(ValueError, match="at least one"):
            cpus.require_processes(0)
        with pytest.raises(ValueError, match="only 2 physical cores"):
            cpus.require_processes(3)

    def test_pins_the_worker_to_its_core_and_to_one_thread(self, monkeypatch) -> None:
        pinned = []
        monkeypatch.setattr(
            cpus.os, "sched_setaffinity", lambda pid, cpus: pinned.append(cpus)
        )

        class Reserved:
            def get(self) -> int:
                return 6

        cpus.pin_worker(Reserved())
        try:
            assert pinned == [{6}]
            assert all(pool["num_threads"] == 1 for pool in threadpool_info())
        finally:
            cpus._worker_thread_limits.pop().restore_original_limits()
