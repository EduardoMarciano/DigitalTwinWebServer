"""Physical cores available to the training and the pinning of each worker to one."""

from __future__ import annotations

import os
from multiprocessing.queues import Queue
from pathlib import Path

from threadpoolctl import threadpool_limits

# Directory where the kernel exposes the topology of every logical CPU.
CPU_TOPOLOGY_DIRECTORY = Path("/sys/devices/system/cpu")

# Thread limit of the worker, kept alive for as long as the process runs.
_worker_thread_limits: list[threadpool_limits] = []


def physical_cpus() -> list[int]:
    """Return one logical CPU of every physical core this process may run on.

    :return: list[int] produced by the operation.
    """
    chosen: dict[tuple[int, int], int] = {}
    for cpu in sorted(os.sched_getaffinity(0)):
        topology = CPU_TOPOLOGY_DIRECTORY / f"cpu{cpu}" / "topology"
        core = (
            int((topology / "physical_package_id").read_text()),
            int((topology / "core_id").read_text()),
        )
        chosen.setdefault(core, cpu)
    return sorted(chosen.values())


def require_processes(processes: int) -> int:
    """Return the process count after checking every process gets its own core.

    :param processes: Number of training processes requested.
    :return: int produced by the operation.
    """
    if processes < 1:
        raise ValueError("Processes must be at least one")
    available = len(physical_cpus())
    if processes > available:
        raise ValueError(
            f"{processes} processes requested, but only {available} physical cores are available"
        )
    return processes


def pin_worker(cpus: Queue) -> None:
    """Bind the worker to the next free core and to one numerical thread.

    :param cpus: Queue holding the logical CPU reserved for each worker.
    """
    os.sched_setaffinity(0, {cpus.get()})
    _worker_thread_limits.append(threadpool_limits(limits=1))
