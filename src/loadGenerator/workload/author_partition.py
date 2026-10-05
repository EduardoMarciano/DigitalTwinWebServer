"""Slice of the initial authors and of the population this process is responsible for."""

from itertools import cycle
from typing import Iterator

from utils.constants import INITIAL_AUTHOR_COUNT


class AuthorPartition:
    """Interleaved slice a worker walks, so no two processes share an author."""

    # Position of this process among the load-generator processes.
    offset = 0
    # Number of load-generator processes walking the authors together.
    stride = 1
    # Authors this process hands out, built by configure once the slice is known.
    sequence: Iterator[int] | None = None

    @classmethod
    def configure(cls, worker_index: int, processes: int) -> None:
        """Give this worker a slice of the authors no other worker touches.

        :param worker_index: Index the master assigned this worker.
        :param processes: Number of workers walking the authors together.
        """
        if not 0 <= worker_index < processes:
            raise ValueError(
                f"Worker index {worker_index} is outside 0..{processes - 1}"
            )
        cls.offset = worker_index
        cls.stride = processes
        cls.sequence = cycle(
            range(1 + cls.offset, INITIAL_AUTHOR_COUNT + 1, cls.stride)
        )

    @classmethod
    def next_author_id(cls) -> int:
        """Return the next author id of the slice the init event configured.

        :return: int produced by the operation.
        """
        if cls.sequence is None:
            raise RuntimeError(
                "The author partition was not configured by the init event."
            )
        return next(cls.sequence)

    @classmethod
    def user_index(cls, position: int) -> int:
        """Place a local position inside the population every process shares.

        Interleaving, and not contiguous blocks, is what keeps the working set
        equal to the one a single process would touch.

        :param position: Position this process handed to the user.
        :return: int produced by the operation.
        """
        return position * cls.stride + cls.offset
