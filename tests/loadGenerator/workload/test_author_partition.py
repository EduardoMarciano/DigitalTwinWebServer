from __future__ import annotations

from types import SimpleNamespace

import pytest

from ..locust_stubs import (
    author_partition,
    configure_author_partition,
    locustfile,
    worker_runner,
)

AuthorPartition = author_partition.AuthorPartition


class TestAuthorPartition:
    """Each worker walks its own interleaved slice, derived without shared memory."""

    @pytest.fixture(autouse=True)
    def _restore_author_id_partition(self):
        yield
        configure_author_partition()

    def test_reuses_author_ids_cyclically(self) -> None:
        configure_author_partition()

        observed = [AuthorPartition.next_author_id() for _ in range(1001)]

        assert observed[:2] == [1, 2]
        assert observed[-2:] == [1000, 1]

    def test_configure_restarts_the_sequence_already_partitioned(self) -> None:
        configure_author_partition()
        AuthorPartition.next_author_id()

        AuthorPartition.configure(2, 4)

        assert [AuthorPartition.next_author_id() for _ in range(3)] == [3, 7, 11]

    def test_an_unconfigured_partition_refuses_to_hand_out_authors(self) -> None:
        AuthorPartition.sequence = None

        with pytest.raises(RuntimeError):
            AuthorPartition.next_author_id()

    @pytest.mark.parametrize("worker_index", [-1, 4])
    def test_refuses_a_worker_index_outside_the_processes(self, worker_index) -> None:
        with pytest.raises(ValueError, match="outside 0..3"):
            AuthorPartition.configure(worker_index, 4)

    @pytest.mark.parametrize("processes", [1, 2, 4])
    def test_partitions_author_ids_across_processes(self, processes) -> None:
        user_count = 512
        observed: list[int] = []
        for worker_index in range(processes):
            environment = SimpleNamespace(
                runner=worker_runner(worker_index),
                parsed_options=SimpleNamespace(processes=processes),
            )
            locustfile.configure_author_id_partition(environment)
            observed.extend(
                AuthorPartition.next_author_id() for _ in range(user_count // processes)
            )

        assert len(observed) == user_count
        assert len(set(observed)) == user_count
        assert set(observed) == set(range(1, user_count + 1))

    def test_the_master_creates_no_user_and_leaves_the_partition_alone(self) -> None:
        AuthorPartition.configure(2, 4)
        environment = SimpleNamespace(
            runner=SimpleNamespace(), parsed_options=SimpleNamespace(processes=4)
        )

        locustfile.configure_author_id_partition(environment)

        assert (AuthorPartition.offset, AuthorPartition.stride) == (2, 4)
