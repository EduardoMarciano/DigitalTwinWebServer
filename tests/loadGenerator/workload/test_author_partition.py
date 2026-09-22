from __future__ import annotations

from types import SimpleNamespace

import pytest

from ..locust_stubs import author_partition, configure_author_partition, locustfile

AuthorPartition = author_partition.AuthorPartition


class TestAuthorPartition:
    """Each process walks its own interleaved slice, derived without shared memory."""

    def test_reuses_author_ids_cyclically(self) -> None:
        configure_author_partition()

        observed = [AuthorPartition.next_author_id() for _ in range(1001)]

        assert observed[:2] == [1, 2]
        assert observed[-2:] == [1000, 1]

    @pytest.fixture(autouse=True)
    def _restore_author_id_partition(self):
        yield
        configure_author_partition()

    def test_configure_restarts_the_sequence_already_partitioned(self) -> None:
        # O init e o unico reset: se ele numerasse antes de aplicar offset e stride,
        # os quatro workers se sobreporiam e o working set cairia pela metade.
        configure_author_partition()
        AuthorPartition.next_author_id()
        environment = SimpleNamespace(
            runner=SimpleNamespace(worker_index=2),
            parsed_options=SimpleNamespace(processes=4),
        )

        AuthorPartition.configure(environment)

        assert [AuthorPartition.next_author_id() for _ in range(3)] == [3, 7, 11]

    def test_an_unconfigured_partition_refuses_to_hand_out_authors(self) -> None:
        # Sem o init, a fatia seria 1..1000 em todos os workers: o working set
        # cairia a um quarto e o hit ratio subiria sem nada falhar.
        AuthorPartition.sequence = None

        with pytest.raises(RuntimeError):
            AuthorPartition.next_author_id()

    @pytest.mark.parametrize("processes", [None, 1, 2, 4])
    def test_partitions_author_ids_across_processes(self, processes) -> None:
        user_count = 512
        observed: list[int] = []
        worker_count = processes or 1
        for worker_index in range(worker_count):
            environment = SimpleNamespace(
                runner=SimpleNamespace(worker_index=worker_index),
                parsed_options=SimpleNamespace(processes=processes),
            )
            locustfile.configure_author_id_partition(environment)
            observed.extend(
                AuthorPartition.next_author_id()
                for _ in range(user_count // worker_count)
            )

        assert len(observed) == user_count
        assert len(set(observed)) == user_count
        assert set(observed) == set(range(1, user_count + 1))

    def test_treats_a_negative_process_count_as_every_core(self, monkeypatch) -> None:
        monkeypatch.setattr(author_partition.os, "cpu_count", lambda: 8)
        environment = SimpleNamespace(
            runner=SimpleNamespace(worker_index=3),
            parsed_options=SimpleNamespace(processes=-1),
        )

        locustfile.configure_author_id_partition(environment)

        assert [AuthorPartition.next_author_id() for _ in range(3)] == [4, 12, 20]

    def test_falls_back_to_a_single_partition_without_a_runner(self) -> None:
        environment = SimpleNamespace(
            runner=None, parsed_options=SimpleNamespace(processes=None)
        )

        locustfile.configure_author_id_partition(environment)

        assert [AuthorPartition.next_author_id() for _ in range(3)] == [1, 2, 3]
