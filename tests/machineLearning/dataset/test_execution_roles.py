"""Frozen per-configuration assignment of regular runs to their split."""

from __future__ import annotations

from collections import Counter

import pytest

from machineLearning.dataset import (
    held_out_validation_execution,
    regular_roles,
    regular_split,
)
from utils.constants import REGULAR_EXECUTION_NUMBERS
from machineLearning.configuration import (
    HELD_OUT_VALIDATION_ASSIGNMENT,
    REGULAR_SPLIT_ASSIGNMENT,
)

# Configurations one execution takes a role in, once the 54 do not divide by eight.
BALANCED_COUNTS = [6, 6, 7, 7, 7, 7, 7, 7]

# Roles a single execution is allowed to be short of, over the three role columns.
MAXIMUM_DEFICITS_PER_EXECUTION = 1


def role_counts(roles: dict[str, int]) -> list[int]:
    """Count the configurations each execution takes one role for.

    :param roles: Execution assigned the role, by configuration.
    :return: list[int] produced by the operation.
    """
    counted = Counter(roles.values())
    return [counted[execution] for execution in REGULAR_EXECUTION_NUMBERS]


class TestCompleteCampaign:
    def test_gives_every_configuration_six_train_one_validation_one_test(self) -> None:
        for scenario_id in REGULAR_SPLIT_ASSIGNMENT:
            splits = Counter(
                regular_split(scenario_id, execution_number)
                for execution_number in REGULAR_EXECUTION_NUMBERS
            )

            assert splits == {"train": 6, "validation": 1, "test": 1}

    def test_never_selects_and_scores_on_the_same_execution(self) -> None:
        assert all(
            validation != test for validation, test in REGULAR_SPLIT_ASSIGNMENT.values()
        )

    def test_spreads_every_role_evenly_over_the_executions(self) -> None:
        test = {s: roles[1] for s, roles in REGULAR_SPLIT_ASSIGNMENT.items()}
        validation = {s: roles[0] for s, roles in REGULAR_SPLIT_ASSIGNMENT.items()}

        assert sorted(role_counts(test)) == BALANCED_COUNTS
        assert sorted(role_counts(validation)) == BALANCED_COUNTS
        assert sorted(role_counts(HELD_OUT_VALIDATION_ASSIGNMENT)) == BALANCED_COUNTS

    def test_leaves_no_execution_short_in_more_than_one_role(self) -> None:
        columns = [
            role_counts({s: roles[1] for s, roles in REGULAR_SPLIT_ASSIGNMENT.items()}),
            role_counts({s: roles[0] for s, roles in REGULAR_SPLIT_ASSIGNMENT.items()}),
            role_counts(HELD_OUT_VALIDATION_ASSIGNMENT),
        ]

        deficits = [sum(count == 6 for count in roles) for roles in zip(*columns)]

        assert max(deficits) <= MAXIMUM_DEFICITS_PER_EXECUTION


class TestReducedCampaign:
    def test_halves_the_configurations_between_two_collected_executions(self) -> None:
        campaign = (1, 6)

        test = Counter(
            regular_roles(scenario_id, campaign)[1]
            for scenario_id in REGULAR_SPLIT_ASSIGNMENT
        )
        held_out = Counter(
            held_out_validation_execution(scenario_id, campaign)
            for scenario_id in REGULAR_SPLIT_ASSIGNMENT
        )

        assert sorted(test.values()) == [27, 27]
        assert sorted(held_out.values()) == [27, 27]

    def test_spares_no_validation_when_two_executions_were_collected(self) -> None:
        assert all(
            regular_roles(scenario_id, (1, 6))[0] is None
            for scenario_id in REGULAR_SPLIT_ASSIGNMENT
        )

    def test_thirds_the_configurations_between_three_collected_executions(self) -> None:
        campaign = (1, 3, 6)

        splits = Counter(
            (regular_split(scenario_id, execution_number, campaign), execution_number)
            for scenario_id in REGULAR_SPLIT_ASSIGNMENT
            for execution_number in campaign
        )

        assert set(splits.values()) == {18}

    def test_trains_on_the_only_execution_a_campaign_collected(self) -> None:
        assert regular_split("s_01", 4, (4,)) == "train"
        assert regular_roles("s_01", (4,)) == (None, None)


class TestRejectedInput:
    @pytest.mark.parametrize(
        ("scenario_id", "execution_number", "message"),
        [
            ("g_01", 1, "scenario_id"),
            ("s_55", 1, "scenario_id"),
            ("s_01", 9, "execution_number"),
        ],
    )
    def test_rejects_invalid_regular_split_inputs(
        self, scenario_id, execution_number, message
    ) -> None:
        with pytest.raises(ValueError, match=message):
            regular_split(scenario_id, execution_number)
