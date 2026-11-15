import math

import numpy as np
import pytest

from machineLearning.models.search_space import (
    Choice,
    IntegerLogUniform,
    IntegerUniform,
    LogUniform,
)


def draws(distribution, count=20000):
    random = np.random.RandomState(312)
    return [distribution.sample(random) for _ in range(count)]


def test_log_uniform_gives_each_decade_the_same_share():
    drawn = draws(LogUniform(1e-6, 1e8))
    assert all(isinstance(value, float) for value in drawn)
    values = np.array(drawn)
    assert values.min() >= 1e-6 and values.max() <= 1e8
    shares = np.histogram(np.log10(values), bins=14, range=(-6, 8))[0] / len(values)
    assert shares == pytest.approx([1 / 14] * 14, abs=0.01)
    assert LogUniform(1e-6, 1e8).size is None


def test_integer_uniform_covers_every_integer_of_the_range():
    values = draws(IntegerUniform(2, 10), 2000)
    assert set(values) == set(range(2, 11))
    assert all(type(value) is int for value in values)
    assert IntegerUniform(2, 10).size == 9


def test_integer_log_uniform_rounds_a_draw_uniform_in_the_logarithm():
    drawn = draws(IntegerLogUniform(1, 1024))
    assert all(type(value) is int for value in drawn)
    values = np.array(drawn)
    assert values.min() == 1 and values.max() <= 1024
    assert np.mean(values <= 9) == pytest.approx(
        math.log(9.5) / math.log(1024), abs=0.01
    )
    assert np.mean(values >= 100) == pytest.approx(
        1 - math.log(99.5) / math.log(1024), abs=0.01
    )
    assert IntegerLogUniform(1, 1024).size == 1024


def test_choice_draws_each_value_with_the_same_probability():
    values = draws(Choice(("relu", "tanh", "logistic")), 3000)
    counts = {value: values.count(value) / len(values) for value in set(values)}
    expected = dict.fromkeys(("relu", "tanh", "logistic"), 1 / 3)
    assert counts == pytest.approx(expected, abs=0.03)
    assert Choice(((64, 32), (16, 8))).size == 2


@pytest.mark.parametrize(
    "build",
    [
        lambda: LogUniform(0.0, 1.0),
        lambda: LogUniform(1.0, 1.0),
        lambda: LogUniform(1.0, math.inf),
        lambda: IntegerUniform(5, 5),
        lambda: IntegerLogUniform(0, 10),
        lambda: IntegerLogUniform(10, 3),
        lambda: Choice(()),
        lambda: Choice(("a", "a")),
    ],
)
def test_distributions_refuse_empty_or_invalid_ranges(build):
    with pytest.raises(ValueError):
        build()


def test_the_same_seed_draws_the_same_values():
    distribution = LogUniform(1e-5, 10.0)
    assert draws(distribution, 50) == draws(distribution, 50)
