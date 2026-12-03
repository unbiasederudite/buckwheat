"""Tests of Cost sums and validation."""

import pytest
from pydantic import ValidationError

from buckwheat.cost import Cost


def test_known_costs_add() -> None:
    assert Cost(usd=0.5) + Cost(usd=0.125) == Cost(usd=0.625)


def test_a_sum_with_an_unknown_cost_is_unknown_whichever_side_it_is_on() -> None:
    known = Cost(usd=0.5)
    unknown = Cost(usd=None)

    assert known + unknown == unknown
    assert unknown + known == unknown
    assert unknown + unknown == unknown


def test_the_default_cost_is_zero_and_changes_nothing_when_added() -> None:
    cost = Cost(usd=0.5)

    assert Cost() == Cost(usd=0.0)
    assert Cost() + cost == cost
    assert cost + Cost() == cost


def test_adding_costs_does_not_depend_on_the_order() -> None:
    assert Cost(usd=0.5) + Cost(usd=0.25) == Cost(usd=0.25) + Cost(usd=0.5)


def test_one_unknown_cost_makes_a_whole_sum_unknown() -> None:
    costs = [Cost(usd=0.5)] * 5 + [Cost(usd=None)]

    assert sum(costs, Cost()) == Cost(usd=None)


def test_many_small_costs_add_up_without_visible_drift() -> None:
    total = sum([Cost(usd=1.5e-6)] * 1000, Cost())

    assert total.usd == pytest.approx(1.5e-3)


@pytest.mark.parametrize("amount", [-0.01, float("nan")])
def test_an_amount_cannot_be_negative_or_not_a_number(amount: float) -> None:
    with pytest.raises(ValidationError):
        Cost(usd=amount)
