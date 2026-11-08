import pytest
from pydantic import ValidationError

from agent.cost import Cost


def test_known_costs_add_side_by_side() -> None:
    first = Cost(input_usd=0.5, output_usd=0.25)
    second = Cost(input_usd=0.125, output_usd=1.0)

    assert first + second == Cost(input_usd=0.625, output_usd=1.25)


def test_a_sum_with_an_unknown_cost_is_unknown_whichever_side_it_is_on() -> None:
    known = Cost(input_usd=0.5, output_usd=0.5)
    unknown = Cost(input_usd=None, output_usd=None)

    assert known + unknown == unknown
    assert unknown + known == unknown


def test_a_cost_is_unknown_per_side() -> None:
    only_input_known = Cost(input_usd=0.5, output_usd=None)

    total = only_input_known + Cost(input_usd=0.25, output_usd=0.25)

    assert total == Cost(input_usd=0.75, output_usd=None)


def test_the_default_cost_is_zero_and_changes_nothing_when_added() -> None:
    cost = Cost(input_usd=0.5, output_usd=0.25)

    assert Cost() == Cost(input_usd=0.0, output_usd=0.0)
    assert Cost() + cost == cost
    assert cost + Cost() == cost


def test_adding_costs_does_not_depend_on_the_order() -> None:
    first = Cost(input_usd=0.5, output_usd=0.25)
    second = Cost(input_usd=0.125, output_usd=1.0)

    assert first + second == second + first


def test_one_unknown_cost_makes_a_whole_sum_unknown() -> None:
    costs = [Cost(input_usd=0.5, output_usd=0.5)] * 5 + [Cost(input_usd=None, output_usd=None)]

    assert sum(costs, Cost()) == Cost(input_usd=None, output_usd=None)


def test_many_small_costs_add_up_without_visible_drift() -> None:
    total = sum([Cost(input_usd=1.5e-6, output_usd=6e-6)] * 1000, Cost())

    assert total.input_usd == pytest.approx(1.5e-3)
    assert total.output_usd == pytest.approx(6e-3)


@pytest.mark.parametrize("amount", [-0.01, float("nan")])
def test_an_amount_cannot_be_negative_or_not_a_number(amount: float) -> None:
    with pytest.raises(ValidationError):
        Cost(input_usd=amount)
    with pytest.raises(ValidationError):
        Cost(output_usd=amount)
