"""A Spend is the tokens and cost of model calls; spends add up, also by model."""

import pytest
from pydantic import ValidationError

from buckwheat.model.spend import Spend


def spent(tokens: int, usd: float | None) -> Spend:
    return Spend(input_tokens=tokens, cost_usd=usd)


def test_spends_add_their_tokens_and_their_cost() -> None:
    first = Spend(input_tokens=10, output_tokens=1, cost_usd=0.5)
    second = Spend(input_tokens=20, output_tokens=2, cost_usd=0.25)

    assert first + second == Spend(input_tokens=30, output_tokens=3, cost_usd=0.75)
    assert second + first == first + second


def test_a_spend_of_nothing_is_zero_and_changes_nothing_when_added() -> None:
    one = Spend(input_tokens=5, output_tokens=2, cost_usd=0.5)

    assert Spend() == Spend(input_tokens=0, output_tokens=0, cost_usd=0.0)
    assert Spend() + one == one
    assert one + Spend() == one


def test_a_sum_with_an_unknown_cost_is_unknown_on_either_side_but_keeps_the_tokens() -> None:
    known, unknown = spent(10, 0.5), spent(20, None)

    assert known + unknown == unknown + known == spent(30, None)
    assert unknown + unknown == spent(40, None)


def test_many_small_costs_add_up_without_visible_drift() -> None:
    total = sum([spent(1, 1.5e-6)] * 1000, Spend())

    assert total.cost_usd == pytest.approx(1.5e-3)


@pytest.mark.parametrize("field", ["input_tokens", "output_tokens", "cost_usd"])
def test_no_amount_can_be_negative(field: str) -> None:
    with pytest.raises(ValidationError, match=field):
        Spend.model_validate({field: -1})


@pytest.mark.parametrize("amount", [float("nan"), float("inf")])
def test_a_cost_is_a_finite_amount(amount: float) -> None:
    with pytest.raises(ValidationError, match="cost_usd"):
        Spend(cost_usd=amount)


@pytest.mark.parametrize("field", ["cache_read_input_tokens", "cache_write_input_tokens"])
def test_cache_counts_are_not_part_of_a_spend(field: str) -> None:
    with pytest.raises(ValidationError, match=field):
        Spend.model_validate({"input_tokens": 10, field: 1})
