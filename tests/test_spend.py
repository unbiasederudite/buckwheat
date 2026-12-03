"""Tests of Spend sums."""

from buckwheat.cost import Cost
from buckwheat.spend import Spend
from buckwheat.usage import Usage


def test_spends_add_their_usage_and_their_cost() -> None:
    first = Spend(usage=Usage(input_tokens=10, output_tokens=1), cost=Cost(usd=0.5))
    second = Spend(usage=Usage(input_tokens=20, output_tokens=2), cost=Cost(usd=0.25))

    assert first + second == Spend(
        usage=Usage(input_tokens=30, output_tokens=3), cost=Cost(usd=0.75)
    )


def test_a_spend_with_an_unknown_cost_makes_the_sum_unknown_but_keeps_the_tokens() -> None:
    known = Spend(usage=Usage(input_tokens=10), cost=Cost(usd=0.5))
    unknown = Spend(usage=Usage(input_tokens=20), cost=Cost(usd=None))

    total = known + unknown

    assert total.usage == Usage(input_tokens=30)
    assert total.cost == Cost(usd=None)
