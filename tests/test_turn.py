import pytest

from agent.cost import Cost
from agent.turn import Turn
from fakes import make_turn


@pytest.mark.parametrize(
    "cost",
    [Cost(input_usd=1.5e-06, output_usd=3e-06), Cost(input_usd=None, output_usd=None), Cost()],
    ids=["priced", "unknown", "zero"],
)
def test_a_turn_survives_a_json_round_trip_with_its_cost(cost: Cost) -> None:
    turn = make_turn(cost=cost)

    assert Turn.model_validate_json(turn.model_dump_json()) == turn
