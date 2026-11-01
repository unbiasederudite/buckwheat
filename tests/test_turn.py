import pytest

from agent.cost import Cost
from agent.messages import Message, TextPart
from agent.turn import Turn
from agent.usage import Usage


def make_turn(cost: Cost) -> Turn:
    return Turn(
        agent_name="helper",
        model_name="small",
        user_message=Message(role="user", parts=[TextPart(text="hi")]),
        response_messages=[Message(role="assistant", parts=[TextPart(text="hello")])],
        usage=Usage(input_tokens=10, output_tokens=5),
        cost=cost,
    )


@pytest.mark.parametrize(
    "cost",
    [Cost(input_usd=1.5e-06, output_usd=3e-06), Cost(input_usd=None, output_usd=None), Cost()],
    ids=["priced", "unknown", "zero"],
)
def test_a_turn_survives_a_json_round_trip_with_its_cost(cost: Cost) -> None:
    turn = make_turn(cost)

    assert Turn.model_validate_json(turn.model_dump_json()) == turn
