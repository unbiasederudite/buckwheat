"""Tests of the Turn: its totals, its JSON form and the completed Messages."""

import pytest

from buckwheat.cost import Cost
from buckwheat.messages import Message, TextPart
from buckwheat.spend import Spend
from buckwheat.turn import Turn, completed_messages
from buckwheat.usage import Usage
from fakes import make_turn


@pytest.mark.parametrize(
    "cost",
    [Cost(usd=4.5e-06), Cost(usd=None), Cost()],
    ids=["priced", "unknown", "zero"],
)
def test_a_turn_survives_a_json_round_trip_with_its_cost(cost: Cost) -> None:
    turn = make_turn(cost=cost)

    assert Turn.model_validate_json(turn.model_dump_json()) == turn


def two_model_turn() -> Turn:
    return Turn(
        turn_id="t1",
        requested_model_id="openai/gpt-4o-mini",
        user_message=Message(role="user", parts=[TextPart(text="hi")]),
        response_messages=[],
        spend={
            "openai/gpt-4o-mini": Spend(
                usage=Usage(input_tokens=10, output_tokens=1), cost=Cost(usd=3.0)
            ),
            "openai/gpt-4o": Spend(
                usage=Usage(input_tokens=20, output_tokens=2), cost=Cost(usd=30.0)
            ),
        },
    )


def test_a_turns_totals_and_answering_models_come_from_the_per_model_figures() -> None:
    turn = two_model_turn()

    assert turn.usage == Usage(input_tokens=30, output_tokens=3)
    assert turn.cost == Cost(usd=33.0)
    assert list(turn.spend) == ["openai/gpt-4o-mini", "openai/gpt-4o"]


def test_a_turn_without_answers_has_zero_totals() -> None:
    turn = make_turn().model_copy(update={"spend": {}})

    assert turn.usage == Usage()
    assert turn.cost == Cost()
    assert list(turn.spend) == []


def test_a_turn_survives_a_json_round_trip_with_several_models() -> None:
    turn = two_model_turn()

    assert Turn.model_validate_json(turn.model_dump_json()) == turn


def test_the_completed_messages_skip_failed_turns_and_keep_the_order() -> None:
    first = make_turn("first")
    broken = make_turn("broken").model_copy(
        update={"error_message": "Boom", "response_messages": []}
    )
    last = make_turn("last")

    messages = completed_messages([first, broken, last])

    assert [m.text for m in messages] == [
        "first",
        *[m.text for m in first.response_messages],
        "last",
        *[m.text for m in last.response_messages],
    ]
    assert completed_messages([]) == []
