"""Tests of the Turn: its totals, its JSON form, whether it failed and its context tokens."""

import pytest

from buckwheat.message import Message, TextPart
from buckwheat.model.model_call import ModelCall
from buckwheat.model.spend import Spend
from buckwheat.turn import Turn
from fakes import call_of, make_turn, said, tokens


@pytest.mark.parametrize(
    "cost_usd",
    [4.5e-06, None, 0.0],
    ids=["priced", "unknown", "zero"],
)
def test_a_turn_survives_a_json_round_trip_with_its_cost(cost_usd: float | None) -> None:
    turn = make_turn(cost_usd=cost_usd)

    assert Turn.model_validate_json(turn.model_dump_json()) == turn


def call(model_id: str, tokens_in: int, tokens_out: int, usd: float) -> ModelCall:
    spend = Spend(input_tokens=tokens_in, output_tokens=tokens_out, cost_usd=usd)
    return ModelCall(model_id=model_id, spend=spend, message_id="reply")


def two_model_turn() -> Turn:
    return Turn(
        id="t1",
        agent_name="helper",
        user_message=Message(role="user", parts=[TextPart(text="hi")]),
        response_messages=[],
        model_calls=[
            call("openai/gpt-4o-mini", 10, 1, 3.0),
            call("openai/gpt-4o", 20, 2, 30.0),
        ],
    )


def test_a_turns_totals_come_from_its_model_calls() -> None:
    turn = two_model_turn()

    assert tokens(turn.spend) == (30, 3)
    assert turn.spend.cost_usd == 33.0


def test_a_turn_without_answers_has_zero_totals() -> None:
    turn = make_turn().model_copy(update={"model_calls": []})

    assert tokens(turn.spend) == (0, 0)
    assert turn.spend.cost_usd == 0.0


def test_a_turn_needs_only_its_agent_and_user_message() -> None:
    user_message = Message(role="user", parts=[TextPart(text="Hi")])

    turn = Turn(agent_name="helper", user_message=user_message)

    assert turn.id
    assert turn.id != Turn(agent_name="helper", user_message=user_message).id
    assert Turn(id="t1", agent_name="helper", user_message=user_message).id == "t1"
    assert turn.response_messages == []
    assert turn.model_calls == []


def test_a_turn_without_a_response_has_failed() -> None:
    assert not make_turn().is_failed
    assert make_turn().model_copy(update={"response_messages": []}).is_failed


def test_a_turn_reads_the_first_reply_after_its_last_tool_result_and_all_replies_wrote() -> None:
    turn = make_turn().model_copy(
        update={
            "response_messages": [
                said("asks"),
                said("t1", "tool"),
                said("draft"),
                said("final"),
                said("footer written in code"),
            ],
            "model_calls": [
                call_of("asks", 100, 20),
                call_of("check", 5, 1),
                call_of("draft", 900, 150),
                call_of("final", 200, 120),
            ],
        }
    )

    assert turn.context_input_tokens == 880  # 900 read, of which 20 are its own earlier reply.
    assert turn.context_output_tokens == 290  # Every reply: 20 + 150 + 120.


def test_a_turn_without_a_reply_from_a_model_has_no_context_tokens() -> None:
    turn = make_turn().model_copy(
        update={"response_messages": [said("mine")], "model_calls": [call_of("check", 5, 1)]}
    )

    assert turn.context_input_tokens is None
    assert turn.context_output_tokens == 0


def test_without_a_reply_after_the_last_tool_result_the_closest_one_before_it_is_read() -> None:
    turn = make_turn().model_copy(
        update={
            "response_messages": [said("draft"), said("asks"), said("t1", "tool")],
            "model_calls": [call_of("draft", 500, 50), call_of("asks", 900, 40)],
        }
    )

    assert turn.context_output_tokens == 90
    assert turn.context_input_tokens == 850  # 900 + 40 read and written, less 90 of replies.


def test_reasoning_tokens_are_not_part_of_the_context_the_replies_write() -> None:
    first = ModelCall(
        model_id="a",
        message_id="asks",
        spend=Spend(input_tokens=100, output_tokens=20, reasoning_tokens=50),
    )
    second = ModelCall(
        model_id="a",
        message_id="final",
        spend=Spend(input_tokens=130, output_tokens=10, reasoning_tokens=5),
    )
    turn = make_turn().model_copy(
        update={
            "response_messages": [said("asks"), said("t1", "tool"), said("final")],
            "model_calls": [first, second],
        }
    )

    assert turn.context_output_tokens == 30
    assert turn.context_input_tokens == 110  # 130 read, of which 20 are the first reply
