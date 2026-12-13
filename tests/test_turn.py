"""Tests of the Turn: its totals and its JSON form."""

import pytest
from pydantic import ValidationError

from buckwheat.message import Message, TextPart, ToolResultPart
from buckwheat.model.model_call import ModelCall
from buckwheat.model.spend import Spend
from buckwheat.turn import Turn
from fakes import by_model, make_turn, tokens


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


def test_a_turns_totals_and_answering_models_come_from_the_per_model_figures() -> None:
    turn = two_model_turn()

    assert tokens(turn.spend) == (30, 3)
    assert turn.spend.cost_usd == 33.0
    assert list(by_model(turn)) == ["openai/gpt-4o-mini", "openai/gpt-4o"]


def test_a_turn_without_answers_has_zero_totals() -> None:
    turn = make_turn().model_copy(update={"model_calls": []})

    assert tokens(turn.spend) == (0, 0)
    assert turn.spend.cost_usd == 0.0
    assert list(by_model(turn)) == []


def test_a_turn_survives_a_json_round_trip_with_several_models() -> None:
    turn = two_model_turn()

    assert Turn.model_validate_json(turn.model_dump_json()) == turn


def test_the_spend_adds_up_the_calls_of_each_model() -> None:
    turn = make_turn().model_copy(
        update={"model_calls": [call("a", 10, 1, 1.0), call("b", 5, 5, 2.0), call("a", 20, 2, 3.0)]}
    )

    assert by_model(turn) == {
        "a": Spend(input_tokens=30, output_tokens=3, cost_usd=4.0),
        "b": Spend(input_tokens=5, output_tokens=5, cost_usd=2.0),
    }


def test_a_turn_holds_no_error_text() -> None:
    fields = {**make_turn().model_dump(), "error_message": "Boom"}

    with pytest.raises(ValidationError, match="error_message"):
        Turn.model_validate(fields)


def test_a_turn_without_a_response_has_failed() -> None:
    assert not make_turn().is_failed
    assert make_turn().model_copy(update={"response_messages": []}).is_failed


def reply(message_id: str, role: str = "assistant") -> Message:
    if role == "tool":
        result = ToolResultPart(tool_call_id="c1", text="5")
        return Message(id=message_id, role="tool", parts=[result])
    return Message(id=message_id, role="assistant", parts=[TextPart(text=message_id)])


def reply_call(message_id: str, tokens_in: int, tokens_out: int) -> ModelCall:
    spend = Spend(input_tokens=tokens_in, output_tokens=tokens_out)
    return ModelCall(model_id="a", spend=spend, message_id=message_id)


def test_a_turn_reads_the_first_reply_after_its_last_tool_result_and_all_replies_wrote() -> None:
    turn = make_turn().model_copy(
        update={
            "response_messages": [
                reply("asks"),
                reply("t1", "tool"),
                reply("draft"),
                reply("final"),
                reply("footer written in code"),
            ],
            "model_calls": [
                reply_call("asks", 100, 20),
                reply_call("check", 5, 1),
                reply_call("draft", 900, 150),
                reply_call("final", 200, 120),
            ],
        }
    )

    assert turn.context_input_tokens == 880  # 900 read, of which 20 are its own earlier reply.
    assert turn.context_output_tokens == 290  # Every reply: 20 + 150 + 120.


def test_a_turn_without_a_reply_from_a_model_has_no_context_tokens() -> None:
    turn = make_turn().model_copy(
        update={"response_messages": [reply("mine")], "model_calls": [reply_call("check", 5, 1)]}
    )

    assert turn.context_input_tokens is None
    assert turn.context_output_tokens == 0


def test_without_a_reply_after_the_last_tool_result_the_closest_one_before_it_is_read() -> None:
    turn = make_turn().model_copy(
        update={
            "response_messages": [reply("draft"), reply("asks"), reply("t1", "tool")],
            "model_calls": [reply_call("draft", 500, 50), reply_call("asks", 900, 40)],
        }
    )

    assert turn.context_output_tokens == 90
    assert turn.context_input_tokens == 850  # 900 + 40 read and written, less 90 of replies.
