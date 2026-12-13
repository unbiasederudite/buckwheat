"""A Conversation is what a Session holds: any compacted past, then the Turns."""

import pytest

from buckwheat.conversation import Compaction, Conversation
from buckwheat.message import Message, TextPart, ToolResultPart
from buckwheat.model.model_call import ModelCall
from buckwheat.model.spend import Spend
from buckwheat.turn import Turn
from fakes import make_turn, tokens

SUMMARY = Message(role="user", parts=[TextPart(text="they said hello")])
REPLACED = Spend(input_tokens=10, output_tokens=5, cost_usd=3.0)


def broken(text: str) -> Turn:
    return make_turn(text).model_copy(update={"response_messages": []})


def test_an_empty_history_has_nothing() -> None:
    conversation = Conversation()

    assert (conversation.compaction, conversation.turns, conversation.messages) == (None, [], [])
    assert (conversation.spend, conversation.context_size) == (Spend(), None)


def test_the_messages_are_those_of_the_completed_turns_in_order() -> None:
    conversation = Conversation(turns=[make_turn("first"), broken("broken"), make_turn("last")])

    assert [m.text for m in conversation.messages] == ["first", "re: first", "last", "re: last"]


def test_the_context_has_the_summary_before_the_messages_and_the_messages_do_not() -> None:
    conversation = Conversation(compaction=Compaction(summary=SUMMARY), turns=[make_turn("new")])

    assert [m.text for m in conversation.context] == ["they said hello", "new", "re: new"]
    assert [m.text for m in conversation.messages] == ["new", "re: new"]


def test_compacted_turns_without_a_summary_adds_no_message() -> None:
    conversation = Conversation(compaction=Compaction(spend=REPLACED), turns=[make_turn("new")])

    assert conversation.context == conversation.messages


def test_the_totals_include_what_the_replaced_turns_spent() -> None:
    conversation = Conversation(
        compaction=Compaction(spend=REPLACED),
        turns=[make_turn("a", cost_usd=1.0), make_turn("b", cost_usd=2.0)],
    )

    assert tokens(conversation.spend) == (12, 9)
    assert conversation.spend.cost_usd == 6.0
    assert conversation.spend == Spend(input_tokens=12, output_tokens=9, cost_usd=6.0)


def sized(text: str, tokens: int) -> Turn:
    spend = Spend(input_tokens=tokens, cost_usd=0.0)
    call = ModelCall(model_id="test/small", spend=spend, message_id=f"reply {text}")
    return make_turn(text).model_copy(update={"model_calls": [call]})


def test_the_context_size_is_that_of_the_last_turn_that_has_one() -> None:
    uncounted = make_turn("c").model_copy(update={"model_calls": []})

    assert Conversation(turns=[uncounted]).context_size is None
    assert Conversation(turns=[sized("a", 50), uncounted]).context_size == 50
    assert Conversation(turns=[sized("a", 50), sized("b", 70), uncounted]).context_size == 70
    assert Conversation(turns=[sized("a", 50), broken("b")]).context_size == 50


def call_of(message_id: str, tokens_in: int, tokens_out: int = 1) -> ModelCall:
    spend = Spend(input_tokens=tokens_in, output_tokens=tokens_out)
    return ModelCall(model_id="a", spend=spend, message_id=message_id)


def replied(message_id: str, *calls: ModelCall) -> Turn:
    reply = Message(id=message_id, role="assistant", parts=[TextPart(text="done")])
    return make_turn().model_copy(update={"response_messages": [reply], "model_calls": list(calls)})


def test_the_context_size_is_that_of_the_call_that_wrote_the_last_message() -> None:
    turn = replied("answer", call_of("router", 20), call_of("answer", 500), call_of("check", 30))

    assert Conversation(turns=[turn]).context_size == 501


def test_a_turn_whose_last_message_no_call_wrote_keeps_the_size_of_an_earlier_one() -> None:
    written_in_code = replied("mine", call_of("check", 30))

    assert Conversation(turns=[sized("a", 500), written_in_code]).context_size == 500
    assert Conversation(turns=[written_in_code]).context_size is None


def said(message_id: str, role: str = "assistant") -> Message:
    if role == "tool":
        result = ToolResultPart(tool_call_id="c1", text="5")
        return Message(id=message_id, role="tool", parts=[result])
    return Message(id=message_id, role="assistant", parts=[TextPart(text=message_id)])


def turn_of(messages: list[Message], *calls: ModelCall) -> Turn:
    return make_turn(messages[0].id).model_copy(
        update={"response_messages": messages, "model_calls": list(calls)}
    )


def test_the_context_size_is_the_first_replys_input_and_every_replys_output() -> None:
    turn = turn_of(
        [said("draft"), said("final")], call_of("draft", 500, 40), call_of("final", 20, 7)
    )

    assert Conversation(turns=[turn]).context_size == 547


def test_only_the_replies_after_the_last_tool_result_count() -> None:
    turn = turn_of(
        [said("asks"), said("t1", "tool"), said("draft"), said("final")],
        call_of("asks", 100),
        call_of("draft", 900, 40),
        call_of("final", 20, 7),
    )

    assert Conversation(turns=[turn]).context_size == 947


def test_a_reply_written_in_code_before_the_models_is_passed_over() -> None:
    turn = turn_of([said("mine"), said("final")], call_of("final", 800, 7))

    assert Conversation(turns=[turn]).context_size == 807


def test_a_message_added_in_code_after_the_reply_does_not_hide_the_size() -> None:
    turn = turn_of([said("final"), said("footer")], call_of("final", 800, 7))

    assert Conversation(turns=[turn]).context_size == 807


@pytest.mark.parametrize("answer", [[], [said("mine")]], ids=["tool_result", "code_reply"])
def test_without_a_reply_after_the_tool_result_the_one_that_asked_counts(
    answer: list[Message],
) -> None:
    turn = turn_of([said("asks"), said("t1", "tool"), *answer], call_of("asks", 600, 9))

    assert Conversation(turns=[sized("a", 500), turn]).context_size == 609


def test_an_empty_history_has_an_unknown_context_size() -> None:
    assert Conversation().context_size is None


def test_a_history_survives_a_json_round_trip() -> None:
    conversation = Conversation(
        compaction=Compaction(summary=SUMMARY, spend=REPLACED), turns=[make_turn()]
    )

    assert Conversation.model_validate_json(conversation.model_dump_json()) == conversation
