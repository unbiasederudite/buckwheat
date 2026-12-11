"""Tests of Messages and their parts."""

import pytest
from pydantic import ValidationError

from buckwheat.messages import Message, TextPart, ToolCallPart, ToolResultPart

CALL = ToolCallPart(tool_call_id="call-1", tool_name="add", arguments={"a": 2, "b": 3})
RESULT = ToolResultPart(tool_call_id="call-1", text="5")


def test_message_survives_json_round_trip() -> None:
    message = Message(
        role="assistant",
        parts=[TextPart(text="Hello!")],
    )

    restored = Message.model_validate_json(message.model_dump_json())

    assert restored == message


def test_message_text_joins_its_parts() -> None:
    message = Message(role="assistant", parts=[TextPart(text="Hello"), TextPart(text=" there")])

    assert message.text == "Hello there"


def test_messages_with_tool_parts_survive_json_round_trip() -> None:
    call_message = Message(role="assistant", parts=[TextPart(text="Adding."), CALL])
    result_message = Message(role="tool", parts=[RESULT])

    for message in (call_message, result_message):
        assert Message.model_validate_json(message.model_dump_json()) == message


def test_each_part_is_dumped_with_its_type() -> None:
    message = Message(role="assistant", parts=[TextPart(text="Hi"), CALL])

    parts = message.model_dump()["parts"]

    assert [part["type"] for part in parts] == ["text", "tool_call"]


def test_message_text_ignores_tool_parts() -> None:
    message = Message(role="assistant", parts=[TextPart(text="Adding."), CALL])

    assert message.text == "Adding."


def test_a_tool_result_may_report_an_error() -> None:
    assert ToolResultPart(tool_call_id="call-1", text="boom", is_error=True).is_error
    assert not RESULT.is_error


@pytest.mark.parametrize("role", ["user", "tool"])
def test_a_tool_call_is_only_allowed_in_an_assistant_message(role: str) -> None:
    with pytest.raises(ValidationError, match="tool_call"):
        Message(role=role, parts=[CALL])  # type: ignore[arg-type]


@pytest.mark.parametrize("role", ["user", "assistant"])
def test_a_tool_result_is_only_allowed_in_a_tool_message(role: str) -> None:
    with pytest.raises(ValidationError, match="tool_result"):
        Message(role=role, parts=[RESULT])  # type: ignore[arg-type]


def test_a_tool_message_holds_only_tool_results() -> None:
    with pytest.raises(ValidationError, match="only tool_result"):
        Message(role="tool", parts=[RESULT, TextPart(text="extra")])


def test_each_message_gets_its_own_id_unless_one_is_given() -> None:
    first = Message(role="user", parts=[TextPart(text="hi")])
    second = Message(role="user", parts=[TextPart(text="hi")])

    assert first.id
    assert first.id != second.id
    assert Message(id="m1", role="user", parts=[TextPart(text="hi")]).id == "m1"


def test_a_message_without_an_id_value_is_rejected() -> None:
    with pytest.raises(ValidationError, match="id"):
        Message(id=None, role="user", parts=[])  # type: ignore[arg-type]
