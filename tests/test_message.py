"""Tests of Messages and their parts."""

import pytest
from pydantic import ValidationError

from buckwheat.message import Message, TextPart, ToolCallPart, ToolResultPart

CALL = ToolCallPart(tool_call_id="call-1", tool_name="add", arguments={"a": 2, "b": 3})
RESULT = ToolResultPart(tool_call_id="call-1", text="5")


def test_message_text_joins_its_parts() -> None:
    message = Message(role="assistant", parts=[TextPart(text="Hello"), TextPart(text=" there")])

    assert message.text == "Hello there"


def test_messages_with_tool_parts_survive_json_round_trip() -> None:
    call_message = Message(role="assistant", parts=[TextPart(text="Adding."), CALL])
    result_message = Message(role="tool", parts=[RESULT])

    for message in (call_message, result_message):
        assert Message.model_validate_json(message.model_dump_json()) == message


def test_a_message_is_loaded_with_the_part_each_type_tag_names() -> None:
    message = Message.model_validate(
        {
            "role": "assistant",
            "parts": [{"type": "text", "text": "Hi"}, CALL.model_dump()],
        }
    )

    assert message.parts == [TextPart(text="Hi"), CALL]


@pytest.mark.parametrize(
    ("part", "problem"),
    [
        ({"text": "Hi"}, "Unable to extract tag using discriminator 'type'"),
        ({"type": "image", "text": "Hi"}, "Input tag 'image' found using 'type' does not match"),
    ],
    ids=["no_tag", "unknown_tag"],
)
def test_a_part_without_a_known_type_tag_cannot_be_loaded(
    part: dict[str, str], problem: str
) -> None:
    with pytest.raises(ValidationError, match=rf"parts\.0\n\s+{problem}"):
        Message.model_validate({"role": "assistant", "parts": [part]})


def test_message_text_ignores_tool_parts() -> None:
    message = Message(role="assistant", parts=[TextPart(text="Adding."), CALL])

    assert message.text == "Adding."


@pytest.mark.parametrize("role", ["user", "tool"])
def test_a_tool_call_is_only_allowed_in_an_assistant_message(role: str) -> None:
    with pytest.raises(
        ValidationError, match="a tool_call part is only allowed in an assistant message"
    ):
        Message(role=role, parts=[CALL])  # type: ignore[arg-type]


@pytest.mark.parametrize("role", ["user", "assistant"])
def test_a_tool_result_is_only_allowed_in_a_tool_message(role: str) -> None:
    with pytest.raises(
        ValidationError, match="a tool_result part is only allowed in a tool message"
    ):
        Message(role=role, parts=[RESULT])  # type: ignore[arg-type]


def test_a_tool_message_holds_only_tool_results() -> None:
    with pytest.raises(ValidationError, match="a tool message holds only tool_result parts"):
        Message(role="tool", parts=[RESULT, TextPart(text="extra")])


def test_each_message_gets_its_own_id_unless_one_is_given() -> None:
    first = Message(role="user", parts=[TextPart(text="hi")])
    second = Message(role="user", parts=[TextPart(text="hi")])

    assert first.id
    assert first.id != second.id
    assert Message(id="m1", role="user", parts=[TextPart(text="hi")]).id == "m1"
