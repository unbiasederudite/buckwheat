"""The Messages keep their ids when they are converted to LangChain messages and back."""

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from buckwheat.agents.langchain_adapter.langchain_messages import (
    from_langchain_message,
    to_langchain_messages,
)
from buckwheat.message import Message, TextPart, ToolCallPart, ToolResultPart


def tool_message(*results: ToolResultPart) -> Message:
    return Message(id="m3", role="tool", parts=list(results))


def test_a_user_and_an_assistant_message_keep_their_ids() -> None:
    user = Message(id="m1", role="user", parts=[TextPart(text="hi")])
    call = ToolCallPart(tool_call_id="c1", tool_name="add", arguments={"a": 1})
    assistant = Message(id="m2", role="assistant", parts=[call])

    [human] = to_langchain_messages(user)
    [ai] = to_langchain_messages(assistant)

    assert (human.id, ai.id) == ("m1", "m2")
    assert isinstance(human, HumanMessage)
    assert isinstance(ai, AIMessage)


def test_a_stored_assistant_message_carries_no_usage_and_no_model_name() -> None:
    assistant = Message(id="m2", role="assistant", parts=[TextPart(text="hello")])

    [ai] = to_langchain_messages(assistant)

    assert isinstance(ai, AIMessage)
    assert ai.usage_metadata is None
    assert ai.response_metadata == {}


def test_a_tool_message_with_one_result_keeps_its_id() -> None:
    [converted] = to_langchain_messages(tool_message(ToolResultPart(tool_call_id="c1", text="2")))

    assert isinstance(converted, ToolMessage)
    assert converted.id == "m3"


def test_the_results_of_a_tool_message_get_distinct_ids_that_start_with_its_own() -> None:
    results = [ToolResultPart(tool_call_id=f"c{number}", text="ok") for number in range(3)]

    converted = to_langchain_messages(tool_message(*results))

    assert [message.id for message in converted] == ["m3", "m3:1", "m3:2"]
    assert [m.tool_call_id for m in converted if isinstance(m, ToolMessage)] == ["c0", "c1", "c2"]


def test_every_kind_of_message_keeps_its_id_through_a_round_trip() -> None:
    call = ToolCallPart(tool_call_id="c1", tool_name="add", arguments={"a": 1})
    messages = [
        Message(id="m1", role="user", parts=[TextPart(text="hi")]),
        Message(id="m2", role="assistant", parts=[TextPart(text="one moment"), call]),
        tool_message(ToolResultPart(tool_call_id="c1", text="2", is_error=True)),
    ]

    converted = [
        from_langchain_message(item)
        for message in messages
        for item in to_langchain_messages(message)
    ]

    assert converted == messages


def test_a_message_without_an_id_gets_a_new_one_in_the_format_of_the_package() -> None:
    kinds = [
        HumanMessage(content="hi"),
        AIMessage(content="hello"),
        ToolMessage(content="2", tool_call_id="c1"),
    ]
    for message in kinds:
        message.id = None  # LangChain gives new messages an id; a graph may remove it

    ids = [from_langchain_message(message).id for message in kinds]

    assert len(set(ids)) == 3
    assert all(len(message_id) == 32 and "-" not in message_id for message_id in ids)
