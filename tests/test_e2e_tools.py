"""End to end: a config file, a Session, a LangGraph Agent, real LiteLLM over HTTP, real Tools."""

import json
from collections.abc import Callable
from pathlib import Path

import pytest

from buckwheat.exceptions import NotAllowedError
from buckwheat.messages import Message, TextPart, ToolCallPart, ToolResultPart
from e2e_support import open_session, tool_agent
from scripted_provider import ScriptedProvider, text_reply, tool_reply

Scripted = Callable[..., ScriptedProvider]
ADD_2_3 = ("call_1", "add", '{"a": 2, "b": 3}')


def tool_messages(request: dict[str, object]) -> list[dict[str, object]]:
    messages = request["messages"]
    assert isinstance(messages, list)
    return [m for m in messages if m["role"] == "tool"]


async def test_a_tool_loop_runs_from_the_config_file_to_the_final_answer(
    tmp_path: Path, scripted: Scripted
) -> None:
    provider = scripted(tool_reply(ADD_2_3), text_reply("The sum is 5."))
    session = await open_session(tmp_path, provider)

    turn = await session.send_turn("What is 2 + 3?")

    assert turn.error_message is None
    assert turn.response_messages == [
        Message(
            role="assistant",
            parts=[
                ToolCallPart(tool_call_id="call_1", tool_name="add", arguments={"a": 2, "b": 3})
            ],
        ),
        Message(role="tool", parts=[ToolResultPart(tool_call_id="call_1", text="5")]),
        Message(role="assistant", parts=[TextPart(text="The sum is 5.")]),
    ]
    assert turn.offered_tool_names == ["add", "greet"]
    assert turn.requested_model_id == "openai/gpt-4o-mini"
    assert provider.unscripted_requests == 0


async def test_the_model_is_offered_the_tools_with_their_schemas_and_sees_the_result(
    tmp_path: Path, scripted: Scripted
) -> None:
    provider = scripted(tool_reply(ADD_2_3), text_reply("The sum is 5."))
    session = await open_session(tmp_path, provider)

    await session.send_turn("What is 2 + 3?")

    first, second = provider.requests
    assert [tool["function"]["name"] for tool in first["tools"]] == ["add", "greet"]
    add_schema = first["tools"][0]["function"]
    assert add_schema["description"] == "Add two numbers."
    assert set(add_schema["parameters"]["properties"]) == {"a", "b"}
    assert [m["role"] for m in second["messages"]] == ["system", "user", "assistant", "tool"]
    assert second["messages"][0]["content"] == "Use the tools when they help."
    assert second["messages"][2]["tool_calls"][0]["id"] == "call_1"
    assert json.loads(second["messages"][2]["tool_calls"][0]["function"]["arguments"]) == {
        "a": 2,
        "b": 3,
    }
    assert tool_messages(second) == [{"role": "tool", "tool_call_id": "call_1", "content": "5"}]


async def test_a_long_tool_result_reaches_the_model_and_the_history_cut_and_marked(
    tmp_path: Path, scripted: Scripted
) -> None:
    call = ("call_1", "repeat", '{"text": "ab", "times": 100}')
    provider = scripted(tool_reply(call), text_reply("Too long."))
    agents = {"assistant": tool_agent(["repeat"])}
    session = await open_session(
        tmp_path, provider, agents=agents, tool_fields={"repeat": {"max_result_chars": 10}}
    )

    turn = await session.send_turn("Repeat it")

    sent = str(tool_messages(provider.requests[1])[0]["content"])
    assert sent.startswith("ababababab\n[truncated: showing 10 of 200 characters")
    stored = turn.response_messages[1].parts[0]
    assert stored.type == "tool_result"
    assert stored.text == sent


async def test_a_tool_that_takes_too_long_is_reported_to_the_model_and_the_turn_goes_on(
    tmp_path: Path, scripted: Scripted
) -> None:
    call = ("call_1", "sleep_async", '{"seconds": 5}')
    provider = scripted(tool_reply(call), text_reply("It was too slow."))
    agents = {"assistant": tool_agent(["sleep_async"])}
    session = await open_session(
        tmp_path, provider, agents=agents, tool_fields={"sleep_async": {"timeout": 0.05}}
    )

    turn = await session.send_turn("Sleep")

    assert tool_messages(provider.requests[1])[0]["content"] == (
        "ToolFailedError: Cannot run tool: timed out after 0.05 seconds"
    )
    result = turn.response_messages[1].parts[0]
    assert result.type == "tool_result"
    assert result.is_error
    assert turn.response_messages[-1].text == "It was too slow."


async def test_a_turn_adds_up_the_spend_of_every_model_call_in_its_loop(
    tmp_path: Path, scripted: Scripted
) -> None:
    provider = scripted(
        tool_reply(ADD_2_3, prompt_tokens=20, completion_tokens=5),
        text_reply("The sum is 5.", prompt_tokens=30, completion_tokens=6),
    )
    session = await open_session(tmp_path, provider)

    turn = await session.send_turn("What is 2 + 3?")

    [(answered_model_id, spend)] = turn.spend.items()
    assert answered_model_id == "gpt-4o-mini-2024-07-18"
    assert (spend.usage.input_tokens, spend.usage.output_tokens) == (50, 11)
    assert spend.cost.usd is not None
    assert spend.cost.usd > 0
    assert await session.usage() == turn.usage
    assert await session.cost() == turn.cost


async def test_the_next_turn_sends_the_earlier_tool_exchange_back_to_the_model(
    tmp_path: Path, scripted: Scripted
) -> None:
    provider = scripted(tool_reply(ADD_2_3), text_reply("The sum is 5."), text_reply("It was 5."))
    session = await open_session(tmp_path, provider)
    await session.send_turn("What is 2 + 3?")

    await session.send_turn("What was the result?")

    third = provider.requests[2]
    assert [m["role"] for m in third["messages"]] == [
        "system",
        "user",
        "assistant",
        "tool",
        "assistant",
        "user",
    ]
    assert third["messages"][-1]["content"] == "What was the result?"
    assert tool_messages(third)[0]["content"] == "5"
    assert third["messages"][4]["content"] == "The sum is 5."


async def test_parallel_tool_calls_in_one_reply_all_run_and_answer_in_order(
    tmp_path: Path, scripted: Scripted
) -> None:
    provider = scripted(
        tool_reply(("c1", "add", '{"a": 1, "b": 2}'), ("c2", "add", '{"a": 3, "b": 4}')),
        text_reply("3 and 7"),
    )
    session = await open_session(tmp_path, provider)

    turn = await session.send_turn("Add 1+2 and 3+4")

    assert [message.role for message in turn.response_messages] == [
        "assistant",
        "tool",
        "tool",
        "assistant",
    ]
    results = [message.parts[0] for message in turn.response_messages[1:3]]
    assert [(part.tool_call_id, part.text) for part in results if part.type == "tool_result"] == [
        ("c1", "3"),
        ("c2", "7"),
    ]
    assert [m["tool_call_id"] for m in tool_messages(provider.requests[1])] == ["c1", "c2"]


async def test_a_second_tool_call_can_use_the_result_of_the_first(
    tmp_path: Path, scripted: Scripted
) -> None:
    provider = scripted(
        tool_reply(("c1", "add", '{"a": 2, "b": 3}')),
        tool_reply(("c2", "add", '{"a": 5, "b": 10}')),
        text_reply("15"),
    )
    session = await open_session(tmp_path, provider)

    turn = await session.send_turn("Add 2 and 3, then add 10 to the result")

    assert [message.role for message in turn.response_messages] == [
        "assistant",
        "tool",
        "assistant",
        "tool",
        "assistant",
    ]
    assert [m["content"] for m in tool_messages(provider.requests[2])] == ["5", "15"]
    assert len(turn.spend) == 1
    assert turn.usage.input_tokens == 21


async def test_a_tool_that_raises_gives_the_model_only_the_error_type_not_the_secret(
    tmp_path: Path, scripted: Scripted
) -> None:
    provider = scripted(
        tool_reply(("c1", "leaks_secret", "{}")), text_reply("The tool failed, sorry.")
    )
    session = await open_session(
        tmp_path, provider, agents={"assistant": tool_agent(["leaks_secret"])}
    )

    turn = await session.send_turn("Run the tool")

    assert turn.error_message is None
    result = turn.response_messages[1].parts[0]
    assert isinstance(result, ToolResultPart)
    assert result.is_error
    assert result.text == "ToolFailedError: Cannot run tool (Caused by RuntimeError)"
    assert "hunter2" not in turn.model_dump_json()
    assert "hunter2" not in json.dumps(provider.requests)
    assert turn.response_messages[-1].text == "The tool failed, sorry."


async def test_arguments_of_the_wrong_type_come_back_as_an_error_naming_the_field_not_the_value(
    tmp_path: Path, scripted: Scripted
) -> None:
    provider = scripted(
        tool_reply(("c1", "add", '{"a": "CANARY", "b": 1}')), text_reply("Let me fix that.")
    )
    session = await open_session(tmp_path, provider)

    turn = await session.send_turn("Add CANARY and 1")

    result = turn.response_messages[1].parts[0]
    assert isinstance(result, ToolResultPart)
    assert result.is_error
    assert "invalid arguments" in result.text
    assert "CANARY" not in result.text
    assert "a" in result.text.splitlines()[2].strip()
    assert turn.error_message is None


async def test_a_tool_the_model_invents_is_answered_with_an_error_and_the_turn_goes_on(
    tmp_path: Path, scripted: Scripted
) -> None:
    provider = scripted(tool_reply(("c1", "nope", "{}")), text_reply("I cannot do that."))
    session = await open_session(tmp_path, provider)

    turn = await session.send_turn("Use nope")

    result = turn.response_messages[1].parts[0]
    assert isinstance(result, ToolResultPart)
    assert result.is_error
    assert "nope" in result.text
    assert turn.response_messages[-1].text == "I cannot do that."
    assert turn.error_message is None


async def test_a_turn_can_offer_no_tools_or_other_tools_than_the_agents_defaults(
    tmp_path: Path, scripted: Scripted
) -> None:
    provider = scripted(text_reply("no tools"), text_reply("only greet"))
    session = await open_session(tmp_path, provider)

    none_turn = await session.send_turn("hi", offered_tool_names=[])
    greet_turn = await session.send_turn("hi again", offered_tool_names=["greet"])

    assert "tools" not in provider.requests[0]
    assert [t["function"]["name"] for t in provider.requests[1]["tools"]] == ["greet"]
    assert none_turn.offered_tool_names == []
    assert greet_turn.offered_tool_names == ["greet"]


async def test_a_tool_not_in_the_agents_defaults_can_be_chosen_for_one_turn_and_runs(
    tmp_path: Path, scripted: Scripted
) -> None:
    provider = scripted(tool_reply(("c1", "as_dict", "{}")), text_reply("done"))
    session = await open_session(tmp_path, provider)

    turn = await session.send_turn("Use as_dict", offered_tool_names=["as_dict"])

    result = turn.response_messages[1].parts[0]
    assert isinstance(result, ToolResultPart)
    assert json.loads(result.text) == {"sum": 5}


async def test_a_tool_the_agent_was_not_offered_this_turn_is_refused_even_if_configured(
    tmp_path: Path, scripted: Scripted
) -> None:
    provider = scripted(tool_reply(("c1", "as_dict", "{}")), text_reply("sorry"))
    session = await open_session(tmp_path, provider)

    turn = await session.send_turn("Use as_dict")

    result = turn.response_messages[1].parts[0]
    assert isinstance(result, ToolResultPart)
    assert result.is_error
    assert "as_dict" in result.text


async def test_non_ascii_text_survives_the_tool_arguments_the_result_and_the_next_request(
    tmp_path: Path, scripted: Scripted
) -> None:
    arguments = json.dumps({"name": "Zo\u00eb \U0001f642"})
    provider = scripted(tool_reply(("c1", "greet", arguments)), text_reply("Hello, Zo\u00eb"))
    session = await open_session(tmp_path, provider)

    turn = await session.send_turn("Greet Zo\u00eb")

    result = turn.response_messages[1].parts[0]
    assert isinstance(result, ToolResultPart)
    assert result.text == "Hello, Zo\u00eb \U0001f642"
    assert tool_messages(provider.requests[1])[0]["content"] == "Hello, Zo\u00eb \U0001f642"


async def test_an_async_tool_and_a_tool_returning_a_dict_run_in_the_same_loop(
    tmp_path: Path, scripted: Scripted
) -> None:
    provider = scripted(
        tool_reply(("c1", "add_async", '{"a": 4, "b": 5}'), ("c2", "as_dict", "{}")),
        text_reply("9 and a dict"),
    )
    session = await open_session(
        tmp_path, provider, agents={"assistant": tool_agent(["add_async", "as_dict"])}
    )

    turn = await session.send_turn("Use both")

    texts = [
        m.parts[0].text for m in turn.response_messages[1:3] if m.parts[0].type == "tool_result"
    ]
    assert texts == ["9", '{"sum":5}']


async def test_many_turns_keep_a_growing_history_in_order(
    tmp_path: Path, scripted: Scripted
) -> None:
    provider = scripted(*[text_reply(f"answer {i}") for i in range(15)])
    session = await open_session(tmp_path, provider, "plain")

    for i in range(15):
        await session.send_turn(f"question {i}")

    last = provider.requests[-1]["messages"]
    assert len(last) == 1 + 2 * 14 + 1
    assert [m["content"] for m in last[1:7]] == [
        "question 0",
        "answer 0",
        "question 1",
        "answer 1",
        "question 2",
        "answer 2",
    ]
    assert last[-1]["content"] == "question 14"
    assert len(await session.history()) == 30


async def test_unknown_tool_name_is_rejected_before_any_request_is_sent(
    tmp_path: Path, scripted: Scripted
) -> None:
    provider = scripted(text_reply("never sent"))
    session = await open_session(tmp_path, provider)

    with pytest.raises(NotAllowedError, match="Unknown tool 'nope'"):
        await session.send_turn("hi", offered_tool_names=["nope"])

    assert provider.requests == []
    assert await session.history() == []
