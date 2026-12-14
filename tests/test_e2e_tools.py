"""End to end: a Session, a LangGraph Agent, real LiteLLM over HTTP and real Tools."""

import json

from buckwheat.message import Message, TextPart, ToolCallPart, ToolResultPart
from e2e_support import Scripted, make_agent, make_model
from fakes import make_session, python_tool, without_ids
from scripted_provider import text_reply, tool_reply

ADD_2_3 = ("call_1", "add", '{"a": 2, "b": 3}')


def tool_messages(request: dict[str, object]) -> list[dict[str, object]]:
    messages = request["messages"]
    assert isinstance(messages, list)
    return [m for m in messages if m["role"] == "tool"]


async def test_a_tool_loop_runs_to_the_final_answer(
    scripted: Scripted,
) -> None:
    provider = scripted(tool_reply(ADD_2_3), text_reply("The sum is 5."))
    agent = make_agent(make_model(provider), [python_tool("add"), python_tool("greet")])
    session = await make_session(agent)

    turn = await session.run_turn("What is 2 + 3?")

    assert without_ids(turn.response_messages) == without_ids(
        [
            Message(
                role="assistant",
                parts=[
                    ToolCallPart(tool_call_id="call_1", tool_name="add", arguments={"a": 2, "b": 3})
                ],
            ),
            Message(role="tool", parts=[ToolResultPart(tool_call_id="call_1", text="5")]),
            Message(role="assistant", parts=[TextPart(text="The sum is 5.")]),
        ]
    )
    assert provider.unscripted_requests == 0


async def test_a_long_tool_result_reaches_the_model_and_the_conversation_cut_and_marked(
    scripted: Scripted,
) -> None:
    call = ("call_1", "repeat", '{"text": "ab", "times": 100}')
    provider = scripted(tool_reply(call), text_reply("Too long."))
    agent = make_agent(make_model(provider), [python_tool("repeat", max_result_chars=10)])
    session = await make_session(agent)

    turn = await session.run_turn("Repeat it")

    sent = str(tool_messages(provider.requests[1])[0]["content"])
    assert sent.startswith("ababababab\n[truncated: showing 10 of 200 characters")
    stored = turn.response_messages[1].parts[0]
    assert stored.type == "tool_result"
    assert stored.text == sent


async def test_non_ascii_text_survives_the_tool_arguments_the_result_and_the_next_request(
    scripted: Scripted,
) -> None:
    arguments = json.dumps({"name": "Zo\u00eb \U0001f642"})
    provider = scripted(tool_reply(("c1", "greet", arguments)), text_reply("Hello, Zo\u00eb"))
    session = await make_session(make_agent(make_model(provider), [python_tool("greet")]))

    turn = await session.run_turn("Greet Zo\u00eb")

    result = turn.response_messages[1].parts[0]
    assert isinstance(result, ToolResultPart)
    assert result.text == "Hello, Zo\u00eb \U0001f642"
    assert tool_messages(provider.requests[1])[0]["content"] == "Hello, Zo\u00eb \U0001f642"
