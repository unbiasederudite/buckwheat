"""Edge cases of the timeout of a tool: a slow tool among several, and a blocked thread."""

from buckwheat.message import ToolResultPart
from e2e_support import Scripted, make_agent, make_model
from fakes import make_session, python_tool
from scripted_provider import text_reply, tool_reply


async def test_a_slow_tool_among_several_fails_alone_and_the_others_answer(
    scripted: Scripted,
) -> None:
    provider = scripted(
        tool_reply(
            ("c1", "add", '{"a": 1, "b": 2}'),
            ("c2", "sleep_async", '{"seconds": 5}'),
            ("c3", "add", '{"a": 3, "b": 4}'),
        ),
        text_reply("done"),
    )
    tools = [python_tool("add"), python_tool("sleep_async", timeout=0.1)]
    session = await make_session(make_agent(make_model(provider), tools))

    turn = await session.run_turn("Go")

    results = [
        part
        for message in turn.response_messages
        for part in message.parts
        if isinstance(part, ToolResultPart)
    ]
    assert [result.is_error for result in results] == [False, True, False]
    sent = [m["content"] for m in provider.requests[1]["messages"] if m["role"] == "tool"]
    assert sent == [
        "3",
        "Cannot run tool: timed out after 0.1 seconds ('timeout')",
        "7",
    ]


async def test_a_blocked_thread_of_a_sync_tool_times_out_and_the_next_turn_can_call_a_tool(
    scripted: Scripted,
) -> None:
    provider = scripted(
        tool_reply(("c1", "sleep_sync", '{"seconds": 1}')),
        text_reply("It was slow."),
        tool_reply(("c2", "add", '{"a": 1, "b": 2}')),
        text_reply("Three."),
    )
    tools = [python_tool("sleep_sync", timeout=0.1), python_tool("add")]
    session = await make_session(make_agent(make_model(provider), tools))

    first = await session.run_turn("Sleep")
    second = await session.run_turn("Add")

    [first_result] = [
        part
        for message in first.response_messages
        for part in message.parts
        if isinstance(part, ToolResultPart)
    ]
    assert first_result.is_error
    assert "timed out after 0.1 seconds" in first_result.text
    assert first.response_messages[-1].text == "It was slow."
    sent = [m["content"] for m in provider.requests[3]["messages"] if m["role"] == "tool"]
    assert sent[-1] == "3"
    assert second.response_messages[-1].text == "Three."
