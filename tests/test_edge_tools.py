"""Edge cases of the limits on tools: sizes, text, time, several calls at once."""

from collections.abc import Callable
from pathlib import Path

import pytest

from agent.exceptions import ToolFailedError
from agent.tools.base import Tool, cap_text
from e2e_support import open_session, tool_agent
from fakes import TimeoutRaisingTool
from scripted_provider import ScriptedProvider, text_reply, tool_reply

Scripted = Callable[..., ScriptedProvider]


def python_tool(name: str, **fields: object) -> Tool:
    return Tool.build_plugin({"type": "python", "path": f"tool_samples:{name}", **fields})


@pytest.mark.parametrize("seconds", [None, 5])
async def test_a_timeout_error_of_the_tool_itself_is_not_reported_as_the_tools_timeout(
    seconds: float | None,
) -> None:
    with pytest.raises(TimeoutError, match="its own"):
        await TimeoutRaisingTool(timeout=seconds).call({})


@pytest.mark.parametrize(
    ("text", "limit", "kept"),
    [
        ("", 1, ""),
        ("a", 1, "a"),
        ("ab", 1, "a"),
        ("😀😀😀", 2, "😀😀"),
        ("日本語です", 3, "日本語"),
        ("éé", 3, "ée"),
        ("line1\nline2\nline3", 8, "line1\nli"),
    ],
)
def test_the_cap_counts_characters_and_keeps_the_beginning(
    text: str, limit: int, kept: str
) -> None:
    result = cap_text(text, limit)

    assert result.startswith(kept)
    assert (result == text) == (len(text) <= limit)
    if len(text) > limit:
        assert result == f"{kept}\n[truncated: showing {limit} of {len(text)} characters]"


async def test_an_empty_result_is_returned_as_it_is() -> None:
    tool = python_tool("repeat", max_result_chars=1)

    assert await tool.call({"text": "", "times": 5}) == ""


async def test_a_failure_message_is_not_cut_by_the_cap() -> None:
    tool = python_tool("add", max_result_chars=1)

    with pytest.raises(ToolFailedError) as error:
        await tool.call({"a": "x", "b": "y"})

    assert len(str(error.value)) > 1
    assert "truncated" not in str(error.value)


async def test_the_cap_and_the_timeout_work_together(tmp_path: Path, scripted: Scripted) -> None:
    provider: ScriptedProvider = scripted(
        tool_reply(
            ("c1", "repeat", '{"text": "ab", "times": 50}'), ("c2", "sleep_async", '{"seconds": 5}')
        ),
        text_reply("done"),
    )
    agents = {"assistant": tool_agent(["repeat", "sleep_async"])}
    session = await open_session(
        tmp_path,
        provider,
        agents=agents,
        tool_fields={"repeat": {"max_result_chars": 10}, "sleep_async": {"timeout": 0.1}},
    )

    turn = await session.send_turn("Go")

    results = {
        part.tool_call_id: part
        for message in turn.response_messages
        for part in message.parts
        if part.type == "tool_result"
    }
    assert results["c1"].text.startswith("ababababab\n[truncated: showing 10 of 100")
    assert not results["c1"].is_error
    assert results["c2"].text == "Cannot run tool: timed out after 0.1 seconds"
    assert results["c2"].is_error
    assert turn.response_messages[-1].text == "done"


async def test_a_slow_tool_among_several_fails_alone_and_the_others_answer(
    tmp_path: Path, scripted: Scripted
) -> None:
    provider: ScriptedProvider = scripted(
        tool_reply(
            ("c1", "add", '{"a": 1, "b": 2}'),
            ("c2", "sleep_async", '{"seconds": 5}'),
            ("c3", "add", '{"a": 3, "b": 4}'),
        ),
        text_reply("done"),
    )
    agents = {"assistant": tool_agent(["add", "sleep_async"])}
    session = await open_session(
        tmp_path, provider, agents=agents, tool_fields={"sleep_async": {"timeout": 0.1}}
    )

    turn = await session.send_turn("Go")

    sent = [m["content"] for m in provider.requests[1]["messages"] if m["role"] == "tool"]
    assert sent == ["3", "Cannot run tool: timed out after 0.1 seconds", "7"]
    assert turn.error_message is None


async def test_a_blocked_thread_of_a_sync_tool_does_not_stop_the_turn_or_the_next_one(
    tmp_path: Path, scripted: Scripted
) -> None:
    provider: ScriptedProvider = scripted(
        tool_reply(("c1", "sleep_sync", '{"seconds": 1}')),
        text_reply("It was slow."),
        text_reply("Still fine."),
    )
    agents = {"assistant": tool_agent(["sleep_sync"])}
    session = await open_session(
        tmp_path, provider, agents=agents, tool_fields={"sleep_sync": {"timeout": 0.1}}
    )

    first = await session.send_turn("Sleep")
    second = await session.send_turn("Again?")

    assert first.response_messages[-1].text == "It was slow."
    assert second.response_messages[-1].text == "Still fine."
