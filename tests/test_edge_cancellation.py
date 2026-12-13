"""Edge cases of a cancelled Turn: when it is cancelled, by whom, and what is left behind."""

import asyncio
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from e2e_support import (
    build_from_file,
    make_config,
    session_from_config,
    tool_agent,
    wait_until,
)
from fakes import AgentSession, start_session
from scripted_provider import Reply, ScriptedProvider, text_reply, tool_reply
from tool_samples import sleeping

TOOL_TOKENS = (11, 4)  # what the model call that asks for a tool is billed
LAST_TOKENS = (7, 3)
BOTH_TOKENS = (18, 7)
# What a cancelled run may be billed: the calls that finished, never part of one. Both may have
# finished, with the Agent still on its way back.
BILLED_IF_CANCELLED = {(0, 0), TOOL_TOKENS, BOTH_TOKENS}


def respond(request: dict[str, Any]) -> Reply:
    """Ask for a tool when the user message says so, answer after a tool result, else just reply."""
    last = request["messages"][-1]
    if last["role"] == "tool":
        return text_reply("done", delay=0.05, prompt_tokens=7, completion_tokens=3)
    text = last["content"]
    if "sleep_sync" in text:
        call = ("c1", "sleep_sync", '{"seconds": 1.5}')
    elif "sleep_async" in text:
        call = ("c1", "sleep_async", '{"seconds": 30}')
    elif "loop" in text:
        call = ("c1", "add", '{"a": 1, "b": 2}')
    else:
        return text_reply("ok", prompt_tokens=5, completion_tokens=1)
    return tool_reply(call, delay=0.05, prompt_tokens=11, completion_tokens=4)


@pytest.fixture
def provider(monkeypatch: pytest.MonkeyPatch) -> Iterator[ScriptedProvider]:
    monkeypatch.setenv("OPENAI_API_KEY", "not-a-real-key")
    sleeping.clear()
    server = ScriptedProvider([], responder=respond).start()
    yield server
    server.close()


def tool_session_config(server: ScriptedProvider) -> dict[str, Any]:
    agent = tool_agent(["add", "sleep_async", "sleep_sync"])
    return make_config(server, agents={"assistant": agent})


async def open_tool_session(tmp_path: Path, server: ScriptedProvider) -> AgentSession:
    return await session_from_config(tmp_path, tool_session_config(server), "assistant")


def tokens(turn: Any) -> tuple[int, int]:
    return turn.spend.input_tokens, turn.spend.output_tokens


@pytest.mark.parametrize("delay", [0, 0.01, 0.04, 0.08, 0.12, 0.2, 0.3, 0.5])
async def test_cancelled_at_any_moment_a_turn_is_stored_at_most_once_and_the_session_stays_usable(
    tmp_path: Path, provider: ScriptedProvider, delay: float
) -> None:
    session = await open_tool_session(tmp_path, provider)
    task = asyncio.create_task(session.run_turn("loop please"))
    await asyncio.sleep(delay)

    task.cancel()
    outcome = "completed"
    try:
        await task
    except asyncio.CancelledError:
        outcome = "cancelled"

    turns = (await session._stored_session.get_conversation()).turns
    if outcome == "completed":
        [stored] = turns
        assert stored.response_messages
        assert tokens(stored) == BOTH_TOKENS
    else:
        assert len(turns) <= 1  # none if no model had replied yet
        for stored in turns:
            assert stored.is_failed
            assert tokens(stored) in BILLED_IF_CANCELLED
        assert await session.get_messages() == []
    after = await session.run_turn("plain words")
    assert after.response_messages


async def test_a_timeout_of_the_caller_stores_the_turn_like_a_cancellation(
    tmp_path: Path, provider: ScriptedProvider
) -> None:
    session = await open_tool_session(tmp_path, provider)

    with pytest.raises(TimeoutError):
        async with asyncio.timeout(0.12):
            await session.run_turn("sleep_async now")  # cannot finish before the timeout

    [stored] = (await session._stored_session.get_conversation()).turns
    assert stored.response_messages == []
    assert tokens(stored) in BILLED_IF_CANCELLED
    assert (await session.run_turn("plain words")).response_messages


async def test_cancelling_during_an_async_tool_stops_it_and_keeps_the_calls_that_finished(
    tmp_path: Path, provider: ScriptedProvider
) -> None:
    session = await open_tool_session(tmp_path, provider)
    task = asyncio.create_task(session.run_turn("sleep_async now"))
    await wait_until(sleeping.is_set)  # the model answered; the tool is sleeping for 30 seconds

    task.cancel()
    started = time.monotonic()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert time.monotonic() - started < 2  # the sleeping tool was cancelled, not waited for
    [stored] = (await session._stored_session.get_conversation()).turns
    assert (stored.response_messages, tokens(stored)) == ([], TOOL_TOKENS)


async def test_cancelling_during_a_sync_tool_does_not_wait_for_its_thread(
    tmp_path: Path, provider: ScriptedProvider
) -> None:
    session = await open_tool_session(tmp_path, provider)
    task = asyncio.create_task(session.run_turn("sleep_sync now"))
    await wait_until(sleeping.is_set)  # the thread is sleeping for 1.5 seconds

    task.cancel()
    started = time.monotonic()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert time.monotonic() - started < 1  # known limit: the thread itself keeps running
    [stored] = (await session._stored_session.get_conversation()).turns
    assert (stored.response_messages, tokens(stored)) == ([], TOOL_TOKENS)


async def test_cancelling_one_session_does_not_touch_another_running_at_the_same_time(
    tmp_path: Path, provider: ScriptedProvider
) -> None:
    harness, loaded = build_from_file(tmp_path, tool_session_config(provider))
    first = await start_session(harness, loaded.agents["assistant"])
    second = await start_session(harness, loaded.agents["assistant"])
    cancelled = asyncio.create_task(first.run_turn("loop please"))
    running = asyncio.create_task(second.run_turn("loop please"))
    await wait_until(lambda: len(provider.requests) >= 2)  # neither Turn can have finished

    cancelled.cancel()
    with pytest.raises(asyncio.CancelledError):
        await cancelled
    turn = await running

    assert tokens(turn) == (18, 7)
    assert [m.text for m in await second.get_messages() if m.role == "assistant"][-1] == "done"
    assert all(turn.is_failed for turn in (await first._stored_session.get_conversation()).turns)
    assert await first.get_messages() == []


async def test_the_cost_of_a_cancelled_turn_stays_in_the_total_of_the_session(
    tmp_path: Path, provider: ScriptedProvider
) -> None:
    session = await open_tool_session(tmp_path, provider)
    task = asyncio.create_task(session.run_turn("sleep_async now"))
    await wait_until(sleeping.is_set)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    after = await session.run_turn("plain words")

    total = await session.get_spend()
    assert (total.input_tokens, total.output_tokens) == (11 + 5, 4 + 1)
    assert tokens(after) == (5, 1)
