"""Edge cases of a cancelled Turn: when it is cancelled, by whom, and what is left behind."""

import asyncio
import time
from typing import Any

import pytest

from e2e_support import Serve, make_agent, make_model, wait_until
from fakes import AgentSession, make_session, python_tool, tokens
from scripted_provider import Reply, ScriptedProvider, text_reply, tool_reply
from tool_samples import sleeping

TOOL_TOKENS = (11, 4)  # what the model call that asks for a tool is billed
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
        call = ("c1", "sleep_sync", '{"seconds": 3}')
    elif "sleep_async" in text:
        call = ("c1", "sleep_async", '{"seconds": 30}')
    elif "loop" in text:
        call = ("c1", "add", '{"a": 1, "b": 2}')
    else:
        return text_reply("ok", prompt_tokens=5, completion_tokens=1)
    return tool_reply(call, delay=0.05, hold="hold" in text, prompt_tokens=11, completion_tokens=4)


@pytest.fixture
def provider(serve: Serve) -> ScriptedProvider:
    sleeping.clear()
    return serve(respond)


async def make_tool_session(server: ScriptedProvider) -> AgentSession:
    tools = [python_tool("add"), python_tool("sleep_async"), python_tool("sleep_sync")]
    return await make_session(make_agent(make_model(server), tools))


@pytest.mark.parametrize("delay", [0, 0.01, 0.04, 0.08, 0.12, 0.2, 0.3, 0.5])
async def test_cancelled_at_any_moment_a_turn_is_stored_at_most_once_and_the_session_stays_usable(
    provider: ScriptedProvider, delay: float
) -> None:
    session = await make_tool_session(provider)
    task = asyncio.create_task(session.run_turn("loop please"))
    await asyncio.sleep(delay)

    task.cancel()
    outcome = "completed"
    try:
        await task
    except asyncio.CancelledError:
        outcome = "cancelled"

    turns = (await session.get_conversation()).turns
    if outcome == "completed":
        [stored] = turns
        assert stored.response_messages
        assert tokens(stored.spend) == BOTH_TOKENS
    else:
        assert len(turns) <= 1  # none if no model had replied yet
        for stored in turns:
            assert stored.is_failed
            assert tokens(stored.spend) in BILLED_IF_CANCELLED
        assert await session.get_messages() == []
    after = await session.run_turn("plain words")
    assert after.response_messages


async def run_until_the_tool_sleeps_then_time_out(session: AgentSession) -> None:
    """Run a Turn under the caller's timeout, which expires once the tool is sleeping."""
    async with asyncio.timeout(None) as scope:

        async def expire() -> None:
            await wait_until(sleeping.is_set)
            scope.reschedule(asyncio.get_running_loop().time())

        expirer = asyncio.create_task(expire())
        await session.run_turn("sleep_async now")  # cannot finish: the tool sleeps for 30 s
        await expirer


async def test_a_timeout_of_the_caller_stores_the_turn_like_a_cancellation(
    provider: ScriptedProvider,
) -> None:
    session = await make_tool_session(provider)

    with pytest.raises(TimeoutError):
        await run_until_the_tool_sleeps_then_time_out(session)

    [stored] = (await session.get_conversation()).turns
    assert stored.response_messages == []
    assert tokens(stored.spend) in BILLED_IF_CANCELLED
    assert (await session.run_turn("plain words")).response_messages


async def test_cancelling_during_an_async_tool_stops_it_and_keeps_the_calls_that_finished(
    provider: ScriptedProvider,
) -> None:
    session = await make_tool_session(provider)
    task = asyncio.create_task(session.run_turn("sleep_async now"))
    await wait_until(sleeping.is_set)  # the model answered; the tool is sleeping for 30 seconds

    task.cancel()
    started = time.monotonic()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert time.monotonic() - started < 2  # the sleeping tool was cancelled, not waited for
    [stored] = (await session.get_conversation()).turns
    assert (stored.response_messages, tokens(stored.spend)) == ([], TOOL_TOKENS)


async def test_cancelling_during_a_sync_tool_does_not_wait_for_its_thread(
    provider: ScriptedProvider,
) -> None:
    session = await make_tool_session(provider)
    task = asyncio.create_task(session.run_turn("sleep_sync now"))
    await wait_until(sleeping.is_set)  # the thread is sleeping for 3 seconds

    task.cancel()
    started = time.monotonic()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert time.monotonic() - started < 1  # known limit: the thread itself keeps running
    [stored] = (await session.get_conversation()).turns
    assert (stored.response_messages, tokens(stored.spend)) == ([], TOOL_TOKENS)


async def test_cancelling_one_session_does_not_touch_another_running_at_the_same_time(
    provider: ScriptedProvider,
) -> None:
    first = await make_tool_session(provider)
    second = await make_tool_session(provider)
    cancelled = asyncio.create_task(first.run_turn("hold the loop"))  # its reply is held
    await wait_until(lambda: len(provider.requests) == 1)
    running = asyncio.create_task(second.run_turn("loop please"))

    cancelled.cancel()
    with pytest.raises(asyncio.CancelledError):
        await cancelled
    turn = await running

    assert tokens(turn.spend) == (18, 7)
    assert [m.text for m in await second.get_messages() if m.role == "assistant"][-1] == "done"
    assert all(stored.is_failed for stored in (await first.get_conversation()).turns)
    assert await first.get_messages() == []


async def test_the_cost_of_a_cancelled_turn_stays_in_the_total_of_the_session(
    provider: ScriptedProvider,
) -> None:
    session = await make_tool_session(provider)
    task = asyncio.create_task(session.run_turn("sleep_async now"))
    await wait_until(sleeping.is_set)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    after = await session.run_turn("plain words")

    total = await session.get_spend()
    assert (total.input_tokens, total.output_tokens) == (11 + 5, 4 + 1)
    assert tokens(after.spend) == (5, 1)
