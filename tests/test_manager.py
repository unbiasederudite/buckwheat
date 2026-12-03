"""Tests of the SessionManager."""

import asyncio

import pytest

from buckwheat.exceptions import (
    NotAllowedError,
    SessionBusyError,
    SessionNotFoundError,
)
from buckwheat.manager import SessionManager
from buckwheat.memory.in_memory import InMemoryMemory
from fakes import HELPER, MODELS, BlockingAgent, ShoutAgent, make_manager


async def test_a_created_session_is_stored_and_runs_turns() -> None:
    memory = InMemoryMemory()
    manager = make_manager(HELPER, memory=memory)

    session = await manager.create_session("helper")

    assert await memory.list_sessions() == [session.session_id]
    turn = await session.send_turn("hi")
    assert turn.response_messages[0].text == "echo: hi"


async def test_a_session_for_an_unknown_agent_is_rejected_and_nothing_is_created() -> None:
    memory = InMemoryMemory()
    manager = make_manager(HELPER, memory=memory)

    with pytest.raises(NotAllowedError, match="ghost"):
        await manager.create_session("ghost")

    assert await memory.list_sessions() == []


async def test_each_session_runs_its_own_agent() -> None:
    agents = {
        "plain": HELPER,
        "loud": ShoutAgent(instructions="Be brief.", model_name="small"),
    }
    manager = SessionManager(agents, MODELS, {}, InMemoryMemory())
    plain = await manager.create_session("plain")
    loud = await manager.create_session("loud")

    plain_turn = await plain.send_turn("hi")
    loud_turn = await loud.send_turn("hi")

    assert plain_turn.response_messages[0].text == "echo: hi"
    assert loud_turn.response_messages[0].text == "HI"


async def test_sessions_keep_separate_histories() -> None:
    manager = make_manager()
    first = await manager.create_session("helper")
    second = await manager.create_session("helper")

    await first.send_turn("only in first")

    assert await second.history() == []


async def test_a_fetched_session_has_the_history_of_the_session_it_was_created_as() -> None:
    manager = make_manager()
    created = await manager.create_session("helper")
    await created.send_turn("hi")

    fetched = await manager.get_session(created.session_id)

    assert fetched.session_id == created.session_id
    assert await fetched.history() == await created.history()
    await fetched.send_turn("again")
    assert len(await created.history()) == 4


async def test_getting_an_unknown_session_raises() -> None:
    with pytest.raises(SessionNotFoundError, match="missing"):
        await make_manager().get_session("missing")


async def test_getting_a_session_whose_agent_is_no_longer_configured_raises() -> None:
    memory = InMemoryMemory()
    session_id = await memory.create_session("gone")
    manager = make_manager(HELPER, memory=memory)

    with pytest.raises(NotAllowedError, match="Unknown agent 'gone'"):
        await manager.get_session(session_id)


async def test_two_handles_to_the_same_session_cannot_run_turns_at_once() -> None:
    blocker = BlockingAgent(instructions="Be brief.", model_name="small")
    manager = make_manager(blocker)
    first = await manager.create_session("helper")
    second = await manager.get_session(first.session_id)

    async with asyncio.timeout(5):
        first_turn_task = asyncio.create_task(first.send_turn("one"))
        await blocker.started.get()

        with pytest.raises(SessionBusyError, match=first.session_id):
            await second.send_turn("two")

        blocker.release.set()
        await first_turn_task
