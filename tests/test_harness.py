"""Tests of the Harness."""

import asyncio

import pytest

from buckwheat.exceptions import (
    ConfigError,
    SessionBusyError,
    SessionNotFoundError,
)
from buckwheat.harness import Harness
from buckwheat.session_stores.in_memory import InMemorySessionStore
from buckwheat.tools.python import PythonTool
from fakes import (
    HELPER,
    SMALL,
    BlockingAgent,
    BrokenSetupCompactor,
    BrokenSetupStore,
    ShoutAgent,
    make_harness,
)


async def test_a_created_session_is_stored_and_runs_turns() -> None:
    store = InMemorySessionStore()
    harness = make_harness(HELPER, store=store)

    session = await harness.create_session()

    assert await store.get_sessions() == [session.id]
    turn = await session.run_turn(HELPER, "hi")
    assert turn.response_messages[0].text == "echo: hi"


async def test_a_deleted_session_is_gone_from_the_store() -> None:
    store = InMemorySessionStore()
    harness = make_harness(HELPER, store=store)
    session = await harness.create_session()
    other = await harness.create_session()

    await harness.delete_session(session.id)

    assert await store.get_sessions() == [other.id]
    with pytest.raises(SessionNotFoundError, match=session.id):
        await session.get_messages()


async def test_deleting_a_missing_session_raises() -> None:
    with pytest.raises(SessionNotFoundError, match="missing"):
        await make_harness().delete_session("missing")


async def test_a_session_with_a_turn_running_cannot_be_deleted() -> None:
    store = InMemorySessionStore()
    harness = make_harness(store=store)
    session = await harness.create_session()

    async with store.claim_session(session.id):
        with pytest.raises(SessionBusyError, match=session.id):
            await harness.delete_session(session.id)

    assert await store.get_sessions() == [session.id]


def test_two_agents_with_the_same_name_are_refused() -> None:
    other = ShoutAgent(name="helper", instructions="x", model=SMALL)

    with pytest.raises(ConfigError, match="Agent 'helper' is listed twice"):
        Harness([HELPER, other], InMemorySessionStore())


def test_a_plugin_that_fails_its_setup_check_stops_the_harness_at_creation() -> None:
    with pytest.raises(
        ConfigError, match=r"Cannot set up session_store \(Caused by ConfigError: no disk"
    ):
        Harness([HELPER], BrokenSetupStore())


def test_a_bad_tool_is_found_even_if_another_agent_has_a_good_tool_of_the_same_name() -> None:
    good = PythonTool(function="tool_samples:add", name="calc")
    bad = PythonTool(function="tool_samples:no_hint", name="calc")
    first = ShoutAgent(name="first", instructions="x", model=SMALL, tools=[good])
    second = ShoutAgent(name="second", instructions="x", model=SMALL, tools=[bad])

    with pytest.raises(ConfigError, match=r"Cannot set up agents\.second\.tools\.calc "):
        Harness([first, second], InMemorySessionStore())


def test_the_compaction_of_an_agent_is_checked_at_creation() -> None:
    agent = ShoutAgent(
        name="helper", instructions="x", model=SMALL, compactor=BrokenSetupCompactor()
    )

    with pytest.raises(ConfigError, match=r"Cannot set up agents\.helper\.compactor "):
        Harness([agent], InMemorySessionStore())


async def test_each_agent_runs_the_turn_it_is_given() -> None:
    loud_agent = ShoutAgent(name="loud", instructions="Be brief.", model=SMALL)
    harness = Harness([HELPER, loud_agent], InMemorySessionStore())
    session = await harness.create_session()

    plain_turn = await session.run_turn(HELPER, "hi")
    loud_turn = await session.run_turn(loud_agent, "hi")

    assert plain_turn.response_messages[0].text == "echo: hi"
    assert loud_turn.response_messages[0].text == "HI"
    assert [
        turn.agent_name for turn in (await session._stored_session.get_conversation()).turns
    ] == [
        "helper",
        "loud",
    ]


async def test_sessions_keep_separate_histories() -> None:
    harness = make_harness()
    first = await harness.create_session()
    second = await harness.create_session()

    await first.run_turn(HELPER, "only in first")

    assert await second.get_messages() == []


async def test_a_fetched_session_has_the_history_of_the_session_it_was_created_as() -> None:
    harness = make_harness()
    created = await harness.create_session()
    await created.run_turn(HELPER, "hi")

    fetched = await harness.get_session(created.id)

    assert fetched.id == created.id
    assert await fetched.get_messages() == await created.get_messages()
    await fetched.run_turn(HELPER, "again")
    assert len(await created.get_messages()) == 4


async def test_getting_a_session_that_does_not_exist_raises() -> None:
    with pytest.raises(SessionNotFoundError, match="missing"):
        await make_harness(HELPER).get_session("missing")


async def test_two_handles_to_the_same_session_cannot_run_turns_at_once() -> None:
    blocker = BlockingAgent(name="helper", instructions="Be brief.", model=SMALL)
    harness = make_harness(blocker)
    first = await harness.create_session()
    second = await harness.get_session(first.id)

    async with asyncio.timeout(5):
        first_turn_task = asyncio.create_task(first.run_turn(blocker, "one"))
        await blocker.started.get()

        with pytest.raises(SessionBusyError, match=first.id):
            await second.run_turn(blocker, "two")

        blocker.release.set()
        await first_turn_task
