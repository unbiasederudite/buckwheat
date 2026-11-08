"""Contract every Memory backend must fulfil; add new backends to the fixture params."""

from collections.abc import Callable

import pytest

from agent.exceptions import SessionBusyError, SessionNotFoundError
from agent.memory.base import Memory
from agent.memory.in_memory import InMemoryMemory
from fakes import make_turn


@pytest.fixture(params=[InMemoryMemory], ids=["in_memory"])
def memory(request: pytest.FixtureRequest) -> Memory:
    factory: Callable[[], Memory] = request.param
    return factory()


async def test_turns_are_read_back_in_the_order_they_were_added(memory: Memory) -> None:
    session_id = await memory.create_session("helper")

    await memory.add_turn(session_id, make_turn("one"))
    await memory.add_turn(session_id, make_turn("two"))

    assert await memory.list_turns(session_id) == [make_turn("one"), make_turn("two")]


async def test_the_session_remembers_its_agent(memory: Memory) -> None:
    session_id = await memory.create_session("helper")

    assert await memory.get_agent_name(session_id) == "helper"


async def test_reading_the_agent_of_an_unknown_session_raises(memory: Memory) -> None:
    with pytest.raises(SessionNotFoundError, match="missing"):
        await memory.get_agent_name("missing")


async def test_sessions_keep_separate_turns(memory: Memory) -> None:
    first_session_id = await memory.create_session("helper")
    second_session_id = await memory.create_session("helper")

    await memory.add_turn(first_session_id, make_turn("one"))

    assert await memory.list_turns(first_session_id) == [make_turn("one")]
    assert await memory.list_turns(second_session_id) == []


async def test_deleted_session_is_no_longer_listed(memory: Memory) -> None:
    kept = await memory.create_session("helper")
    removed = await memory.create_session("helper")

    await memory.delete_session(removed)

    assert await memory.list_sessions() == [kept]


async def test_sessions_are_listed_oldest_first(memory: Memory) -> None:
    first = await memory.create_session("helper")
    second = await memory.create_session("helper")
    third = await memory.create_session("helper")

    assert await memory.list_sessions() == [first, second, third]


async def test_reading_an_unknown_session_raises(memory: Memory) -> None:
    with pytest.raises(SessionNotFoundError, match="missing"):
        await memory.list_turns("missing")


async def test_adding_to_an_unknown_session_raises(memory: Memory) -> None:
    with pytest.raises(SessionNotFoundError, match="missing"):
        await memory.add_turn("missing", make_turn("one"))


async def test_deleting_an_unknown_session_raises(memory: Memory) -> None:
    with pytest.raises(SessionNotFoundError, match="missing"):
        await memory.delete_session("missing")


async def fail_inside_the_slot(memory: Memory, session_id: str) -> None:
    async with memory.turn_slot(session_id):
        msg = "bug"
        raise RuntimeError(msg)


async def test_a_session_cannot_be_claimed_for_a_turn_twice_at_once(memory: Memory) -> None:
    session_id = await memory.create_session("helper")

    async with memory.turn_slot(session_id):
        with pytest.raises(SessionBusyError, match=session_id):
            async with memory.turn_slot(session_id):
                pass


async def test_other_sessions_can_be_claimed_while_one_is_claimed(memory: Memory) -> None:
    busy = await memory.create_session("helper")
    other = await memory.create_session("helper")

    async with memory.turn_slot(busy), memory.turn_slot(other):
        pass


async def test_a_claimed_session_is_released_when_the_turn_ends(memory: Memory) -> None:
    session_id = await memory.create_session("helper")

    async with memory.turn_slot(session_id):
        pass
    async with memory.turn_slot(session_id):
        pass


async def test_a_claimed_session_is_released_when_the_turn_fails(memory: Memory) -> None:
    session_id = await memory.create_session("helper")

    with pytest.raises(RuntimeError, match="bug"):
        await fail_inside_the_slot(memory, session_id)
    async with memory.turn_slot(session_id):
        pass


async def test_claiming_an_unknown_session_raises(memory: Memory) -> None:
    with pytest.raises(SessionNotFoundError, match="missing"):
        async with memory.turn_slot("missing"):
            pass
