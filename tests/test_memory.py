"""Contract every Memory backend must fulfil; add new backends to the fixture params."""

from collections.abc import Callable

import pytest

from buckwheat.exceptions import SessionBusyError, SessionNotFoundError
from buckwheat.memory.base import Memory
from buckwheat.memory.in_memory import InMemoryMemory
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


async def test_replacing_the_turns_replaces_all_of_them_in_order(memory: Memory) -> None:
    session_id = await memory.create_session("helper")
    await memory.add_turn(session_id, make_turn("one"))
    await memory.add_turn(session_id, make_turn("two"))

    await memory.replace_turns(session_id, [make_turn("summary"), make_turn("two")])

    assert await memory.list_turns(session_id) == [make_turn("summary"), make_turn("two")]


async def test_replacing_the_turns_with_none_empties_the_session(memory: Memory) -> None:
    session_id = await memory.create_session("helper")
    await memory.add_turn(session_id, make_turn("one"))

    await memory.replace_turns(session_id, [])

    assert await memory.list_turns(session_id) == []


async def test_turns_added_after_a_replacement_follow_it(memory: Memory) -> None:
    session_id = await memory.create_session("helper")
    await memory.replace_turns(session_id, [make_turn("summary")])

    await memory.add_turn(session_id, make_turn("next"))

    assert await memory.list_turns(session_id) == [make_turn("summary"), make_turn("next")]


async def test_replacing_the_turns_of_one_session_leaves_the_others(memory: Memory) -> None:
    first_session_id = await memory.create_session("helper")
    second_session_id = await memory.create_session("helper")
    await memory.add_turn(second_session_id, make_turn("keep"))

    await memory.replace_turns(first_session_id, [make_turn("new")])

    assert await memory.list_turns(second_session_id) == [make_turn("keep")]


async def test_replacing_the_turns_of_an_unknown_session_raises(memory: Memory) -> None:
    with pytest.raises(SessionNotFoundError, match="missing"):
        await memory.replace_turns("missing", [make_turn("new")])


async def test_the_context_size_is_unknown_until_it_is_set(memory: Memory) -> None:
    session_id = await memory.create_session("helper")

    assert await memory.get_context_tokens(session_id) is None


async def test_a_turn_is_stored_together_with_the_context_size_after_it(memory: Memory) -> None:
    session_id = await memory.create_session("helper")

    await memory.add_turn(session_id, make_turn("one"), context_tokens=100)

    assert await memory.list_turns(session_id) == [make_turn("one")]
    assert await memory.get_context_tokens(session_id) == 100


async def test_a_new_context_size_takes_the_place_of_the_earlier_one(memory: Memory) -> None:
    session_id = await memory.create_session("helper")

    await memory.add_turn(session_id, make_turn("one"), context_tokens=100)
    await memory.add_turn(session_id, make_turn("two"), context_tokens=250)

    assert await memory.get_context_tokens(session_id) == 250


async def test_adding_a_turn_without_a_context_size_keeps_the_earlier_one(memory: Memory) -> None:
    session_id = await memory.create_session("helper")
    await memory.add_turn(session_id, make_turn("one"), context_tokens=100)

    await memory.add_turn(session_id, make_turn("two"))

    assert await memory.get_context_tokens(session_id) == 100


async def test_replacing_the_turns_makes_the_context_size_unknown(memory: Memory) -> None:
    session_id = await memory.create_session("helper")
    await memory.add_turn(session_id, make_turn("one"), context_tokens=100)

    await memory.replace_turns(session_id, [make_turn("summary")])

    assert await memory.get_context_tokens(session_id) is None


async def test_sessions_keep_separate_context_sizes(memory: Memory) -> None:
    first_session_id = await memory.create_session("helper")
    second_session_id = await memory.create_session("helper")

    await memory.add_turn(first_session_id, make_turn("one"), context_tokens=100)

    assert await memory.get_context_tokens(second_session_id) is None


async def test_reading_the_context_size_of_an_unknown_session_raises(memory: Memory) -> None:
    with pytest.raises(SessionNotFoundError, match="missing"):
        await memory.get_context_tokens("missing")


async def test_adding_a_turn_with_a_context_size_to_an_unknown_session_raises(
    memory: Memory,
) -> None:
    with pytest.raises(SessionNotFoundError, match="missing"):
        await memory.add_turn("missing", make_turn("one"), context_tokens=1)
