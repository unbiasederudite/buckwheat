"""Contract every Memory backend must fulfil; add new backends to the fixture params."""

from collections.abc import Callable

import pytest

from agent.exceptions import SessionNotFound
from agent.memory.base import Memory, memory_registry
from agent.memory.in_memory import InMemoryMemory
from agent.messages import Message, TextPart
from agent.turn import Turn
from agent.usage import Usage


def make_turn(text: str) -> Turn:
    return Turn(
        agent="helper",
        model="small",
        user=Message(role="user", parts=[TextPart(text=text)]),
        response=[Message(role="assistant", parts=[TextPart(text=f"re: {text}")])],
        usage=Usage(input_tokens=1, output_tokens=2),
    )


@pytest.fixture(params=[InMemoryMemory], ids=["in_memory"])
def memory(request: pytest.FixtureRequest) -> Memory:
    factory: Callable[[], Memory] = request.param
    return factory()


async def test_turns_are_read_back_in_the_order_they_were_added(memory: Memory) -> None:
    session_id = await memory.create_session()

    await memory.add_turn(session_id, make_turn("one"))
    await memory.add_turn(session_id, make_turn("two"))

    assert await memory.turns(session_id) == [make_turn("one"), make_turn("two")]


async def test_sessions_keep_separate_turns(memory: Memory) -> None:
    first = await memory.create_session()
    second = await memory.create_session()

    await memory.add_turn(first, make_turn("one"))

    assert await memory.turns(first) == [make_turn("one")]
    assert await memory.turns(second) == []


async def test_deleted_session_is_no_longer_listed(memory: Memory) -> None:
    kept = await memory.create_session()
    removed = await memory.create_session()

    await memory.delete_session(removed)

    assert await memory.list_sessions() == [kept]


async def test_reading_an_unknown_session_raises(memory: Memory) -> None:
    with pytest.raises(SessionNotFound, match="missing"):
        await memory.turns("missing")


async def test_adding_to_an_unknown_session_raises(memory: Memory) -> None:
    with pytest.raises(SessionNotFound, match="missing"):
        await memory.add_turn("missing", make_turn("one"))


async def test_deleting_an_unknown_session_raises(memory: Memory) -> None:
    with pytest.raises(SessionNotFound, match="missing"):
        await memory.delete_session("missing")


def test_in_memory_backend_is_available_by_name_in_the_memory_registry() -> None:
    assert isinstance(memory_registry.build({"type": "in_memory"}), InMemoryMemory)
