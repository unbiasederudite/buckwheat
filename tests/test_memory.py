"""Contract every Memory backend must fulfil; add new backends to the fixture params."""

from collections.abc import Callable

import pytest

from agent.cost import Cost
from agent.exceptions import SessionNotFoundError
from agent.memory.base import Memory, memory_registry
from agent.memory.in_memory import InMemoryMemory
from agent.messages import Message, TextPart
from agent.turn import Turn
from agent.usage import Usage


def make_turn(text: str) -> Turn:
    return Turn(
        agent_name="helper",
        model_name="small",
        user_message=Message(role="user", parts=[TextPart(text=text)]),
        response_messages=[Message(role="assistant", parts=[TextPart(text=f"re: {text}")])],
        usage=Usage(input_tokens=1, output_tokens=2),
        cost=Cost(),
    )


@pytest.fixture(params=[InMemoryMemory], ids=["in_memory"])
def memory(request: pytest.FixtureRequest) -> Memory:
    factory: Callable[[], Memory] = request.param
    return factory()


async def test_turns_are_read_back_in_the_order_they_were_added(memory: Memory) -> None:
    session_id = await memory.create_session()

    await memory.add_turn(session_id, make_turn("one"))
    await memory.add_turn(session_id, make_turn("two"))

    assert await memory.list_turns(session_id) == [make_turn("one"), make_turn("two")]


async def test_sessions_keep_separate_turns(memory: Memory) -> None:
    first_session_id = await memory.create_session()
    second_session_id = await memory.create_session()

    await memory.add_turn(first_session_id, make_turn("one"))

    assert await memory.list_turns(first_session_id) == [make_turn("one")]
    assert await memory.list_turns(second_session_id) == []


async def test_deleted_session_is_no_longer_listed(memory: Memory) -> None:
    kept = await memory.create_session()
    removed = await memory.create_session()

    await memory.delete_session(removed)

    assert await memory.list_sessions() == [kept]


async def test_reading_an_unknown_session_raises(memory: Memory) -> None:
    with pytest.raises(SessionNotFoundError, match="missing"):
        await memory.list_turns("missing")


async def test_adding_to_an_unknown_session_raises(memory: Memory) -> None:
    with pytest.raises(SessionNotFoundError, match="missing"):
        await memory.add_turn("missing", make_turn("one"))


async def test_deleting_an_unknown_session_raises(memory: Memory) -> None:
    with pytest.raises(SessionNotFoundError, match="missing"):
        await memory.delete_session("missing")


def test_in_memory_backend_is_available_by_type_name_in_the_memory_registry() -> None:
    assert isinstance(memory_registry.build({"type": "in_memory"}), InMemoryMemory)
