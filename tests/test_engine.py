import pytest

from agent.engine import Engine
from agent.exceptions import SessionNotFound
from agent.memory.in_memory import InMemoryMemory
from agent.messages import Message, TextPart
from fakes import EchoFramework


def make_engine() -> Engine:
    return Engine(EchoFramework(), InMemoryMemory())


async def test_send_turn_returns_the_user_message_and_echoed_response() -> None:
    engine = make_engine()
    session_id = await engine.create_session()

    turn = await engine.send_turn(session_id, "hi")

    assert turn.user == Message(role="user", parts=[TextPart(text="hi")])
    assert turn.response == [Message(role="assistant", parts=[TextPart(text="echo: hi")])]


async def test_history_accumulates_across_turns_in_order() -> None:
    engine = make_engine()
    session_id = await engine.create_session()

    await engine.send_turn(session_id, "one")
    await engine.send_turn(session_id, "two")

    assert [m.parts[0].text for m in await engine.history(session_id)] == [
        "one",
        "echo: one",
        "two",
        "echo: two",
    ]


async def test_sessions_keep_separate_histories() -> None:
    engine = make_engine()
    first = await engine.create_session()
    second = await engine.create_session()

    await engine.send_turn(first, "only in first")

    assert await engine.history(second) == []


async def test_send_turn_to_unknown_session_raises() -> None:
    engine = make_engine()

    with pytest.raises(SessionNotFound, match="missing"):
        await engine.send_turn("missing", "hi")
