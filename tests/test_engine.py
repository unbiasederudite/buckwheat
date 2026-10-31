import asyncio

import pytest

from agent.agent import Agent
from agent.engine import Engine
from agent.exceptions import (
    ConfigError,
    FrameworkFailed,
    NotAllowed,
    SessionBusy,
    SessionNotFound,
    TurnFailed,
)
from agent.frameworks.base import Framework
from agent.memory.in_memory import InMemoryMemory
from agent.messages import Message, TextPart
from agent.usage import Usage
from fakes import (
    BlockingFramework,
    EchoFramework,
    FailingFramework,
    RecordingFramework,
    ShoutFramework,
)

HELPER = Agent(
    instructions="Be brief.",
    framework="echo",
    models=["small", "large"],
    default_model="small",
)


def make_engine() -> Engine:
    return Engine({"echo": EchoFramework()}, {"helper": HELPER}, InMemoryMemory())


async def texts(engine: Engine, session_id: str) -> list[str]:
    return [message.parts[0].text for message in await engine.history(session_id)]


async def test_send_turn_returns_the_user_message_and_echoed_response() -> None:
    engine = make_engine()
    session_id = await engine.create_session()

    turn = await engine.send_turn(session_id, "hi", agent="helper")

    assert turn.user == Message(role="user", parts=[TextPart(text="hi")])
    assert turn.response == [Message(role="assistant", parts=[TextPart(text="echo: hi")])]


async def test_history_accumulates_across_turns_in_order() -> None:
    engine = make_engine()
    session_id = await engine.create_session()

    await engine.send_turn(session_id, "one", agent="helper")
    await engine.send_turn(session_id, "two", agent="helper")

    assert await texts(engine, session_id) == [
        "one",
        "echo: one",
        "two",
        "echo: two",
    ]


async def test_sessions_keep_separate_histories() -> None:
    engine = make_engine()
    first = await engine.create_session()
    second = await engine.create_session()

    await engine.send_turn(first, "only in first", agent="helper")

    assert await engine.history(second) == []


async def test_send_turn_to_unknown_session_raises() -> None:
    engine = make_engine()

    with pytest.raises(SessionNotFound, match="missing"):
        await engine.send_turn("missing", "hi", agent="helper")


async def test_turn_carries_the_usage_reported_by_the_framework() -> None:
    engine = make_engine()
    session_id = await engine.create_session()

    turn = await engine.send_turn(session_id, "hi", agent="helper")

    assert turn.usage == Usage(input_tokens=10, output_tokens=5)


async def test_session_usage_is_the_sum_of_its_turns() -> None:
    engine = make_engine()
    session_id = await engine.create_session()
    other_id = await engine.create_session()

    assert await engine.usage(session_id) == Usage()

    await engine.send_turn(session_id, "one", agent="helper")
    await engine.send_turn(session_id, "two", agent="helper")

    assert await engine.usage(session_id) == Usage(input_tokens=20, output_tokens=10)
    assert await engine.usage(other_id) == Usage()


async def test_turn_records_agent_and_model_with_default_applying() -> None:
    engine = make_engine()
    session_id = await engine.create_session()

    default = await engine.send_turn(session_id, "hi", agent="helper")
    chosen = await engine.send_turn(session_id, "hi", agent="helper", model="large")

    assert (default.agent, default.model) == ("helper", "small")
    assert (chosen.agent, chosen.model) == ("helper", "large")


async def test_disallowed_model_is_rejected_and_nothing_is_stored() -> None:
    engine = make_engine()
    session_id = await engine.create_session()

    with pytest.raises(NotAllowed, match="gigantic"):
        await engine.send_turn(session_id, "hi", agent="helper", model="gigantic")

    assert await engine.history(session_id) == []


async def test_unknown_agent_is_rejected_and_nothing_is_stored() -> None:
    engine = make_engine()
    session_id = await engine.create_session()

    with pytest.raises(NotAllowed, match="ghost"):
        await engine.send_turn(session_id, "hi", agent="ghost")

    assert await engine.history(session_id) == []


async def test_each_agent_runs_on_its_own_framework() -> None:
    agents = {
        "plain": HELPER,
        "loud": HELPER.model_copy(update={"framework": "shout"}),
    }
    engine = Engine({"echo": EchoFramework(), "shout": ShoutFramework()}, agents, InMemoryMemory())
    session_id = await engine.create_session()

    plain = await engine.send_turn(session_id, "hi", agent="plain")
    loud = await engine.send_turn(session_id, "hi", agent="loud")

    assert plain.response[0].parts[0].text == "echo: hi"
    assert loud.response[0].parts[0].text == "HI"


async def test_framework_receives_instructions_and_model_but_history_does_not_store_them() -> None:
    recorder = RecordingFramework()
    engine = Engine({"echo": recorder}, {"helper": HELPER}, InMemoryMemory())
    session_id = await engine.create_session()

    await engine.send_turn(session_id, "hi", agent="helper", model="large")

    assert recorder.calls[0].agent.instructions == "Be brief."
    assert recorder.calls[0].model == "large"
    assert await texts(engine, session_id) == ["hi", "echo: hi"]


def make_failing_engine(error: Exception) -> Engine:
    return Engine({"echo": FailingFramework(error)}, {"helper": HELPER}, InMemoryMemory())


async def test_failed_turn_raises_keeps_usage_and_leaves_history_unchanged() -> None:
    spent = Usage(input_tokens=3, output_tokens=1)
    engine = make_failing_engine(FrameworkFailed("boom", usage=spent))
    session_id = await engine.create_session()

    with pytest.raises(TurnFailed, match="boom"):
        await engine.send_turn(session_id, "hi", agent="helper")

    assert await engine.history(session_id) == []
    assert await engine.usage(session_id) == spent


async def test_unexpected_exception_also_fails_the_turn_with_zero_usage() -> None:
    engine = make_failing_engine(RuntimeError("bug"))
    session_id = await engine.create_session()

    with pytest.raises(TurnFailed, match="bug"):
        await engine.send_turn(session_id, "hi", agent="helper")

    assert await engine.history(session_id) == []
    assert await engine.usage(session_id) == Usage()


async def test_second_turn_in_a_busy_session_is_rejected_but_other_sessions_run() -> None:
    blocker = BlockingFramework()
    engine = Engine({"echo": blocker}, {"helper": HELPER}, InMemoryMemory())
    busy = await engine.create_session()
    other = await engine.create_session()

    async with asyncio.timeout(5):
        first = asyncio.create_task(engine.send_turn(busy, "one", agent="helper"))
        await blocker.started.get()

        with pytest.raises(SessionBusy, match=busy):
            await engine.send_turn(busy, "two", agent="helper")

        second = asyncio.create_task(engine.send_turn(other, "elsewhere", agent="helper"))
        await blocker.started.get()
        blocker.release.set()
        await asyncio.gather(first, second)

    assert await texts(engine, busy) == ["one", "echo: one"]
    assert await texts(engine, other) == [
        "elsewhere",
        "echo: elsewhere",
    ]


async def test_session_accepts_a_new_turn_after_a_failed_one() -> None:
    agents = {"flaky": HELPER.model_copy(update={"framework": "broken"}), "steady": HELPER}
    frameworks: dict[str, Framework] = {
        "broken": FailingFramework(RuntimeError("bug")),
        "echo": EchoFramework(),
    }
    engine = Engine(frameworks, agents, InMemoryMemory())
    session_id = await engine.create_session()

    with pytest.raises(TurnFailed):
        await engine.send_turn(session_id, "lost", agent="flaky")
    await engine.send_turn(session_id, "kept", agent="steady")

    assert await texts(engine, session_id) == ["kept", "echo: kept"]


def test_engine_rejects_an_agent_naming_an_unknown_framework_at_construction() -> None:
    agents = {"lost": HELPER.model_copy(update={"framework": "nowhere"})}

    with pytest.raises(ConfigError, match=r"lost.*nowhere"):
        Engine({"echo": EchoFramework()}, agents, InMemoryMemory())


@pytest.mark.parametrize(
    ("error", "described"),
    [(TimeoutError(), "TimeoutError"), (RuntimeError("bug"), "RuntimeError: bug")],
)
async def test_failure_text_names_the_exception_type_even_without_a_message(
    error: Exception, described: str
) -> None:
    memory = InMemoryMemory()
    engine = Engine({"echo": FailingFramework(error)}, {"helper": HELPER}, memory)
    session_id = await engine.create_session()

    with pytest.raises(TurnFailed) as raised:
        await engine.send_turn(session_id, "hi", agent="helper")

    assert str(raised.value) == described
    assert [turn.error for turn in await memory.turns(session_id)] == [described]
