import asyncio

import pytest

from agent.agent import Agent
from agent.engine import Engine
from agent.exceptions import (
    ConfigError,
    FrameworkFailedError,
    NotAllowedError,
    SessionBusyError,
    SessionNotFoundError,
    TurnFailedError,
)
from agent.frameworks.base import Framework
from agent.memory.in_memory import InMemoryMemory
from agent.messages import Message, TextPart
from agent.model import Model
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
    framework_name="echo",
    allowed_model_names=["small", "large"],
    default_model_name="small",
)


SMALL = Model(litellm_model_id="test/small")
LARGE = Model(litellm_model_id="test/large", litellm_params={"temperature": 0.2})
MODELS = {"small": SMALL, "large": LARGE}


def make_engine() -> Engine:
    return Engine({"echo": EchoFramework()}, {"helper": HELPER}, MODELS, InMemoryMemory())


async def texts(engine: Engine, session_id: str) -> list[str]:
    return [message.parts[0].text for message in await engine.history(session_id)]


async def test_send_turn_returns_the_user_message_and_the_echoed_response_messages() -> None:
    engine = make_engine()
    session_id = await engine.create_session()

    turn = await engine.send_turn(session_id, "hi", agent_name="helper")

    assert turn.user_message == Message(role="user", parts=[TextPart(text="hi")])
    assert turn.response_messages == [Message(role="assistant", parts=[TextPart(text="echo: hi")])]


async def test_history_accumulates_across_turns_in_order() -> None:
    engine = make_engine()
    session_id = await engine.create_session()

    await engine.send_turn(session_id, "one", agent_name="helper")
    await engine.send_turn(session_id, "two", agent_name="helper")

    assert await texts(engine, session_id) == [
        "one",
        "echo: one",
        "two",
        "echo: two",
    ]


async def test_sessions_keep_separate_histories() -> None:
    engine = make_engine()
    first_session_id = await engine.create_session()
    second_session_id = await engine.create_session()

    await engine.send_turn(first_session_id, "only in first", agent_name="helper")

    assert await engine.history(second_session_id) == []


async def test_send_turn_to_unknown_session_raises() -> None:
    engine = make_engine()

    with pytest.raises(SessionNotFoundError, match="missing"):
        await engine.send_turn("missing", "hi", agent_name="helper")


async def test_turn_carries_the_usage_reported_by_the_framework() -> None:
    engine = make_engine()
    session_id = await engine.create_session()

    turn = await engine.send_turn(session_id, "hi", agent_name="helper")

    assert turn.usage == Usage(input_tokens=10, output_tokens=5)


async def test_session_usage_is_the_sum_of_its_turns() -> None:
    engine = make_engine()
    session_id = await engine.create_session()
    other_id = await engine.create_session()

    assert await engine.usage(session_id) == Usage()

    await engine.send_turn(session_id, "one", agent_name="helper")
    await engine.send_turn(session_id, "two", agent_name="helper")

    assert await engine.usage(session_id) == Usage(input_tokens=20, output_tokens=10)
    assert await engine.usage(other_id) == Usage()


async def test_turn_records_agent_and_model_with_default_applying() -> None:
    engine = make_engine()
    session_id = await engine.create_session()

    default_turn = await engine.send_turn(session_id, "hi", agent_name="helper")
    chosen_turn = await engine.send_turn(
        session_id, "hi", agent_name="helper", requested_model_name="large"
    )

    assert (default_turn.agent_name, default_turn.model_name) == ("helper", "small")
    assert (chosen_turn.agent_name, chosen_turn.model_name) == ("helper", "large")


async def test_disallowed_model_is_rejected_and_nothing_is_stored() -> None:
    engine = make_engine()
    session_id = await engine.create_session()

    with pytest.raises(NotAllowedError, match="gigantic"):
        await engine.send_turn(
            session_id, "hi", agent_name="helper", requested_model_name="gigantic"
        )

    assert await engine.history(session_id) == []


async def test_unknown_agent_is_rejected_and_nothing_is_stored() -> None:
    engine = make_engine()
    session_id = await engine.create_session()

    with pytest.raises(NotAllowedError, match="ghost"):
        await engine.send_turn(session_id, "hi", agent_name="ghost")

    assert await engine.history(session_id) == []


async def test_each_agent_runs_on_its_own_framework() -> None:
    agents = {
        "plain": HELPER,
        "loud": HELPER.model_copy(update={"framework_name": "shout"}),
    }
    frameworks: dict[str, Framework] = {"echo": EchoFramework(), "shout": ShoutFramework()}
    engine = Engine(frameworks, agents, MODELS, InMemoryMemory())
    session_id = await engine.create_session()

    plain_turn = await engine.send_turn(session_id, "hi", agent_name="plain")
    loud_turn = await engine.send_turn(session_id, "hi", agent_name="loud")

    assert plain_turn.response_messages[0].parts[0].text == "echo: hi"
    assert loud_turn.response_messages[0].parts[0].text == "HI"


async def test_framework_receives_instructions_and_model_but_history_does_not_store_them() -> None:
    recorder = RecordingFramework()
    engine = Engine({"echo": recorder}, {"helper": HELPER}, MODELS, InMemoryMemory())
    session_id = await engine.create_session()

    await engine.send_turn(session_id, "hi", agent_name="helper", requested_model_name="large")

    assert recorder.calls[0].agent.instructions == "Be brief."
    assert recorder.calls[0].model == LARGE
    assert await texts(engine, session_id) == ["hi", "echo: hi"]


def make_failing_engine(error: Exception) -> Engine:
    return Engine({"echo": FailingFramework(error)}, {"helper": HELPER}, MODELS, InMemoryMemory())


async def test_failed_turn_raises_keeps_usage_and_leaves_history_unchanged() -> None:
    spent = Usage(input_tokens=3, output_tokens=1)
    engine = make_failing_engine(FrameworkFailedError("boom", usage=spent))
    session_id = await engine.create_session()

    with pytest.raises(TurnFailedError, match="boom"):
        await engine.send_turn(session_id, "hi", agent_name="helper")

    assert await engine.history(session_id) == []
    assert await engine.usage(session_id) == spent


async def test_unexpected_exception_also_fails_the_turn_with_zero_usage() -> None:
    engine = make_failing_engine(RuntimeError("bug"))
    session_id = await engine.create_session()

    with pytest.raises(TurnFailedError, match="bug"):
        await engine.send_turn(session_id, "hi", agent_name="helper")

    assert await engine.history(session_id) == []
    assert await engine.usage(session_id) == Usage()


async def test_second_turn_in_a_busy_session_is_rejected_but_other_sessions_run() -> None:
    blocker = BlockingFramework()
    engine = Engine({"echo": blocker}, {"helper": HELPER}, MODELS, InMemoryMemory())
    busy_session_id = await engine.create_session()
    other_session_id = await engine.create_session()

    async with asyncio.timeout(5):
        first_turn_task = asyncio.create_task(
            engine.send_turn(busy_session_id, "one", agent_name="helper")
        )
        await blocker.started.get()

        with pytest.raises(SessionBusyError, match=busy_session_id):
            await engine.send_turn(busy_session_id, "two", agent_name="helper")

        second_turn_task = asyncio.create_task(
            engine.send_turn(other_session_id, "elsewhere", agent_name="helper")
        )
        await blocker.started.get()
        blocker.release.set()
        await asyncio.gather(first_turn_task, second_turn_task)

    assert await texts(engine, busy_session_id) == ["one", "echo: one"]
    assert await texts(engine, other_session_id) == [
        "elsewhere",
        "echo: elsewhere",
    ]


async def test_session_accepts_a_new_turn_after_a_failed_one() -> None:
    agents = {"flaky": HELPER.model_copy(update={"framework_name": "broken"}), "steady": HELPER}
    frameworks: dict[str, Framework] = {
        "broken": FailingFramework(RuntimeError("bug")),
        "echo": EchoFramework(),
    }
    engine = Engine(frameworks, agents, MODELS, InMemoryMemory())
    session_id = await engine.create_session()

    with pytest.raises(TurnFailedError):
        await engine.send_turn(session_id, "lost", agent_name="flaky")
    await engine.send_turn(session_id, "kept", agent_name="steady")

    assert await texts(engine, session_id) == ["kept", "echo: kept"]


def test_engine_rejects_an_agent_naming_an_unknown_framework_at_construction() -> None:
    agents = {"lost": HELPER.model_copy(update={"framework_name": "nowhere"})}

    with pytest.raises(ConfigError, match=r"lost.*nowhere"):
        Engine({"echo": EchoFramework()}, agents, MODELS, InMemoryMemory())


@pytest.mark.parametrize(
    ("error", "expected_error_message"),
    [(TimeoutError(), "TimeoutError"), (RuntimeError("bug"), "RuntimeError: bug")],
)
async def test_failure_text_names_the_exception_type_even_without_a_message(
    error: Exception, expected_error_message: str
) -> None:
    memory = InMemoryMemory()
    engine = Engine({"echo": FailingFramework(error)}, {"helper": HELPER}, MODELS, memory)
    session_id = await engine.create_session()

    with pytest.raises(TurnFailedError) as raised:
        await engine.send_turn(session_id, "hi", agent_name="helper")

    assert str(raised.value) == expected_error_message
    assert [turn.error_message for turn in await memory.list_turns(session_id)] == [
        expected_error_message
    ]


def test_engine_rejects_an_agent_naming_an_unknown_model_at_construction() -> None:
    agents = {"lost": HELPER.model_copy(update={"allowed_model_names": ["small", "gigantic"]})}

    with pytest.raises(ConfigError, match=r"lost.*gigantic"):
        Engine({"echo": EchoFramework()}, agents, MODELS, InMemoryMemory())
