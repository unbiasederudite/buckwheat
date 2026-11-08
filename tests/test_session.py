import asyncio

import pytest

from agent.exceptions import (
    AgentFailedError,
    NotAllowedError,
    SessionBusyError,
    SessionNotFoundError,
    TurnFailedError,
)
from agent.manager import SessionManager
from agent.memory.in_memory import InMemoryMemory
from agent.messages import Message, TextPart
from agent.session import Session
from agent.usage import Usage
from fakes import (
    HELPER,
    LARGE,
    MODELS,
    UNKNOWN_COST,
    BlockingAgent,
    FailingAgent,
    FailsOnceAgent,
    RecordingAgent,
    make_failing_manager,
    make_manager,
    make_session,
)


async def texts(session: Session) -> list[str]:
    return [message.parts[0].text for message in await session.history()]


async def test_send_turn_returns_the_user_message_and_the_echoed_response_messages() -> None:
    session = await make_session()

    turn = await session.send_turn("hi")

    assert turn.user_message == Message(role="user", parts=[TextPart(text="hi")])
    assert turn.response_messages == [Message(role="assistant", parts=[TextPart(text="echo: hi")])]


async def test_the_session_id_cannot_be_reassigned() -> None:
    session = await make_session()
    original_id = session.session_id

    with pytest.raises(AttributeError):
        session.session_id = "other"  # type: ignore[misc]

    assert session.session_id == original_id


async def test_history_accumulates_across_turns_in_order() -> None:
    session = await make_session()

    await session.send_turn("one")
    await session.send_turn("two")

    assert await texts(session) == ["one", "echo: one", "two", "echo: two"]


async def test_turn_carries_the_usage_reported_by_the_agent() -> None:
    session = await make_session()

    turn = await session.send_turn("hi")

    assert turn.usage == Usage(input_tokens=10, output_tokens=5)
    assert turn.cost == UNKNOWN_COST


async def test_session_usage_is_the_sum_of_its_turns() -> None:
    manager = make_manager()
    session = await manager.create_session("helper")
    other = await manager.create_session("helper")

    assert await session.usage() == Usage()

    await session.send_turn("one")
    await session.send_turn("two")

    assert await session.usage() == Usage(input_tokens=20, output_tokens=10)
    assert await other.usage() == Usage()


async def test_turn_records_the_model_with_the_default_applying() -> None:
    session = await make_session()

    default_turn = await session.send_turn("hi")
    chosen_turn = await session.send_turn("hi", requested_model_name="large")

    assert default_turn.model_name == "small"
    assert chosen_turn.model_name == "large"


@pytest.mark.parametrize("requested_model_name", ["gigantic", ""])
async def test_an_unknown_requested_model_is_rejected_and_nothing_is_stored(
    requested_model_name: str,
) -> None:
    session = await make_session()

    with pytest.raises(NotAllowedError, match=f"Unknown model '{requested_model_name}'"):
        await session.send_turn("hi", requested_model_name=requested_model_name)

    assert await session.history() == []


async def test_an_agent_whose_own_model_is_unknown_is_rejected_naming_the_model() -> None:
    lost = HELPER.model_copy(update={"model_name": "gigantic"})
    manager = SessionManager({"lost": lost}, MODELS, InMemoryMemory())
    session = await manager.create_session("lost")

    with pytest.raises(NotAllowedError, match="Unknown model 'gigantic'"):
        await session.send_turn("hi")


async def test_agent_runs_on_the_requested_model_and_history_keeps_only_the_conversation() -> None:
    recorder = RecordingAgent(instructions="Be brief.", model_name="small")
    manager = make_manager(recorder)
    session = await manager.create_session("helper")

    await session.send_turn("hi", requested_model_name="large")

    assert recorder.calls[0].history[0].parts[0].text == "hi"
    assert recorder.calls[0].model == LARGE
    assert await texts(session) == ["hi", "echo: hi"]


async def test_agent_receives_the_model_with_the_agents_params_merged_in() -> None:
    params = {"temperature": 0.9, "max_tokens": 50}
    recorder = RecordingAgent(instructions="Be brief.", model_name="small", model_params=params)
    manager = make_manager(recorder)
    session = await manager.create_session("helper")

    await session.send_turn("hi", requested_model_name="large")
    await session.send_turn("hi", requested_model_name="small")

    assert [call.model.litellm_params for call in recorder.calls] == [
        {"temperature": 0.9, "max_tokens": 50},
        {"temperature": 0.9, "max_tokens": 50},
    ]
    assert recorder.calls[0].model.litellm_model_id == "test/large"


async def test_failed_turn_raises_keeps_usage_and_leaves_history_unchanged() -> None:
    spent = Usage(input_tokens=3, output_tokens=1)
    manager = make_failing_manager(AgentFailedError("boom", usage=spent))
    session = await manager.create_session("helper")

    with pytest.raises(TurnFailedError, match="boom"):
        await session.send_turn("hi")

    assert await session.history() == []
    assert await session.usage() == spent


async def test_unexpected_exception_also_fails_the_turn_with_zero_usage() -> None:
    manager = make_failing_manager(RuntimeError("bug"))
    session = await manager.create_session("helper")

    with pytest.raises(TurnFailedError, match="bug"):
        await session.send_turn("hi")

    assert await session.history() == []
    assert await session.usage() == Usage()


async def test_second_turn_in_a_busy_session_is_rejected_but_other_sessions_run() -> None:
    blocker = BlockingAgent(instructions="Be brief.", model_name="small")
    manager = make_manager(blocker)
    busy = await manager.create_session("helper")
    other = await manager.create_session("helper")

    async with asyncio.timeout(5):
        first_turn_task = asyncio.create_task(busy.send_turn("one"))
        await blocker.started.get()

        with pytest.raises(SessionBusyError, match=busy.session_id):
            await busy.send_turn("two")

        second_turn_task = asyncio.create_task(other.send_turn("elsewhere"))
        await blocker.started.get()
        blocker.release.set()
        await asyncio.gather(first_turn_task, second_turn_task)

    assert await texts(busy) == ["one", "echo: one"]
    assert await texts(other) == ["elsewhere", "echo: elsewhere"]


async def test_session_accepts_a_new_turn_after_a_failed_one() -> None:
    agent = FailsOnceAgent(instructions="Be brief.", model_name="small")
    manager = make_manager(agent)
    session = await manager.create_session("helper")

    with pytest.raises(TurnFailedError):
        await session.send_turn("lost")
    await session.send_turn("kept")

    assert await texts(session) == ["kept", "echo: kept"]


@pytest.mark.parametrize(
    ("error", "expected_error_message"),
    [(TimeoutError(), "TimeoutError"), (RuntimeError("bug"), "RuntimeError: bug")],
)
async def test_failure_text_names_the_exception_type_even_without_a_message(
    error: Exception, expected_error_message: str
) -> None:
    memory = InMemoryMemory()
    agent = FailingAgent(instructions="Be brief.", model_name="small", error=error)
    manager = make_manager(agent, memory=memory)
    session = await manager.create_session("helper")

    with pytest.raises(TurnFailedError) as raised:
        await session.send_turn("hi")

    assert str(raised.value) == expected_error_message
    assert [turn.error_message for turn in await memory.list_turns(session.session_id)] == [
        expected_error_message
    ]


async def test_a_session_deleted_from_the_memory_raises_when_read() -> None:
    memory = InMemoryMemory()
    manager = make_manager(HELPER, memory=memory)
    session = await manager.create_session("helper")
    await memory.delete_session(session.session_id)

    with pytest.raises(SessionNotFoundError, match=session.session_id):
        await session.history()
