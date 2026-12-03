"""Tests of a Session's Turns, history and usage."""

import asyncio
from typing import Any

import pytest

from buckwheat.cost import Cost
from buckwheat.exceptions import (
    AgentFailedError,
    NotAllowedError,
    SessionBusyError,
    SessionNotFoundError,
    ToolFailedError,
    TurnFailedError,
)
from buckwheat.manager import SessionManager
from buckwheat.memory.in_memory import InMemoryMemory
from buckwheat.messages import Message, TextPart
from buckwheat.session import Session
from buckwheat.spend import Spend
from buckwheat.tools.base import Tool
from buckwheat.usage import Usage
from fakes import (
    FAKE_COST,
    FAKE_USAGE,
    HELPER,
    LARGE,
    MODELS,
    BlockingAgent,
    FailingAgent,
    FailsOnceAgent,
    RecordingAgent,
    ReturningAgent,
    SilentAgent,
    SlowWriteMemory,
    make_failing_manager,
    make_manager,
    make_session,
)


async def texts(session: Session) -> list[str]:
    return [message.text for message in await session.history()]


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
    assert turn.cost == FAKE_COST


async def test_session_usage_is_the_sum_of_its_turns() -> None:
    manager = make_manager()
    session = await manager.create_session("helper")
    other = await manager.create_session("helper")

    assert await session.usage() == Usage()

    await session.send_turn("one")
    await session.send_turn("two")

    assert await session.usage() == Usage(input_tokens=20, output_tokens=10)
    assert await other.usage() == Usage()


async def test_turn_records_the_litellm_id_of_the_model_with_the_default_applying() -> None:
    session = await make_session()

    default_turn = await session.send_turn("hi")
    chosen_turn = await session.send_turn("hi", requested_model_name="large")

    assert default_turn.requested_model_id == "test/small"
    assert chosen_turn.requested_model_id == "test/large"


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
    manager = SessionManager({"lost": lost}, MODELS, {}, InMemoryMemory())
    session = await manager.create_session("lost")

    with pytest.raises(NotAllowedError, match="Unknown model 'gigantic'"):
        await session.send_turn("hi")


async def test_agent_runs_on_the_requested_model_and_history_keeps_only_the_conversation() -> None:
    recorder = RecordingAgent(instructions="Be brief.", model_name="small")
    manager = make_manager(recorder)
    session = await manager.create_session("helper")

    await session.send_turn("hi", requested_model_name="large")

    assert recorder.calls[0].history[0].text == "hi"
    assert recorder.calls[0].model == LARGE
    assert await texts(session) == ["hi", "echo: hi"]


async def test_agent_receives_the_tools_it_names() -> None:
    add = Tool.build_plugin({"type": "python", "path": "tool_samples:add"})
    other = Tool.build_plugin({"type": "python", "path": "tool_samples:greet"})
    recorder = RecordingAgent(instructions="Be brief.", model_name="small", tool_names=["add"])
    manager = make_manager(recorder, tools={"add": add, "greet": other})
    session = await manager.create_session("helper")

    await session.send_turn("hi")

    assert recorder.calls[0].tools == {"add": add}


async def test_a_message_over_the_limit_is_refused_before_anything_runs() -> None:
    recorder = RecordingAgent(instructions="Be brief.", model_name="small")
    memory = InMemoryMemory()
    session = await make_manager(recorder, memory=memory, max_user_message_chars=5).create_session(
        "helper"
    )

    with pytest.raises(NotAllowedError, match="Cannot send message: 6 characters, the limit is 5"):
        await session.send_turn("abcdef")

    assert recorder.calls == []
    assert await memory.list_turns(session.session_id) == []


@pytest.mark.parametrize("text", ["", "   ", "\n\t "])
async def test_an_empty_or_blank_message_is_refused_and_nothing_is_stored(text: str) -> None:
    session = await make_manager().create_session("helper")

    with pytest.raises(NotAllowedError, match="Cannot send message: it is empty"):
        await session.send_turn(text)

    assert await session.history() == []


async def test_a_message_at_the_limit_runs() -> None:
    session = await make_manager(max_user_message_chars=5).create_session("helper")

    turn = await session.send_turn("abcde")

    assert turn.error_message is None


async def test_an_offered_tool_list_replaces_the_agents_tools_and_is_stored_on_the_turn() -> None:
    add = Tool.build_plugin({"type": "python", "path": "tool_samples:add"})
    greet = Tool.build_plugin({"type": "python", "path": "tool_samples:greet"})
    recorder = RecordingAgent(instructions="Be brief.", model_name="small", tool_names=["add"])
    session = await make_manager(recorder, tools={"add": add, "greet": greet}).create_session(
        "helper"
    )

    default_turn = await session.send_turn("hi")
    replaced_turn = await session.send_turn("hi", offered_tool_names=["greet"])
    none_turn = await session.send_turn("hi", offered_tool_names=[])

    assert [call.tools for call in recorder.calls] == [{"add": add}, {"greet": greet}, {}]
    assert [t.offered_tool_names for t in (default_turn, replaced_turn, none_turn)] == [
        ["add"],
        ["greet"],
        [],
    ]


async def test_an_offered_tool_that_is_not_configured_is_not_allowed() -> None:
    recorder = RecordingAgent(instructions="Be brief.", model_name="small")
    session = await make_manager(recorder).create_session("helper")

    with pytest.raises(NotAllowedError, match="Unknown tool 'gone'"):
        await session.send_turn("hi", offered_tool_names=["gone"])

    assert recorder.calls == []
    assert await texts(session) == []


async def test_agent_without_tool_names_receives_no_tools() -> None:
    recorder = RecordingAgent(instructions="Be brief.", model_name="small")
    session = await make_manager(recorder).create_session("helper")

    await session.send_turn("hi")

    assert recorder.calls[0].tools == {}


async def test_an_agent_naming_a_tool_that_is_not_configured_is_not_allowed() -> None:
    recorder = RecordingAgent(instructions="Be brief.", model_name="small", tool_names=["gone"])
    session = await make_manager(recorder).create_session("helper")

    with pytest.raises(NotAllowedError, match="Unknown tool 'gone'"):
        await session.send_turn("hi")

    assert recorder.calls == []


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
    manager = make_failing_manager(
        AgentFailedError("boom"), {"test/small": Spend(usage=spent, cost=FAKE_COST)}
    )
    session = await manager.create_session("helper")

    with pytest.raises(TurnFailedError, match="boom"):
        await session.send_turn("hi")

    assert await session.history() == []
    assert await session.usage() == spent


async def test_unexpected_exception_also_fails_the_turn_with_zero_usage() -> None:
    manager = make_failing_manager(RuntimeError("bug"))
    session = await manager.create_session("helper")

    with pytest.raises(TurnFailedError, match=r"^RuntimeError$"):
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
    [
        (TimeoutError(), "TimeoutError"),
        (RuntimeError("bug"), "RuntimeError"),  # the text of a foreign error is not public
        (
            ToolFailedError("Cannot run 'x': timed out"),
            "ToolFailedError: Cannot run 'x': timed out",
        ),
    ],
)
async def test_failure_text_names_the_exception_type_and_the_text_only_of_our_own_errors(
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


async def test_a_completed_turn_stores_the_context_its_last_model_call_ended_with() -> None:
    memory = InMemoryMemory()
    session = await make_manager(HELPER, memory=memory).create_session("helper")
    assert await memory.get_context_tokens(session.session_id) is None

    await session.send_turn("hi")

    expected = FAKE_USAGE.input_tokens + FAKE_USAGE.output_tokens
    assert await memory.get_context_tokens(session.session_id) == expected


async def test_a_turn_with_no_model_call_leaves_the_stored_context_alone() -> None:
    memory = InMemoryMemory()
    session = await make_manager(HELPER, memory=memory).create_session("helper")
    await session.send_turn("works")
    stored = await memory.get_context_tokens(session.session_id)
    silent = SilentAgent(instructions="Be brief.", model_name="small")
    same_session = await make_manager(silent, memory=memory).get_session(session.session_id)

    turn = await same_session.send_turn("no model needed")

    assert turn.spend == {}
    assert stored is not None
    assert await memory.get_context_tokens(session.session_id) == stored


async def test_a_failed_turn_leaves_the_stored_context_alone() -> None:
    memory = InMemoryMemory()
    session = await make_manager(HELPER, memory=memory).create_session("helper")
    await session.send_turn("works")
    stored = await memory.get_context_tokens(session.session_id)
    failing = FailingAgent(
        instructions="Be brief.",
        model_name="small",
        error=RuntimeError("x"),
        spent={},
    )
    same_session = await make_manager(failing, memory=memory).get_session(session.session_id)

    with pytest.raises(TurnFailedError):
        await same_session.send_turn("fails")

    assert stored is not None
    assert await memory.get_context_tokens(session.session_id) == stored


SPENT = {"test/small": Spend(usage=Usage(input_tokens=3, output_tokens=2), cost=Cost(usd=0.5))}


async def test_a_cancelled_turn_is_stored_as_failed_with_the_spend_of_its_finished_calls() -> None:
    blocker = BlockingAgent(instructions="Be brief.", model_name="small", spent=SPENT)
    session = await make_manager(blocker).create_session("helper")
    task = asyncio.create_task(session.send_turn("hi"))
    await blocker.started.get()

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    [stored] = await session._memory.list_turns(session.session_id)
    assert stored.error_message == "CancelledError"
    assert stored.user_message.text == "hi"
    assert stored.response_messages == []
    assert stored.spend == SPENT
    assert await session.history() == []
    assert await session.usage() == SPENT["test/small"].usage


async def test_a_cancelled_turn_leaves_the_context_size_alone_and_frees_the_session() -> None:
    blocker = BlockingAgent(instructions="Be brief.", model_name="small", spent=SPENT)
    session = await make_manager(blocker).create_session("helper")
    blocker.release.set()
    await session.send_turn("one")
    context_before = await session._memory.get_context_tokens(session.session_id)
    blocker.release.clear()
    task = asyncio.create_task(session.send_turn("two"))
    await blocker.started.get()  # the first run's signal
    await blocker.started.get()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert await session._memory.get_context_tokens(session.session_id) == context_before
    blocker.release.set()
    turn = await session.send_turn("three")

    assert turn.error_message is None
    assert [m.text for m in await session.history() if m.role == "user"] == ["one", "three"]


async def test_a_cancellation_during_a_slow_save_stops_it_and_frees_the_session() -> None:
    memory = SlowWriteMemory()
    session = await make_manager(memory=memory).create_session("helper")
    task = asyncio.create_task(session.send_turn("first"))
    await memory.writing.wait()

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await session.send_turn("second")

    stored = await memory.list_turns(session.session_id)
    assert [turn.user_message.text for turn in stored] == ["second"]


@pytest.mark.parametrize("response", [None, "a text", ["a text"]])
async def test_an_agent_that_returns_no_list_of_messages_fails_the_turn_which_is_stored(
    response: Any,
) -> None:
    memory = InMemoryMemory()
    agent = ReturningAgent(instructions="Be brief.", model_name="small", response=response)
    session = await make_manager(agent, memory=memory).create_session("helper")
    expected = "AgentFailedError: Cannot run agent: it did not return a list of Messages"

    with pytest.raises(TurnFailedError) as caught:
        await session.send_turn("hi")

    assert str(caught.value) == expected
    [stored] = await memory.list_turns(session.session_id)
    assert stored.error_message == expected
