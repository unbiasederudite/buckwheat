"""Tests of a Session's Turns, history and usage."""

import asyncio
from typing import Any

import pytest

from buckwheat.exceptions import (
    AgentFailedError,
    NotAllowedError,
    SessionBusyError,
    SessionNotFoundError,
    ToolFailedError,
    TurnFailedError,
)
from buckwheat.message import Message, TextPart
from buckwheat.model.spend import Spend
from buckwheat.session_stores.in_memory import InMemorySessionStore
from fakes import (
    FAKE_COST_USD,
    FAKE_SPEND,
    FAKE_TOKENS,
    HELPER,
    LARGE,
    SMALL,
    AgentSession,
    BlockingAgent,
    FailingAgent,
    FailsOnceAgent,
    RecordingAgent,
    ReturningAgent,
    SilentAgent,
    SlowWriteStore,
    by_model,
    make_failing_session,
    make_harness,
    make_session,
    python_tool,
    reopen_session,
    start_session,
    tokens,
    without_ids,
)


async def texts(session: AgentSession) -> list[str]:
    return [message.text for message in await session.get_messages()]


async def test_run_turn_returns_the_user_message_and_the_echoed_response_messages() -> None:
    session = await make_session()

    turn = await session.run_turn("hi")

    assert without_ids([turn.user_message]) == without_ids(
        [Message(role="user", parts=[TextPart(text="hi")])]
    )
    assert without_ids(turn.response_messages) == without_ids(
        [Message(role="assistant", parts=[TextPart(text="echo: hi")])]
    )


async def test_the_session_id_cannot_be_reassigned() -> None:
    session = await make_session()
    original_id = session.id

    with pytest.raises(AttributeError):
        session.id = "other"  # type: ignore[misc]

    assert session.id == original_id


async def test_history_accumulates_across_turns_in_order() -> None:
    session = await make_session()

    await session.run_turn("one")
    await session.run_turn("two")

    assert await texts(session) == ["one", "echo: one", "two", "echo: two"]


async def test_turn_carries_the_usage_reported_by_the_agent() -> None:
    session = await make_session()

    turn = await session.run_turn("hi")

    assert tokens(turn.spend) == (10, 5)
    assert turn.spend.cost_usd == FAKE_COST_USD


async def test_session_usage_is_the_sum_of_its_turns() -> None:
    harness = make_harness()
    session = await start_session(harness, HELPER)
    other = await start_session(harness, HELPER)

    assert await session.get_spend() == Spend()

    await session.run_turn("one")
    await session.run_turn("two")

    assert tokens(await session.get_spend()) == (20, 10)
    assert await other.get_spend() == Spend()


async def test_the_spend_names_the_model_that_ran_with_the_default_applying() -> None:
    session = await make_session()

    default_turn = await session.run_turn("hi")
    chosen_turn = await session.run_turn("hi", model=LARGE)

    assert list(by_model(default_turn)) == ["test/small"]
    assert list(by_model(chosen_turn)) == ["test/large"]


async def test_agent_runs_on_the_requested_model_and_history_keeps_only_the_conversation() -> None:
    recorder = RecordingAgent(instructions="Be brief.", name="helper", model=SMALL)
    session = await make_session(recorder)

    await session.run_turn("hi", model=LARGE)

    assert recorder.calls[0].messages[0].text == "hi"
    assert recorder.calls[0].model == LARGE
    assert await texts(session) == ["hi", "echo: hi"]


async def test_agent_receives_its_own_tools_by_name() -> None:
    add = python_tool("add")
    recorder = RecordingAgent(name="helper", instructions="Be brief.", model=SMALL, tools=[add])
    session = await make_session(recorder)

    await session.run_turn("hi")

    assert recorder.calls[0].tools == {"add": add}


@pytest.mark.parametrize("text", ["", "   ", "\n\t "])
async def test_an_empty_or_blank_message_is_refused_and_nothing_is_stored(text: str) -> None:
    session = await make_session()

    with pytest.raises(NotAllowedError, match="Cannot send message: it is empty"):
        await session.run_turn(text)

    assert await session.get_messages() == []


async def test_an_offered_tool_list_replaces_the_agents_tools() -> None:
    add = python_tool("add")
    greet = python_tool("greet")
    recorder = RecordingAgent(name="helper", instructions="Be brief.", model=SMALL, tools=[add])
    session = await make_session(recorder)

    await session.run_turn("hi")
    await session.run_turn("hi", tools=[greet])
    await session.run_turn("hi", tools=[])

    assert [call.tools for call in recorder.calls] == [{"add": add}, {"greet": greet}, {}]


async def test_agent_without_tools_receives_no_tools() -> None:
    recorder = RecordingAgent(name="helper", instructions="Be brief.", model=SMALL)
    session = await make_session(recorder)

    await session.run_turn("hi")

    assert recorder.calls[0].tools == {}


async def test_agent_receives_the_model_with_the_agents_params_merged_in() -> None:
    params = {"temperature": 0.9, "max_tokens": 50}
    recorder = RecordingAgent(
        instructions="Be brief.", name="helper", model=SMALL, model_params=params
    )
    session = await make_session(recorder)

    await session.run_turn("hi", model=LARGE)
    await session.run_turn("hi", model=SMALL)

    assert [call.model.litellm_params for call in recorder.calls] == [
        {"temperature": 0.9, "max_tokens": 50},
        {"temperature": 0.9, "max_tokens": 50},
    ]
    assert recorder.calls[0].model.litellm_id == "test/large"


async def test_failed_turn_raises_keeps_usage_and_leaves_history_unchanged() -> None:
    spent = Spend(input_tokens=3, output_tokens=1)
    session = await make_failing_session(
        AgentFailedError("boom"),
        {"test/small": spent.model_copy(update={"cost_usd": FAKE_COST_USD})},
    )

    with pytest.raises(TurnFailedError, match="boom"):
        await session.run_turn("hi")

    assert await session.get_messages() == []
    assert tokens(await session.get_spend()) == (3, 1)


async def test_unexpected_exception_also_fails_the_turn_with_zero_usage() -> None:
    session = await make_failing_session(RuntimeError("bug"))

    with pytest.raises(TurnFailedError, match=r"^RuntimeError$"):
        await session.run_turn("hi")

    assert await session.get_messages() == []
    assert await session.get_spend() == Spend()


async def test_second_turn_in_a_busy_session_is_rejected_but_other_sessions_run() -> None:
    blocker = BlockingAgent(instructions="Be brief.", name="helper", model=SMALL)
    harness = make_harness(blocker)
    busy = await start_session(harness, blocker)
    other = await start_session(harness, blocker)

    async with asyncio.timeout(5):
        first_turn_task = asyncio.create_task(busy.run_turn("one"))
        await blocker.started.get()

        with pytest.raises(SessionBusyError, match=busy.id):
            await busy.run_turn("two")

        second_turn_task = asyncio.create_task(other.run_turn("elsewhere"))
        await blocker.started.get()
        blocker.release.set()
        await asyncio.gather(first_turn_task, second_turn_task)

    assert await texts(busy) == ["one", "echo: one"]
    assert await texts(other) == ["elsewhere", "echo: elsewhere"]


async def test_a_blank_message_is_refused_before_the_session_is_claimed() -> None:
    blocker = BlockingAgent(instructions="Be brief.", name="helper", model=SMALL)
    busy = await start_session(make_harness(blocker), blocker)

    async with asyncio.timeout(5):
        first_turn_task = asyncio.create_task(busy.run_turn("one"))
        await blocker.started.get()

        with pytest.raises(NotAllowedError, match="it is empty"):
            await busy.run_turn(" ")

        blocker.release.set()
        await first_turn_task


async def test_session_accepts_a_new_turn_after_a_failed_one() -> None:
    agent = FailsOnceAgent(instructions="Be brief.", name="helper", model=SMALL)
    session = await make_session(agent)

    with pytest.raises(TurnFailedError):
        await session.run_turn("lost")
    await session.run_turn("kept")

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
    store = InMemorySessionStore()
    agent = FailingAgent(instructions="Be brief.", name="helper", model=SMALL, error=error)
    session = await make_session(agent, store=store)

    with pytest.raises(TurnFailedError) as raised:
        await session.run_turn("hi")

    assert str(raised.value) == expected_error_message
    assert (await store.get_conversation(session.id)).turns == []  # no model call, nothing stored


async def test_a_session_deleted_from_the_session_store_raises_when_read() -> None:
    store = InMemorySessionStore()
    session = await make_session(HELPER, store=store)
    await store.delete_session(session.id)

    with pytest.raises(SessionNotFoundError, match=session.id):
        await session.get_messages()


async def test_a_completed_turn_stores_the_context_its_last_model_call_ended_with() -> None:
    store = InMemorySessionStore()
    session = await make_session(HELPER, store=store)
    assert (await store.get_conversation(session.id)).context_size is None

    await session.run_turn("hi")

    expected = sum(FAKE_TOKENS)
    assert (await store.get_conversation(session.id)).context_size == expected


async def test_a_turn_with_no_model_call_leaves_the_stored_context_alone() -> None:
    store = InMemorySessionStore()
    session = await make_session(HELPER, store=store)
    await session.run_turn("works")
    stored = (await store.get_conversation(session.id)).context_size
    silent = SilentAgent(instructions="Be brief.", name="helper", model=SMALL)
    same_session = await reopen_session(make_harness(silent, store=store), session.id, silent)

    turn = await same_session.run_turn("no model needed")

    assert by_model(turn) == {}
    assert stored is not None
    assert (await store.get_conversation(session.id)).context_size == stored


async def test_a_failed_turn_leaves_the_stored_context_alone() -> None:
    store = InMemorySessionStore()
    session = await make_session(HELPER, store=store)
    await session.run_turn("works")
    stored = (await store.get_conversation(session.id)).context_size
    failing = FailingAgent(
        instructions="Be brief.",
        name="helper",
        model=SMALL,
        error=RuntimeError("x"),
        spent={},
    )
    same_session = await reopen_session(make_harness(failing, store=store), session.id, failing)

    with pytest.raises(TurnFailedError):
        await same_session.run_turn("fails")

    assert stored is not None
    assert (await store.get_conversation(session.id)).context_size == stored


SPENT = {"test/small": Spend(input_tokens=3, output_tokens=2, cost_usd=0.5)}


async def test_a_cancelled_turn_is_stored_as_failed_with_the_spend_of_its_finished_calls() -> None:
    blocker = BlockingAgent(instructions="Be brief.", name="helper", model=SMALL, spent=SPENT)
    session = await make_session(blocker)
    task = asyncio.create_task(session.run_turn("hi"))
    await blocker.started.get()

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    [stored] = (await session._stored_session.get_conversation()).turns
    assert stored.response_messages == []
    assert stored.user_message.text == "hi"
    assert stored.response_messages == []
    assert by_model(stored) == SPENT
    assert await session.get_messages() == []
    assert await session.get_spend() == SPENT["test/small"]


async def test_a_cancelled_turn_leaves_the_context_size_alone_and_frees_the_session() -> None:
    blocker = BlockingAgent(instructions="Be brief.", name="helper", model=SMALL, spent=SPENT)
    session = await make_session(blocker)
    blocker.release.set()
    await session.run_turn("one")
    context_before = (await session._stored_session.get_conversation()).context_size
    blocker.release.clear()
    task = asyncio.create_task(session.run_turn("two"))
    await blocker.started.get()  # the first run's signal
    await blocker.started.get()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert (await session._stored_session.get_conversation()).context_size == context_before
    blocker.release.set()
    turn = await session.run_turn("three")

    assert turn.response_messages
    assert [m.text for m in await session.get_messages() if m.role == "user"] == ["one", "three"]


async def test_a_cancellation_during_a_slow_save_stops_it_and_frees_the_session() -> None:
    store = SlowWriteStore()
    session = await make_session(store=store)
    task = asyncio.create_task(session.run_turn("first"))
    await store.writing.wait()

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await session.run_turn("second")

    stored = (await store.get_conversation(session.id)).turns
    assert [turn.user_message.text for turn in stored] == ["second"]


@pytest.mark.parametrize("response", [None, "a text", ["a text"]])
async def test_an_agent_that_returns_no_list_of_messages_fails_the_turn(
    response: Any,
) -> None:
    store = InMemorySessionStore()
    agent = ReturningAgent(instructions="Be brief.", name="helper", model=SMALL, response=response)
    session = await make_session(agent, store=store)
    expected = "AgentFailedError: Cannot run agent: it did not return a list of Messages"

    with pytest.raises(TurnFailedError) as caught:
        await session.run_turn("hi")

    assert str(caught.value) == expected
    assert await session.get_messages() == []


async def test_an_agent_that_returns_no_messages_fails_the_turn_which_keeps_its_spend() -> None:
    store = InMemorySessionStore()
    spent = {"test/small": FAKE_SPEND}
    agent = ReturningAgent(
        instructions="Be brief.", name="helper", model=SMALL, response=[], spent=spent
    )
    session = await make_session(agent, store=store)

    with pytest.raises(TurnFailedError) as caught:
        await session.run_turn("hi")

    assert str(caught.value) == "AgentFailedError: Cannot run agent: it returned no Messages"
    [stored] = (await store.get_conversation(session.id)).turns
    assert stored.response_messages == []
    assert stored.spend == FAKE_SPEND
    assert await session.get_messages() == []
