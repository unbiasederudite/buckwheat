"""A Session runs Turns with an Agent, keeps their messages and spend, and refuses a busy one."""

import asyncio

import pytest

from buckwheat.exceptions import (
    SessionBusyError,
    ToolFailedError,
    TurnFailedError,
)
from buckwheat.message import Message, TextPart
from buckwheat.model.spend import Spend
from buckwheat.session_stores.in_memory import InMemorySessionStore
from error_support import chain_text
from fakes import (
    FAKE_SPEND,
    HELPER,
    LARGE,
    SMALL,
    SPENT,
    AgentSession,
    BlockingAgent,
    FailingAgent,
    FailsOnceAgent,
    FakeCompactor,
    RecordingAgent,
    ReturningAgent,
    SlowWriteStore,
    by_model,
    make_harness,
    make_session,
    python_tool,
    start_session,
    tokens,
    within,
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


async def test_the_conversation_accumulates_across_turns_in_order() -> None:
    session = await make_session()

    await session.run_turn("one")
    await session.run_turn("two")

    assert await texts(session) == ["one", "echo: one", "two", "echo: two"]


async def test_session_spend_is_the_sum_of_its_turns() -> None:
    harness = make_harness()
    session = await start_session(harness, HELPER)
    other = await start_session(harness, HELPER)

    assert await session.get_spend() == Spend()

    await session.run_turn("one")
    await session.run_turn("two")

    assert tokens(await session.get_spend()) == (20, 10)
    assert await other.get_spend() == Spend()


async def test_agent_runs_on_the_requested_model_and_the_conversation_keeps_what_was_said() -> None:
    recorder = RecordingAgent(instructions="Be brief.", name="helper", model=SMALL)
    session = await make_session(recorder)

    await session.run_turn("hi", model=LARGE)

    assert recorder.calls[0].messages[0].text == "hi"
    assert recorder.calls[0].model == LARGE
    assert await texts(session) == ["hi", "echo: hi"]


async def test_the_agents_model_params_apply_to_a_model_given_to_a_turn() -> None:
    recorder = RecordingAgent(
        instructions="Be brief.",
        name="helper",
        model=SMALL,
        model_params={"temperature": 0.1, "max_tokens": 5},
    )
    session = await make_session(recorder)

    await session.run_turn("hi", model=LARGE)

    used = recorder.calls[0].model
    assert used.litellm_id == "test/large"
    assert used.litellm_params == {"temperature": 0.1, "max_tokens": 5}


async def test_the_model_params_of_a_turn_override_the_agents_and_the_models_by_key() -> None:
    recorder = RecordingAgent(
        instructions="Be brief.",
        name="helper",
        model=LARGE,
        model_params={"temperature": 0.1, "max_tokens": 5},
    )
    session = await make_session(recorder)

    await session.run_turn("hi", model_params={"temperature": 0.9, "top_p": 0.5})

    assert recorder.calls[0].model.litellm_params == {
        "temperature": 0.9,
        "max_tokens": 5,
        "top_p": 0.5,
    }


async def test_a_compaction_gets_the_turns_model_without_the_agents_or_the_turns_params() -> None:
    compactor = FakeCompactor(after_turns=1, model_params={"top_p": 0.5})
    agent = RecordingAgent(
        instructions="Be brief.",
        name="helper",
        model=LARGE,
        model_params={"max_tokens": 5},
        compactor=compactor,
    )
    session = await make_session(agent)
    await session.run_turn("one")

    await session.run_turn("two", model_params={"temperature": 0.9})

    [used] = compactor.compacted_with
    assert used.litellm_params == {"temperature": 0.2, "top_p": 0.5}


async def test_every_turn_gets_its_own_id() -> None:
    session = await make_session()

    first = await session.run_turn("one")
    second = await session.run_turn("two")

    assert first.id
    assert first.id != second.id


async def test_an_offered_tool_list_replaces_the_agents_tools() -> None:
    add = python_tool("add")
    greet = python_tool("greet")
    recorder = RecordingAgent(name="helper", instructions="Be brief.", model=SMALL, tools=[add])
    session = await make_session(recorder)

    await session.run_turn("hi")
    await session.run_turn("hi", tools=[greet])
    await session.run_turn("hi", tools=[])

    assert [call.tools for call in recorder.calls] == [{"add": add}, {"greet": greet}, {}]


async def test_second_turn_in_a_busy_session_is_rejected_but_other_sessions_run() -> None:
    blocker = BlockingAgent(instructions="Be brief.", name="helper", model=SMALL)
    harness = make_harness()
    busy = await start_session(harness, blocker)
    other = await start_session(harness, blocker)

    async with asyncio.timeout(5):
        first_turn_task = asyncio.create_task(busy.run_turn("one"))
        await within(blocker.started.get())

        with pytest.raises(SessionBusyError, match=busy.id):
            await busy.run_turn("two")
        assert blocker.started.empty()  # the refused Turn did not run the Agent

        second_turn_task = asyncio.create_task(other.run_turn("elsewhere"))
        await within(blocker.started.get())
        blocker.release.set()
        await asyncio.gather(first_turn_task, second_turn_task)

    assert await texts(busy) == ["one", "echo: one"]
    assert await texts(other) == ["elsewhere", "echo: elsewhere"]


async def test_a_blank_message_is_refused_before_the_session_is_claimed() -> None:
    blocker = BlockingAgent(instructions="Be brief.", name="helper", model=SMALL)
    busy = await start_session(make_harness(), blocker)

    async with asyncio.timeout(5):
        first_turn_task = asyncio.create_task(busy.run_turn("one"))
        await within(blocker.started.get())

        with pytest.raises(ValueError, match="it is blank"):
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
    ("error", "expected_chain"),
    [
        (
            TimeoutError(),
            "TurnFailedError: Cannot run turn"
            " <- AgentFailedError: Cannot run agent <- TimeoutError: ",
        ),
        (
            RuntimeError("bug"),
            "TurnFailedError: Cannot run turn"
            " <- AgentFailedError: Cannot run agent <- RuntimeError: bug",
        ),
        (
            ToolFailedError("Cannot run 'x': timed out"),
            "TurnFailedError: Cannot run turn <- ToolFailedError: Cannot run 'x': timed out",
        ),
    ],
)
async def test_a_failed_turn_says_only_that_it_failed_and_the_reason_is_its_cause(
    error: Exception, expected_chain: str
) -> None:
    agent = FailingAgent(instructions="Be brief.", name="helper", model=SMALL, error=error)
    session = await make_session(agent)

    with pytest.raises(TurnFailedError) as raised:
        await session.run_turn("hi")

    assert str(raised.value) == "Cannot run turn"
    assert chain_text(raised.value) == expected_chain


async def test_a_cancelled_turn_is_stored_as_failed_with_the_spend_of_its_finished_calls() -> None:
    blocker = BlockingAgent(instructions="Be brief.", name="helper", model=SMALL, spent=SPENT)
    session = await make_session(blocker)
    task = asyncio.create_task(session.run_turn("hi"))
    await within(blocker.started.get())

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    [stored] = (await session.get_conversation()).turns
    assert stored.response_messages == []
    assert stored.user_message.text == "hi"
    assert by_model(stored) == SPENT
    assert await session.get_messages() == []
    assert await session.get_spend() == SPENT["small"]


async def test_a_cancelled_turn_leaves_the_context_size_alone_and_frees_the_session() -> None:
    blocker = BlockingAgent(instructions="Be brief.", name="helper", model=SMALL, spent=SPENT)
    session = await make_session(blocker)
    blocker.release.set()
    await session.run_turn("one")
    context_before = (await session.get_conversation()).context_size
    blocker.release.clear()
    task = asyncio.create_task(session.run_turn("two"))
    await within(blocker.started.get())  # the first run's signal
    await within(blocker.started.get())
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert (await session.get_conversation()).context_size == context_before
    blocker.release.set()
    turn = await session.run_turn("three")

    assert turn.response_messages
    assert [m.text for m in await session.get_messages() if m.role == "user"] == ["one", "three"]


async def test_a_cancellation_during_a_slow_save_stops_it_and_frees_the_session() -> None:
    store = SlowWriteStore()
    session = await make_session(store=store)
    task = asyncio.create_task(session.run_turn("first"))
    await within(store.writing.wait())

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await session.run_turn("second")

    stored = (await store.get_conversation(session.id)).turns
    assert [turn.user_message.text for turn in stored] == ["second"]


async def test_an_agent_that_returns_no_messages_fails_the_turn_which_keeps_its_spend() -> None:
    store = InMemorySessionStore()
    spent = {"small": FAKE_SPEND}
    agent = ReturningAgent(
        instructions="Be brief.", name="helper", model=SMALL, response=[], spent=spent
    )
    session = await make_session(agent, store=store)

    with pytest.raises(TurnFailedError) as caught:
        await session.run_turn("hi")

    assert str(caught.value) == "Cannot run turn"
    assert str(caught.value.__cause__) == "Cannot run agent: it returned no Messages"
    [stored] = (await store.get_conversation(session.id)).turns
    assert stored.response_messages == []
    assert stored.spend == FAKE_SPEND
    assert await session.get_messages() == []
