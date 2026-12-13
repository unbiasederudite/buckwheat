"""A TurnRunner runs one Turn: compacts, runs the Agent, saves the Turn, then reports."""

import asyncio
import logging
from typing import override

import pytest

from buckwheat.agents.base import Agent
from buckwheat.conversation import Conversation
from buckwheat.exceptions import (
    AgentFailedError,
    CompactorFailedError,
    NotAllowedError,
    TurnFailedError,
)
from buckwheat.session.stored_session import StoredSession
from buckwheat.session.turn_request import TurnRequest
from buckwheat.session.turn_runner import TurnRunner
from buckwheat.session_stores.in_memory import InMemorySessionStore
from buckwheat.tools.python import PythonTool
from buckwheat.turn import Turn
from fakes import (
    FAKE_SPEND,
    FAKE_TOKENS,
    LARGE,
    SMALL,
    BlockingAgent,
    EchoAgent,
    FailingAgent,
    FakeCompactor,
    RecordingAgent,
    by_model,
    make_turn,
    tokens,
)

HELPER = EchoAgent(instructions="Be brief.", name="helper", model=SMALL)
ADD = PythonTool(function="tool_samples:add")


class FailingWriteStore(InMemorySessionStore):
    """A SessionStore that cannot write a Turn."""

    @override
    async def add_turn(self, session_id: str, turn: Turn) -> None:
        msg = "disk full"
        raise OSError(msg)


async def open_runner(
    agent: Agent = HELPER,
    store: InMemorySessionStore | None = None,
    turns: list[Turn] | None = None,
) -> tuple[TurnRunner, InMemorySessionStore, str]:
    store = store or InMemorySessionStore()
    session_id = await store.create_session()
    for turn in turns or []:
        await store.add_turn(session_id, turn)
    return TurnRunner(StoredSession(store, session_id)), store, session_id


async def run(runner: TurnRunner, agent: Agent = HELPER, text: str = "hello") -> Turn:
    return await runner.run(TurnRequest(agent, text, SMALL, [ADD]))


FAILED_SPENT = {"test/small": FAKE_SPEND}


def logged(caplog: pytest.LogCaptureFixture, event: str) -> logging.LogRecord:
    [record] = [r for r in caplog.records if r.getMessage() == event]
    return record


async def test_a_completed_turn_is_returned_and_stored_with_everything_known_about_it() -> None:
    runner, store, session_id = await open_runner()

    turn = await run(runner)

    assert (await store.get_conversation(session_id)).turns == [turn]
    assert turn.id
    assert turn.agent_name == "helper"
    assert list(by_model(turn)) == [SMALL.litellm_id]
    assert turn.user_message.text == "hello"
    assert [message.text for message in turn.response_messages] == ["echo: hello"]
    assert tokens(turn.spend) == FAKE_TOKENS
    assert turn.response_messages
    assert Conversation(turns=[turn]).context_size == 15  # the fake Agent's 10 in and 5 out


@pytest.mark.parametrize("text", ["", "  \n"])
def test_a_request_with_a_blank_message_cannot_be_made(text: str) -> None:
    with pytest.raises(NotAllowedError, match="Cannot send message: it is empty"):
        TurnRequest(HELPER, text)


def test_a_request_with_a_tool_listed_twice_cannot_be_made() -> None:
    with pytest.raises(NotAllowedError, match="Tool 'add' is listed twice"):
        TurnRequest(HELPER, "hello", tools=[ADD, ADD])


def test_a_request_takes_the_model_and_tools_it_was_given_over_the_agents() -> None:
    agent = RecordingAgent(instructions="Be brief.", name="helper", model=LARGE, tools=[ADD])

    request = TurnRequest(agent, "hello", SMALL, [])

    assert request.effective_model is SMALL
    assert request.effective_tools == {}


def test_a_request_without_a_model_or_tools_has_those_of_the_agent() -> None:
    agent = RecordingAgent(instructions="Be brief.", name="helper", model=LARGE, tools=[ADD])

    request = TurnRequest(agent, "hello")

    assert request.effective_model == agent.model
    assert request.effective_tools == {ADD.name: ADD}


async def test_the_agent_is_given_the_user_message_that_the_turn_stores() -> None:
    agent = RecordingAgent(instructions="Be brief.", name="helper", model=LARGE)
    runner, _, _ = await open_runner()

    turn = await run(runner, agent)

    assert agent.calls[0].messages[-1] == turn.user_message


async def test_every_turn_gets_an_id_of_its_own() -> None:
    runner, _, _ = await open_runner()

    first, second = await run(runner), await run(runner)

    assert first.id != second.id


async def test_a_request_without_a_model_or_tools_uses_those_of_the_agent() -> None:
    agent = RecordingAgent(instructions="Be brief.", name="helper", model=LARGE, tools=[ADD])
    runner, _, _ = await open_runner(agent)

    turn = await runner.run(TurnRequest(agent, "hello"))

    [call] = agent.calls
    assert call.model.litellm_id == LARGE.litellm_id
    assert list(call.tools) == ["add"]
    assert list(by_model(turn)) == ["test/large"]


async def test_a_request_with_no_tools_offers_none_even_if_the_agent_has_some() -> None:
    agent = RecordingAgent(instructions="Be brief.", name="helper", model=SMALL, tools=[ADD])
    runner, _, _ = await open_runner(agent)

    await runner.run(TurnRequest(agent, "hello", tools=[]))

    assert agent.calls[0].tools == {}


async def test_the_agent_gets_the_completed_turns_and_then_the_new_message() -> None:
    agent = RecordingAgent(instructions="Be brief.", name="helper", model=SMALL)
    runner, _, _ = await open_runner(agent, turns=[make_turn("old")])

    await run(runner, agent, "new")

    [call] = agent.calls
    assert [message.text for message in call.messages] == ["old", "re: old", "new"]


async def test_a_failed_turn_is_stored_with_its_spend_and_raised_as_a_turn_error() -> None:
    agent = FailingAgent(
        instructions="Be brief.",
        name="helper",
        model=SMALL,
        error=AgentFailedError("Cannot run graph"),
        spent=by_model(make_turn("x")),
    )
    runner, store, session_id = await open_runner(agent)

    with pytest.raises(TurnFailedError, match="Cannot run graph") as raised:
        await run(runner, agent)

    assert isinstance(raised.value.__cause__, AgentFailedError)
    [stored] = (await store.get_conversation(session_id)).turns
    assert stored.response_messages == []
    assert stored.response_messages == []
    assert by_model(stored) == by_model(make_turn("x"))
    assert Conversation(turns=[stored]).context_size is None  # a failed Turn's size is not trusted


async def test_a_cancelled_turn_is_stored_and_the_cancellation_is_raised() -> None:
    agent = BlockingAgent(instructions="Be brief.", name="helper", model=SMALL, spent=FAILED_SPENT)
    runner, store, session_id = await open_runner(agent)
    task = asyncio.create_task(run(runner, agent))
    await agent.started.get()

    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task
    [stored] = (await store.get_conversation(session_id)).turns
    assert stored.is_failed


async def test_a_failed_compaction_fails_the_turn_without_running_the_agent() -> None:
    compactor = FakeCompactor(after_turns=1, error=RuntimeError("boom"))
    agent = RecordingAgent(
        instructions="Be brief.", name="helper", model=SMALL, compactor=compactor
    )
    runner, store, session_id = await open_runner(agent, turns=[make_turn("a")])

    with pytest.raises(TurnFailedError) as raised:
        await run(runner, agent)

    assert isinstance(raised.value.__cause__, CompactorFailedError)
    assert agent.calls == []
    turns = (await store.get_conversation(session_id)).turns
    assert [bool(turn.response_messages) for turn in turns] == [True, False]


async def test_a_turn_that_cannot_be_stored_raises_the_storage_error() -> None:
    runner, _, _ = await open_runner(store=FailingWriteStore())

    with pytest.raises(OSError, match="disk full"):
        await run(runner)


async def test_the_run_and_the_save_log_their_own_events_with_the_same_turn_id(
    caplog: pytest.LogCaptureFixture,
) -> None:
    runner, _, _ = await open_runner()
    caplog.set_level(logging.DEBUG, logger="buckwheat")

    turn = await run(runner)

    finished, saved = logged(caplog, "turn_finished"), logged(caplog, "turn_save_finished")
    assert (finished.name, saved.name) == (
        "buckwheat.session.turn_runner",
        "buckwheat.session.turn_saver",
    )
    for record in (finished, saved):
        assert record.turn_id == turn.id  # type: ignore[attr-defined]
        assert record.agent_name == "helper"  # type: ignore[attr-defined]
    assert finished.status == saved.status == "completed"  # type: ignore[attr-defined]


async def test_a_failed_run_logs_a_warning_with_its_error_and_is_still_saved(
    caplog: pytest.LogCaptureFixture,
) -> None:
    error = AgentFailedError("Cannot run graph")
    agent = FailingAgent(
        instructions="Be brief.", name="helper", model=SMALL, error=error, spent=FAILED_SPENT
    )
    runner, _, _ = await open_runner(agent)
    caplog.set_level(logging.DEBUG, logger="buckwheat")

    with pytest.raises(TurnFailedError):
        await run(runner, agent)

    finished = logged(caplog, "turn_finished")
    assert (finished.levelno, finished.status) == (logging.WARNING, "failed")  # type: ignore[attr-defined]
    assert finished.exc_info is not None
    assert finished.exc_info[1] is error
    assert logged(caplog, "turn_save_finished").status == "completed"  # type: ignore[attr-defined]


async def test_a_save_that_fails_leaves_the_run_logged_as_completed(
    caplog: pytest.LogCaptureFixture,
) -> None:
    runner, _, _ = await open_runner(store=FailingWriteStore())
    caplog.set_level(logging.DEBUG, logger="buckwheat")

    with pytest.raises(OSError, match="disk full"):
        await run(runner)

    assert logged(caplog, "turn_finished").status == "completed"  # type: ignore[attr-defined]
    saved = logged(caplog, "turn_save_finished")
    assert (saved.levelno, saved.status) == (logging.WARNING, "failed")  # type: ignore[attr-defined]


async def test_a_cancelled_run_logs_cancelled(caplog: pytest.LogCaptureFixture) -> None:
    agent = BlockingAgent(instructions="Be brief.", name="helper", model=SMALL)
    runner, _, _ = await open_runner(agent)
    caplog.set_level(logging.INFO, logger="buckwheat")
    task = asyncio.create_task(run(runner, agent))
    await agent.started.get()

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    finished = logged(caplog, "turn_finished")
    assert (finished.levelno, finished.status) == (logging.INFO, "cancelled")  # type: ignore[attr-defined]


@pytest.mark.parametrize("calls", [False, True], ids=["no call", "with a call"])
async def test_a_failed_turn_is_stored_only_if_a_model_call_was_recorded(calls: bool) -> None:
    agent = FailingAgent(
        instructions="Be brief.",
        name="helper",
        model=SMALL,
        error=AgentFailedError("Cannot run graph"),
        spent=by_model(make_turn("x")) if calls else {},
    )
    runner, store, session_id = await open_runner(agent)

    with pytest.raises(TurnFailedError, match="Cannot run graph"):
        await run(runner, agent)

    assert len((await store.get_conversation(session_id)).turns) == int(calls)
