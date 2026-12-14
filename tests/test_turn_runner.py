"""A TurnRunner runs one Turn: compacts, runs the Agent, saves the Turn, then reports."""

import asyncio
import logging

import pytest

from buckwheat.agents.base import Agent
from buckwheat.exceptions import AgentFailedError, TurnFailedError
from buckwheat.session.stored_session import StoredSession
from buckwheat.session.turn_request import TurnRequest
from buckwheat.session.turn_runner import TurnRunner
from buckwheat.session_stores.in_memory import InMemorySessionStore
from buckwheat.turn import Turn
from fakes import (
    FAKE_SPEND,
    FAKE_TOKENS,
    HELPER,
    LARGE,
    SMALL,
    SUMMARY_SPEND,
    BlockingAgent,
    FailingAgent,
    FailingWriteStore,
    FakeCompactor,
    RecordingAgent,
    by_model,
    cause_name,
    logged,
    make_turn,
    python_tool,
    tokens,
    within,
)

ADD = python_tool("add")


async def make_runner(
    store: InMemorySessionStore | None = None,
    turns: list[Turn] | None = None,
) -> tuple[TurnRunner, InMemorySessionStore, str]:
    store = store or InMemorySessionStore()
    session_id = await store.create_session()
    for turn in turns or []:
        await store.add_turn(session_id, turn)
    return TurnRunner(StoredSession(store, session_id)), store, session_id


async def run(runner: TurnRunner, agent: Agent = HELPER, text: str = "hello") -> Turn:
    return await runner.run(TurnRequest(agent, text, SMALL, tools=[ADD]))


FAILED_SPENT = {"small": FAKE_SPEND}


async def test_a_completed_turn_is_returned_and_stored_with_everything_known_about_it() -> None:
    runner, store, session_id = await make_runner()

    turn = await run(runner)

    assert (await store.get_conversation(session_id)).turns == [turn]
    assert turn.id
    assert turn.agent_name == "helper"
    assert list(by_model(turn)) == ["small"]
    assert turn.user_message.text == "hello"
    assert [message.text for message in turn.response_messages] == ["echo: hello"]
    assert tokens(turn.spend) == FAKE_TOKENS


async def test_the_agent_is_given_the_user_message_that_the_turn_stores() -> None:
    agent = RecordingAgent(instructions="Be brief.", name="helper", model=LARGE)
    runner, _, _ = await make_runner()

    turn = await run(runner, agent)

    assert agent.calls[0].messages[-1] == turn.user_message


async def test_the_agent_gets_the_completed_turns_and_then_the_new_message() -> None:
    agent = RecordingAgent(instructions="Be brief.", name="helper", model=SMALL)
    runner, _, _ = await make_runner(turns=[make_turn("old")])

    await run(runner, agent, "new")

    [call] = agent.calls
    assert [message.text for message in call.messages] == ["old", "re: old", "new"]


async def test_a_failed_turn_without_a_model_call_is_not_stored() -> None:
    agent = FailingAgent(
        instructions="Be brief.",
        name="helper",
        model=SMALL,
        error=AgentFailedError("Cannot run graph"),
    )
    runner, store, session_id = await make_runner()

    with pytest.raises(TurnFailedError):
        await run(runner, agent)

    assert (await store.get_conversation(session_id)).turns == []


async def test_a_failed_compaction_fails_the_turn_keeps_its_cost_and_does_not_run_the_agent() -> (
    None
):
    compactor = FakeCompactor(after_turns=1, error=RuntimeError("boom"))
    agent = RecordingAgent(
        instructions="Be brief.", name="helper", model=SMALL, compactor=compactor
    )
    runner, store, session_id = await make_runner(turns=[make_turn("a")])

    with pytest.raises(TurnFailedError):
        await run(runner, agent)

    assert agent.calls == []
    [earlier, failed] = (await store.get_conversation(session_id)).turns
    assert earlier.response_messages
    assert failed.response_messages == []
    assert failed.spend == SUMMARY_SPEND


async def test_the_run_and_the_save_log_their_own_events_with_the_same_turn_id(
    caplog: pytest.LogCaptureFixture,
) -> None:
    runner, _, _ = await make_runner()
    caplog.set_level(logging.DEBUG, logger="buckwheat")

    turn = await run(runner)

    [finished] = logged(caplog.records, "turn_finished")
    [saved] = logged(caplog.records, "turn_save_finished")
    assert (finished.name, saved.name) == (
        "buckwheat.session.turn_runner",
        "buckwheat.session.turn_saver",
    )
    for record in (finished, saved):
        assert record.turn_id == turn.id  # type: ignore[attr-defined]
        assert record.agent_name == "helper"  # type: ignore[attr-defined]
    assert finished.status == saved.status == "completed"  # type: ignore[attr-defined]


async def test_a_failed_run_logs_a_warning_with_its_error_and_spend_and_is_still_saved(
    caplog: pytest.LogCaptureFixture,
) -> None:
    error = AgentFailedError("Cannot run graph")
    agent = FailingAgent(
        instructions="Be brief.", name="helper", model=SMALL, error=error, spent=FAILED_SPENT
    )
    runner, store, session_id = await make_runner()
    caplog.set_level(logging.DEBUG, logger="buckwheat")

    with pytest.raises(TurnFailedError):
        await run(runner, agent)

    [finished] = logged(caplog.records, "turn_finished")
    [stored] = (await store.get_conversation(session_id)).turns
    assert (finished.levelno, finished.status) == (logging.WARNING, "failed")  # type: ignore[attr-defined]
    assert finished.turn_id == stored.id  # type: ignore[attr-defined]
    assert finished.exc_info is not None
    assert finished.exc_info[1] is error
    assert (finished.input_tokens, finished.output_tokens) == FAKE_TOKENS  # type: ignore[attr-defined]
    assert finished.cost_usd == FAKE_SPEND.cost_usd  # type: ignore[attr-defined]
    [saved] = logged(caplog.records, "turn_save_finished")
    assert saved.status == "completed"  # type: ignore[attr-defined]


async def test_a_save_that_fails_raises_its_error_and_leaves_the_run_logged_as_completed(
    caplog: pytest.LogCaptureFixture,
) -> None:
    runner, _, _ = await make_runner(store=FailingWriteStore(OSError("disk full")))
    caplog.set_level(logging.DEBUG, logger="buckwheat")

    with pytest.raises(OSError, match="disk full"):
        await run(runner)

    [finished] = logged(caplog.records, "turn_finished")
    [saved] = logged(caplog.records, "turn_save_finished")
    assert finished.status == "completed"  # type: ignore[attr-defined]
    assert (saved.levelno, saved.status) == (logging.WARNING, "failed")  # type: ignore[attr-defined]
    assert cause_name(saved) == "OSError"


async def test_a_cancelled_run_logs_cancelled_with_its_spend_and_no_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    agent = BlockingAgent(instructions="Be brief.", name="helper", model=SMALL, spent=FAILED_SPENT)
    runner, _, _ = await make_runner()
    caplog.set_level(logging.INFO, logger="buckwheat")
    task = asyncio.create_task(run(runner, agent))
    await within(agent.started.get())

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    [finished] = logged(caplog.records, "turn_finished")
    assert (finished.levelno, finished.status) == (logging.INFO, "cancelled")  # type: ignore[attr-defined]
    assert finished.exc_info is None
    assert finished.input_tokens == FAKE_TOKENS[0]  # type: ignore[attr-defined]
