"""The events of a Turn: how it ended, what it spent, and a compaction."""

import asyncio
import logging

import pytest
from pydantic import ConfigDict, Field

from buckwheat.conversation import Conversation
from buckwheat.exceptions import AgentFailedError, TurnFailedError
from buckwheat.model import CompletionRunner, Model
from buckwheat.model.spend import Spend
from buckwheat.session_stores.in_memory import InMemorySessionStore
from error_support import raises_because
from fakes import (
    FAKE_SPEND,
    FAKE_TOKENS,
    SMALL,
    SPENT,
    BlockingAgent,
    FailingAgent,
    FailingWriteStore,
    FakeCompactor,
    SlowWriteStore,
    cause_name,
    logged,
    make_session,
    within,
)
from log_support import check_schema

pytestmark = pytest.mark.usefixtures("record_debug_logs")


def unsavable_store() -> FailingWriteStore:
    return FailingWriteStore(RuntimeError("the database is down"))


class UnreplaceableStore(InMemorySessionStore):
    async def set_conversation(self, session_id: str, conversation: Conversation) -> None:
        msg = "the database is down"
        raise RuntimeError(msg)


async def test_a_completed_turn_logs_its_end_with_what_it_used_and_its_save(
    caplog: pytest.LogCaptureFixture,
) -> None:
    session = await make_session()
    caplog.clear()

    await session.run_turn("hello", tools=[])

    [finished] = logged(caplog.records, "turn_finished")
    [saved] = logged(caplog.records, "turn_save_finished")
    assert (saved.levelno, saved.status) == (logging.DEBUG, "completed")  # type: ignore[attr-defined]
    assert (finished.levelno, finished.name) == (logging.INFO, "buckwheat.session.turn_runner")
    assert finished.status == "completed"  # type: ignore[attr-defined]
    assert finished.requested_litellm_id == "test/small"  # type: ignore[attr-defined]
    assert finished.input_tokens == FAKE_TOKENS[0]  # type: ignore[attr-defined]
    assert finished.output_tokens == FAKE_TOKENS[1]  # type: ignore[attr-defined]
    assert finished.cost_usd == FAKE_SPEND.cost_usd  # type: ignore[attr-defined]
    assert finished.offered_tool_names == []  # type: ignore[attr-defined]
    assert finished.exc_info is None
    assert isinstance(finished.duration_ms, int)  # type: ignore[attr-defined]


async def test_every_event_of_a_turn_has_the_same_session_and_turn_ids_and_turns_differ(
    caplog: pytest.LogCaptureFixture,
) -> None:
    session = await make_session()
    caplog.clear()

    await session.run_turn("one")
    await session.run_turn("two")

    first, second = logged(caplog.records, "turn_finished")
    assert {first.session_id, second.session_id} == {session.id}  # type: ignore[attr-defined]
    assert first.turn_id != second.turn_id  # type: ignore[attr-defined]
    assert {r.turn_id for r in caplog.records} == {first.turn_id, second.turn_id}  # type: ignore[attr-defined]


async def test_no_chat_text_is_logged_even_at_debug_not_even_by_a_compaction(
    caplog: pytest.LogCaptureFixture,
) -> None:
    compactor = FakeCompactor(after_turns=1, keep=1, summary_text="THE SUMMARY")
    session = await make_session(compactor=compactor)

    await session.run_turn("hello there")
    await session.run_turn("and again")

    assert logged(caplog.records, "compaction_finished")
    written = repr([r.__dict__ for r in caplog.records])
    assert "hello there" not in written
    assert "THE SUMMARY" not in written


async def test_a_failed_turn_logs_the_texts_and_the_stack_of_its_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    agent = FailingAgent(
        instructions="Be brief.", name="helper", model=SMALL, error=RuntimeError("boom")
    )
    session = await make_session(agent=agent)
    caplog.clear()

    with raises_because(Exception, r"AgentFailedError: Cannot run agent <- RuntimeError: boom"):
        await session.run_turn("hello")

    [finished] = logged(caplog.records, "turn_finished")
    assert finished.exc_info is not None
    text = logging.Formatter().formatException(finished.exc_info)
    assert text.startswith("Traceback (most recent call last)")
    assert "RuntimeError: boom" in text
    assert text.endswith("AgentFailedError: Cannot run agent")


class BrokenText(Exception):
    def __str__(self) -> str:
        msg = "no text"
        raise RuntimeError(msg)


async def test_an_error_whose_text_cannot_be_made_does_not_change_how_the_turn_ends(
    caplog: pytest.LogCaptureFixture,
) -> None:
    agent = FailingAgent(instructions="Be brief.", name="helper", model=SMALL, error=BrokenText())
    session = await make_session(agent=agent)

    with pytest.raises(TurnFailedError, match=r"^Cannot run turn$"):
        await session.run_turn("hello")

    [finished] = logged(caplog.records, "turn_finished")
    assert finished.exc_info is not None
    assert "<exception str() failed>" in logging.Formatter().format(finished)


async def test_a_compaction_is_logged_with_the_turns_before_and_after(
    caplog: pytest.LogCaptureFixture,
) -> None:
    compactor = FakeCompactor(after_turns=3, keep=1)
    session = await make_session(compactor=compactor)
    for n in range(3):
        await session.run_turn(f"turn {n}")
    caplog.clear()

    await session.run_turn("turn 3")

    [done] = logged(caplog.records, "compaction_finished")
    assert (done.levelno, done.name) == (logging.INFO, "buckwheat.session.compaction_runner")
    assert done.status == "completed"  # type: ignore[attr-defined]
    assert (done.turns_before, done.turns_after) == (3, 1)  # type: ignore[attr-defined]
    assert done.duration_ms >= 0  # type: ignore[attr-defined]
    [finished] = logged(caplog.records, "turn_finished")
    assert done.turn_id == finished.turn_id  # type: ignore[attr-defined]


async def test_a_failing_compaction_is_logged_as_a_warning_with_its_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    compactor = FakeCompactor(after_turns=1, error=ValueError("private text"))
    session = await make_session(compactor=compactor)
    await session.run_turn("turn 0")
    caplog.clear()

    with raises_because(Exception, "Cannot compact conversation"):
        await session.run_turn("turn 1")

    [failed] = logged(caplog.records, "compaction_finished")
    assert (failed.levelno, cause_name(failed)) == (logging.WARNING, "ValueError")
    assert failed.status == "failed"  # type: ignore[attr-defined]
    assert failed.exc_info is not None
    written = logging.Formatter().formatException(failed.exc_info)
    assert written.startswith("Traceback (most recent call last)")
    assert "ValueError: private text" in written
    assert written.endswith("CompactorFailedError: Cannot compact conversation")
    assert failed.duration_ms >= 0  # type: ignore[attr-defined]


async def test_a_store_that_cannot_replace_the_turns_is_not_blamed_on_the_compactor(
    caplog: pytest.LogCaptureFixture,
) -> None:
    compactor = FakeCompactor(after_turns=1, keep=1)
    session = await make_session(compactor=compactor, store=UnreplaceableStore())
    await session.run_turn("turn 0")
    caplog.clear()

    with pytest.raises(TurnFailedError) as caught:
        await session.run_turn("turn 1")

    assert str(caught.value) == "Cannot run turn"
    assert isinstance(caught.value.__cause__, RuntimeError)
    [compaction] = logged(caplog.records, "compaction_finished")
    assert (compaction.levelno, compaction.status) == (logging.WARNING, "failed")  # type: ignore[attr-defined]
    assert type(compaction.exc_info[1]) is RuntimeError  # type: ignore[index]
    [finished] = logged(caplog.records, "turn_finished")
    assert (finished.levelno, cause_name(finished)) == (logging.WARNING, "RuntimeError")


async def test_a_turn_cancelled_while_it_is_saved_is_logged_as_cancelled(
    caplog: pytest.LogCaptureFixture,
) -> None:
    store = SlowWriteStore()
    session = await make_session(store=store)
    caplog.clear()
    task = asyncio.create_task(session.run_turn("hello"))
    await within(store.writing.wait())

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    [saved] = logged(caplog.records, "turn_save_finished")
    assert (saved.levelno, saved.status) == (logging.INFO, "cancelled")  # type: ignore[attr-defined]
    [finished] = logged(caplog.records, "turn_finished")
    assert finished.status == "completed"  # type: ignore[attr-defined]  # the run itself went well


async def test_a_failed_turn_that_cannot_be_saved_still_raises_the_error_of_the_agent(
    caplog: pytest.LogCaptureFixture,
) -> None:
    agent = FailingAgent(
        instructions="Be brief.",
        name="helper",
        model=SMALL,
        error=ValueError("the agent broke"),
        spent={"small": Spend()},
    )
    session = await make_session(agent=agent, store=unsavable_store())
    caplog.clear()

    with pytest.raises(TurnFailedError) as caught:
        await session.run_turn("hello")

    assert str(caught.value) == "Cannot run turn"
    assert isinstance(caught.value.__cause__, AgentFailedError)
    assert isinstance(caught.value.__cause__.__cause__, ValueError)
    [finished] = logged(caplog.records, "turn_finished")
    assert finished.status == "failed"  # type: ignore[attr-defined]
    assert finished.exc_info is not None
    assert "ValueError: the agent broke" in logging.Formatter().formatException(finished.exc_info)
    [saved] = logged(caplog.records, "turn_save_finished")
    check_schema(saved)  # the one event the e2e schema test cannot make: a failed save
    assert saved.exc_info is not None
    written = logging.Formatter().formatException(saved.exc_info)
    assert "ValueError: the agent broke" not in written
    assert "RuntimeError: the database is down" in written


async def test_a_cancelled_turn_that_cannot_be_saved_is_still_cancelled(
    caplog: pytest.LogCaptureFixture,
) -> None:
    blocker = BlockingAgent(instructions="Be brief.", name="helper", model=SMALL, spent=SPENT)
    session = await make_session(agent=blocker, store=unsavable_store())
    task = asyncio.create_task(session.run_turn("hello"))
    await within(blocker.started.get())

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    [saved] = logged(caplog.records, "turn_save_finished")
    assert saved.status == "failed"  # type: ignore[attr-defined]


async def test_an_unreadable_context_window_is_a_failed_compaction_too(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(model: Model) -> int:
        msg = "the price table is broken"
        raise RuntimeError(msg)

    monkeypatch.setattr(Model, "get_context_window", broken)
    session = await make_session(compactor=FakeCompactor(after_turns=1))
    caplog.clear()

    with pytest.raises(TurnFailedError) as caught:
        await session.run_turn("hello")

    assert str(caught.value) == "Cannot run turn"
    assert str(caught.value.__cause__) == "Cannot compact conversation"
    [failed] = logged(caplog.records, "compaction_finished")
    assert (failed.status, cause_name(failed)) == ("failed", "RuntimeError")  # type: ignore[attr-defined]


class EndlessCompactor(FakeCompactor):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    started: asyncio.Event = Field(default_factory=asyncio.Event)

    async def compact(
        self, conversation: Conversation, *, completion_runner: CompletionRunner, model: Model
    ) -> Conversation:
        self.started.set()
        await asyncio.Event().wait()
        return conversation


async def test_a_compaction_cancelled_while_it_runs_is_logged_as_cancelled_without_an_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    compactor = EndlessCompactor(after_turns=1)
    session = await make_session(compactor=compactor)
    await session.run_turn("one")
    caplog.clear()
    task = asyncio.create_task(session.run_turn("two"))
    await within(compactor.started.wait())

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    [done] = logged(caplog.records, "compaction_finished")
    assert (done.levelno, done.status, done.exc_info) == (logging.INFO, "cancelled", None)  # type: ignore[attr-defined]
    assert done.duration_ms >= 0  # type: ignore[attr-defined]
    [finished] = logged(caplog.records, "turn_finished")
    assert done.turn_id == finished.turn_id  # type: ignore[attr-defined]
