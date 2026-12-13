"""The events of a Turn: how it ended, what it spent, and a compaction."""

import asyncio
import logging

import pytest
from pydantic import ConfigDict, Field

from buckwheat.conversation import Conversation
from buckwheat.exceptions import TurnFailedError
from buckwheat.logs import JsonFormatter, TextFormatter
from buckwheat.model import CompletionRunner, Model
from buckwheat.model.spend import Spend
from buckwheat.session_stores.in_memory import InMemorySessionStore
from buckwheat.turn import Turn
from e2e_support import print_logs
from fakes import (
    FAKE_COST_USD,
    FAKE_TOKENS,
    SMALL,
    BlockingAgent,
    FailingAgent,
    FakeCompactor,
    SlowWriteStore,
    cause_name,
    make_session,
)
from log_support import events

pytestmark = pytest.mark.usefixtures("record_debug_logs")

SPENT = {"test/small": Spend(input_tokens=3, output_tokens=2, cost_usd=0.5)}


class UnreadableStore(InMemorySessionStore):
    async def get_conversation(self, session_id: str) -> Conversation:
        msg = "the database is down"
        raise RuntimeError(msg)


class UnsavableStore(InMemorySessionStore):
    async def add_turn(self, session_id: str, turn: Turn) -> None:
        msg = "the database is down"
        raise RuntimeError(msg)


class UnreplaceableStore(InMemorySessionStore):
    async def set_conversation(self, session_id: str, conversation: Conversation) -> None:
        msg = "the database is down"
        raise RuntimeError(msg)


async def test_a_completed_turn_logs_one_event_when_it_ends(
    caplog: pytest.LogCaptureFixture,
) -> None:
    session = await make_session()
    caplog.clear()

    await session.run_turn("hello", tools=[])

    [finished, saved] = caplog.records
    assert (saved.getMessage(), saved.name) == (
        "turn_save_finished",
        "buckwheat.session.turn_saver",
    )
    assert (saved.levelno, saved.status) == (logging.DEBUG, "completed")  # type: ignore[attr-defined]
    assert finished.getMessage() == "turn_finished"
    assert (finished.levelno, finished.name) == (logging.INFO, "buckwheat.session.turn_runner")
    assert finished.status == "completed"  # type: ignore[attr-defined]
    assert finished.requested_litellm_id == "test/small"  # type: ignore[attr-defined]
    assert finished.input_tokens == FAKE_TOKENS[0]  # type: ignore[attr-defined]
    assert finished.output_tokens == FAKE_TOKENS[1]  # type: ignore[attr-defined]
    assert finished.cost_usd == FAKE_COST_USD  # type: ignore[attr-defined]
    assert finished.offered_tool_names == []  # type: ignore[attr-defined]
    assert not hasattr(finished, "model_calls")
    assert finished.exc_info is None
    assert isinstance(finished.duration_ms, int)  # type: ignore[attr-defined]
    assert finished.duration_ms >= 0  # type: ignore[attr-defined]


async def test_every_event_of_a_turn_has_the_same_session_and_turn_ids_and_turns_differ(
    caplog: pytest.LogCaptureFixture,
) -> None:
    session = await make_session()
    caplog.clear()

    await session.run_turn("one")
    await session.run_turn("two")

    first, second = [r for r in caplog.records if r.getMessage() == "turn_finished"]
    assert {first.session_id, second.session_id} == {session.id}  # type: ignore[attr-defined]
    assert first.turn_id != second.turn_id  # type: ignore[attr-defined]
    assert {r.turn_id for r in caplog.records} == {first.turn_id, second.turn_id}  # type: ignore[attr-defined]


async def test_every_event_of_a_turn_names_its_agent(caplog: pytest.LogCaptureFixture) -> None:
    session = await make_session()
    caplog.clear()

    await session.run_turn("hello")

    assert [r.agent_name for r in caplog.records] == ["helper", "helper"]  # type: ignore[attr-defined]


async def test_the_turn_id_in_the_log_is_the_one_on_the_returned_and_the_stored_turn(
    caplog: pytest.LogCaptureFixture,
) -> None:
    store = InMemorySessionStore()
    session = await make_session(store=store)
    caplog.clear()

    turn = await session.run_turn("hello")

    [stored] = (await store.get_conversation(session.id)).turns
    assert stored.id == turn.id
    assert {r.turn_id for r in caplog.records} == {turn.id}  # type: ignore[attr-defined]


async def test_the_stored_turn_and_the_log_of_a_failed_turn_share_its_id(
    caplog: pytest.LogCaptureFixture,
) -> None:
    store = InMemorySessionStore()
    agent = FailingAgent(
        instructions="Be brief.",
        name="helper",
        model=SMALL,
        error=RuntimeError("boom"),
        spent={"test/small": Spend()},
    )
    session = await make_session(agent=agent, store=store)
    caplog.clear()

    with pytest.raises(TurnFailedError):
        await session.run_turn("hello")

    [stored] = (await store.get_conversation(session.id)).turns
    assert events(caplog)["turn_finished"].turn_id == stored.id  # type: ignore[attr-defined]


async def test_a_failed_turn_is_logged_as_a_warning_with_the_type_of_the_error_and_its_spend(
    caplog: pytest.LogCaptureFixture,
) -> None:
    agent = FailingAgent(
        instructions="Be brief.",
        name="helper",
        model=SMALL,
        error=RuntimeError("secret"),
        spent=SPENT,
    )
    session = await make_session(agent=agent)
    caplog.clear()

    with pytest.raises(Exception, match="RuntimeError"):
        await session.run_turn("hello")

    finished = events(caplog)["turn_finished"]
    assert finished.levelno == logging.WARNING
    assert (finished.status, cause_name(finished)) == ("failed", "RuntimeError")  # type: ignore[attr-defined]
    assert (finished.input_tokens, finished.output_tokens) == (3, 2)  # type: ignore[attr-defined]
    assert finished.cost_usd == 0.5  # type: ignore[attr-defined]


async def test_a_cancelled_turn_is_logged_as_cancelled(caplog: pytest.LogCaptureFixture) -> None:
    blocker = BlockingAgent(instructions="Be brief.", name="helper", model=SMALL, spent=SPENT)
    session = await make_session(agent=blocker)
    caplog.clear()
    task = asyncio.create_task(session.run_turn("hello"))
    await blocker.started.get()

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    finished = events(caplog)["turn_finished"]
    assert finished.levelno == logging.INFO
    assert (finished.status, cause_name(finished)) == ("cancelled", "CancelledError")  # type: ignore[attr-defined]
    assert finished.input_tokens == 3  # type: ignore[attr-defined]


async def test_no_chat_text_is_logged_even_at_debug_not_even_by_a_compaction(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG, logger="buckwheat")
    compactor = FakeCompactor(after_turns=1, keep=1, summary_text="THE SUMMARY")
    session = await make_session(compactor=compactor)

    await session.run_turn("hello there")
    await session.run_turn("and again")

    assert "compaction_finished" in events(caplog)
    logged = repr([r.__dict__ for r in caplog.records])
    assert "hello there" not in logged
    assert "THE SUMMARY" not in logged


async def test_a_turn_that_did_not_fail_has_no_error_fields(
    caplog: pytest.LogCaptureFixture,
) -> None:
    session = await make_session()
    caplog.clear()

    await session.run_turn("hello")

    finished = events(caplog)["turn_finished"]
    assert finished.exc_info is None


async def test_a_failed_turn_logs_the_texts_and_the_stack_of_its_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    agent = FailingAgent(
        instructions="Be brief.", name="helper", model=SMALL, error=RuntimeError("boom")
    )
    session = await make_session(agent=agent)
    caplog.clear()

    with pytest.raises(Exception, match=r"^RuntimeError$"):
        await session.run_turn("hello")

    finished = events(caplog)["turn_finished"]
    assert finished.exc_info is not None
    text = logging.Formatter().formatException(finished.exc_info)
    assert text.startswith("Traceback (most recent call last)")
    assert text.endswith("RuntimeError: boom")


class BrokenText(Exception):
    def __str__(self) -> str:
        msg = "no text"
        raise RuntimeError(msg)


@pytest.mark.parametrize("formatter", [JsonFormatter(), TextFormatter()])
async def test_an_error_whose_text_cannot_be_made_does_not_change_how_the_turn_ends(
    capsys: pytest.CaptureFixture[str], formatter: logging.Formatter
) -> None:
    print_logs("INFO", formatter)
    agent = FailingAgent(instructions="Be brief.", name="helper", model=SMALL, error=BrokenText())
    session = await make_session(agent=agent)

    with pytest.raises(TurnFailedError, match=r"^BrokenText$"):
        await session.run_turn("hello")

    written = capsys.readouterr().err
    assert "turn_finished" in written
    assert "<exception str() failed>" in written


async def test_a_compaction_is_logged_with_the_turns_before_and_after(
    caplog: pytest.LogCaptureFixture,
) -> None:
    compactor = FakeCompactor(after_turns=3, keep=1)
    session = await make_session(compactor=compactor)
    for n in range(3):
        await session.run_turn(f"turn {n}")
    caplog.clear()

    await session.run_turn("turn 3")

    done = events(caplog)["compaction_finished"]
    assert (done.levelno, done.name) == (logging.INFO, "buckwheat.session.compaction_runner")
    assert done.status == "completed"  # type: ignore[attr-defined]
    assert (done.turns_before, done.turns_after) == (3, 1)  # type: ignore[attr-defined]
    dropped = ("context_size", "context_window", "requested_litellm_id")
    assert not any(hasattr(done, field) for field in dropped)
    assert done.duration_ms >= 0  # type: ignore[attr-defined]
    assert done.turn_id == events(caplog)["turn_finished"].turn_id  # type: ignore[attr-defined]


async def test_a_failing_compaction_is_logged_as_a_warning_with_its_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    compactor = FakeCompactor(after_turns=1, error=ValueError("private text"))
    session = await make_session(compactor=compactor)
    await session.run_turn("turn 0")
    caplog.clear()

    with pytest.raises(Exception, match="Cannot compact conversation"):
        await session.run_turn("turn 1")

    failed = events(caplog)["compaction_finished"]
    assert (failed.levelno, cause_name(failed)) == (logging.WARNING, "ValueError")
    assert failed.status == "failed"  # type: ignore[attr-defined]
    assert failed.exc_info is not None
    written = logging.Formatter().formatException(failed.exc_info)
    assert written.startswith("Traceback (most recent call last)")
    assert written.endswith("ValueError: private text")
    assert failed.duration_ms >= 0  # type: ignore[attr-defined]


async def test_a_compaction_whose_turns_cannot_be_replaced_is_logged_as_failed_too(
    caplog: pytest.LogCaptureFixture,
) -> None:
    compactor = FakeCompactor(after_turns=1, keep=1)
    session = await make_session(compactor=compactor, store=UnreplaceableStore())
    await session.run_turn("turn 0")
    caplog.clear()

    with pytest.raises(TurnFailedError) as caught:
        await session.run_turn("turn 1")

    expected = "CompactorFailedError: Cannot compact conversation (Caused by RuntimeError)"
    assert str(caught.value) == expected
    [finished] = [r for r in caplog.records if r.getMessage() == "compaction_finished"]
    assert (finished.levelno, cause_name(finished)) == (logging.WARNING, "RuntimeError")
    assert finished.status == "failed"  # type: ignore[attr-defined]


async def test_a_turn_that_cannot_be_saved_is_logged_as_failed_with_the_error_of_the_save(
    caplog: pytest.LogCaptureFixture,
) -> None:
    session = await make_session(store=UnsavableStore())
    caplog.clear()

    with pytest.raises(RuntimeError, match="the database is down"):
        await session.run_turn("hello")

    [saved] = [r for r in caplog.records if r.getMessage() == "turn_save_finished"]
    assert (saved.levelno, cause_name(saved)) == (logging.WARNING, "RuntimeError")
    assert saved.status == "failed"  # type: ignore[attr-defined]
    [finished] = [r for r in caplog.records if r.getMessage() == "turn_finished"]
    assert finished.status == "completed"  # type: ignore[attr-defined]  # the run itself went well


async def test_a_turn_cancelled_while_it_is_saved_is_logged_as_cancelled(
    caplog: pytest.LogCaptureFixture,
) -> None:
    store = SlowWriteStore()
    session = await make_session(store=store)
    caplog.clear()
    task = asyncio.create_task(session.run_turn("hello"))
    await store.writing.wait()

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    [saved] = [r for r in caplog.records if r.getMessage() == "turn_save_finished"]
    assert (saved.levelno, saved.status) == (logging.INFO, "cancelled")  # type: ignore[attr-defined]
    [finished] = [r for r in caplog.records if r.getMessage() == "turn_finished"]
    assert finished.status == "completed"  # type: ignore[attr-defined]  # the run itself went well


async def test_a_turn_whose_history_cannot_be_read_logs_nothing(
    caplog: pytest.LogCaptureFixture,
) -> None:
    session = await make_session(store=UnreadableStore())
    caplog.clear()

    with pytest.raises(RuntimeError, match="the database is down"):
        await session.run_turn("hello")

    assert caplog.records == []


async def test_a_failed_turn_that_cannot_be_saved_is_logged_with_the_error_of_the_save(
    caplog: pytest.LogCaptureFixture,
) -> None:
    agent = FailingAgent(
        instructions="Be brief.",
        name="helper",
        model=SMALL,
        error=ValueError("the agent broke"),
        spent={"test/small": Spend()},
    )
    session = await make_session(agent=agent, store=UnsavableStore())
    caplog.clear()

    with pytest.raises(RuntimeError, match="the database is down"):
        await session.run_turn("hello")

    [finished] = [r for r in caplog.records if r.getMessage() == "turn_finished"]
    assert finished.status == "failed"  # type: ignore[attr-defined]
    assert finished.exc_info is not None
    assert "ValueError: the agent broke" in logging.Formatter().formatException(finished.exc_info)
    [saved] = [r for r in caplog.records if r.getMessage() == "turn_save_finished"]
    assert saved.exc_info is not None
    written = logging.Formatter().formatException(saved.exc_info)
    assert "ValueError: the agent broke" not in written
    assert "RuntimeError: the database is down" in written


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

    expected = "CompactorFailedError: Cannot compact conversation (Caused by RuntimeError)"
    assert str(caught.value) == expected
    [failed] = [r for r in caplog.records if r.getMessage() == "compaction_finished"]
    assert (failed.status, cause_name(failed)) == ("failed", "RuntimeError")  # type: ignore[attr-defined]


class EndlessCompactor(FakeCompactor):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    started: asyncio.Event = Field(default_factory=asyncio.Event)

    async def _compact(
        self, conversation: Conversation, *, completion_runner: CompletionRunner, model: Model
    ) -> Conversation:
        self.started.set()
        await asyncio.Event().wait()
        return conversation


async def test_a_cancelled_compaction_is_logged_as_cancelled_without_an_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    compactor = EndlessCompactor(after_turns=1)
    session = await make_session(compactor=compactor)
    await session.run_turn("one")
    caplog.clear()
    task = asyncio.create_task(session.run_turn("two"))
    await compactor.started.wait()

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    done = events(caplog)["compaction_finished"]
    assert (done.levelno, done.status, done.exc_info) == (logging.INFO, "cancelled", None)  # type: ignore[attr-defined]
    assert done.duration_ms >= 0  # type: ignore[attr-defined]
    assert done.turn_id == events(caplog)["turn_finished"].turn_id  # type: ignore[attr-defined]
