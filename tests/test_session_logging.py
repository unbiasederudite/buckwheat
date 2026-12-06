"""The events of a Turn: how it ended, what it spent, and a compaction."""

import asyncio
import logging

import pytest
from pydantic import ConfigDict, Field

from buckwheat.cost import Cost
from buckwheat.exceptions import TurnFailedError
from buckwheat.ledger import SpendLedger
from buckwheat.logs import JsonFormatter, TextFormatter
from buckwheat.memory.in_memory import InMemoryMemory
from buckwheat.model import Model
from buckwheat.session import Session
from buckwheat.spend import Spend
from buckwheat.turn import Turn
from buckwheat.usage import Usage
from e2e_support import print_logs
from fakes import (
    FAKE_COST,
    FAKE_USAGE,
    BlockingAgent,
    FailingAgent,
    FakeCompaction,
    SlowWriteMemory,
    cause_name,
    make_harness,
)
from log_support import events

pytestmark = pytest.mark.usefixtures("record_debug_logs")

SPENT = {"test/small": Spend(usage=Usage(input_tokens=3, output_tokens=2), cost=Cost(usd=0.5))}


class UnreadableMemory(InMemoryMemory):
    async def list_turns(self, session_id: str) -> list[Turn]:
        msg = "the database is down"
        raise RuntimeError(msg)


class UnsavableMemory(InMemoryMemory):
    async def add_turn(
        self, session_id: str, turn: Turn, *, context_tokens: int | None = None
    ) -> None:
        msg = "the database is down"
        raise RuntimeError(msg)


class UnreplaceableMemory(InMemoryMemory):
    async def replace_turns(self, session_id: str, turns: list[Turn]) -> None:
        msg = "the database is down"
        raise RuntimeError(msg)


async def make_session(**options: object) -> Session:
    return await make_harness(**options).create_session("helper")  # type: ignore[arg-type]


async def test_a_completed_turn_logs_one_event_when_it_ends(
    caplog: pytest.LogCaptureFixture,
) -> None:
    session = await make_session()
    caplog.clear()

    await session.send_turn("hello", offered_tool_names=[])

    [finished] = caplog.records
    assert finished.getMessage() == "turn_finished"
    assert (finished.levelno, finished.name) == (logging.INFO, "buckwheat.turn_saver")
    assert finished.status == "completed"  # type: ignore[attr-defined]
    assert finished.requested_model_id == "test/small"  # type: ignore[attr-defined]
    assert finished.input_tokens == FAKE_USAGE.input_tokens  # type: ignore[attr-defined]
    assert finished.output_tokens == FAKE_USAGE.output_tokens  # type: ignore[attr-defined]
    assert finished.cost_usd == FAKE_COST.usd  # type: ignore[attr-defined]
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

    await session.send_turn("one")
    await session.send_turn("two")

    first, second = caplog.records
    assert {first.session_id, second.session_id} == {session.session_id}  # type: ignore[attr-defined]
    assert first.turn_id != second.turn_id  # type: ignore[attr-defined]


async def test_every_event_of_a_turn_names_its_agent(caplog: pytest.LogCaptureFixture) -> None:
    session = await make_session()
    caplog.clear()

    await session.send_turn("hello")

    assert [r.agent_name for r in caplog.records] == ["helper"]  # type: ignore[attr-defined]


async def test_the_turn_id_in_the_log_is_the_one_on_the_returned_and_the_stored_turn(
    caplog: pytest.LogCaptureFixture,
) -> None:
    memory = InMemoryMemory()
    session = await make_session(memory=memory)
    caplog.clear()

    turn = await session.send_turn("hello")

    [stored] = await memory.list_turns(session.session_id)
    assert stored.turn_id == turn.turn_id
    assert {r.turn_id for r in caplog.records} == {turn.turn_id}  # type: ignore[attr-defined]


async def test_the_stored_turn_and_the_log_of_a_failed_turn_share_its_id(
    caplog: pytest.LogCaptureFixture,
) -> None:
    memory = InMemoryMemory()
    agent = FailingAgent(instructions="Be brief.", model_name="small", error=RuntimeError("boom"))
    session = await make_session(agent=agent, memory=memory)
    caplog.clear()

    with pytest.raises(TurnFailedError):
        await session.send_turn("hello")

    [stored] = await memory.list_turns(session.session_id)
    assert events(caplog)["turn_finished"].turn_id == stored.turn_id  # type: ignore[attr-defined]


async def test_a_failed_turn_is_logged_as_a_warning_with_the_type_of_the_error_and_its_spend(
    caplog: pytest.LogCaptureFixture,
) -> None:
    agent = FailingAgent(
        instructions="Be brief.",
        model_name="small",
        error=RuntimeError("secret"),
        spent=SPENT,
    )
    session = await make_session(agent=agent)
    caplog.clear()

    with pytest.raises(Exception, match="RuntimeError"):
        await session.send_turn("hello")

    finished = events(caplog)["turn_finished"]
    assert finished.levelno == logging.WARNING
    assert (finished.status, cause_name(finished)) == ("failed", "RuntimeError")  # type: ignore[attr-defined]
    assert (finished.input_tokens, finished.output_tokens) == (3, 2)  # type: ignore[attr-defined]
    assert finished.cost_usd == 0.5  # type: ignore[attr-defined]


async def test_a_cancelled_turn_is_logged_as_cancelled(caplog: pytest.LogCaptureFixture) -> None:
    blocker = BlockingAgent(instructions="Be brief.", model_name="small", spent=SPENT)
    session = await make_session(agent=blocker)
    caplog.clear()
    task = asyncio.create_task(session.send_turn("hello"))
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
    compaction = FakeCompaction(after_turns=1, keep=1, summary_text="THE SUMMARY")
    session = await make_session(compaction=compaction)

    await session.send_turn("hello there")
    await session.send_turn("and again")

    assert "compaction_finished" in events(caplog)
    logged = repr([r.__dict__ for r in caplog.records])
    assert "hello there" not in logged
    assert "THE SUMMARY" not in logged


async def test_a_turn_that_did_not_fail_has_no_error_fields(
    caplog: pytest.LogCaptureFixture,
) -> None:
    session = await make_session()
    caplog.clear()

    await session.send_turn("hello")

    finished = events(caplog)["turn_finished"]
    assert finished.exc_info is None


async def test_a_failed_turn_logs_the_texts_and_the_stack_of_its_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    agent = FailingAgent(instructions="Be brief.", model_name="small", error=RuntimeError("boom"))
    session = await make_session(agent=agent)
    caplog.clear()

    with pytest.raises(Exception, match=r"^RuntimeError$"):
        await session.send_turn("hello")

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
    agent = FailingAgent(instructions="Be brief.", model_name="small", error=BrokenText())
    session = await make_session(agent=agent)

    with pytest.raises(TurnFailedError, match=r"^BrokenText$"):
        await session.send_turn("hello")

    written = capsys.readouterr().err
    assert "turn_finished" in written
    assert "<exception str() failed>" in written


async def test_a_compaction_is_logged_with_the_turns_before_and_after(
    caplog: pytest.LogCaptureFixture,
) -> None:
    compaction = FakeCompaction(after_turns=3, keep=1)
    session = await make_session(compaction=compaction)
    for n in range(3):
        await session.send_turn(f"turn {n}")
    caplog.clear()

    await session.send_turn("turn 3")

    done = events(caplog)["compaction_finished"]
    assert (done.levelno, done.name) == (logging.INFO, "buckwheat.compactor")
    assert done.status == "completed"  # type: ignore[attr-defined]
    assert (done.turns_before, done.turns_after) == (3, 2)  # type: ignore[attr-defined]
    dropped = ("context_tokens", "context_window", "requested_model_id")
    assert not any(hasattr(done, field) for field in dropped)
    assert done.duration_ms >= 0  # type: ignore[attr-defined]
    assert done.turn_id == events(caplog)["turn_finished"].turn_id  # type: ignore[attr-defined]


async def test_a_failing_compaction_is_logged_as_a_warning_with_its_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    compaction = FakeCompaction(after_turns=1, error=ValueError("private text"))
    session = await make_session(compaction=compaction)
    await session.send_turn("turn 0")
    caplog.clear()

    with pytest.raises(Exception, match="Cannot compact history"):
        await session.send_turn("turn 1")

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
    compaction = FakeCompaction(after_turns=1, keep=1)
    session = await make_session(compaction=compaction, memory=UnreplaceableMemory())
    await session.send_turn("turn 0")
    caplog.clear()

    with pytest.raises(TurnFailedError) as caught:
        await session.send_turn("turn 1")

    expected = "CompactionFailedError: Cannot compact history (Caused by RuntimeError)"
    assert str(caught.value) == expected
    [finished] = [r for r in caplog.records if r.getMessage() == "compaction_finished"]
    assert (finished.levelno, cause_name(finished)) == (logging.WARNING, "RuntimeError")
    assert finished.status == "failed"  # type: ignore[attr-defined]


async def test_a_turn_that_cannot_be_saved_is_logged_as_failed_with_the_error_of_the_save(
    caplog: pytest.LogCaptureFixture,
) -> None:
    session = await make_session(memory=UnsavableMemory())
    caplog.clear()

    with pytest.raises(RuntimeError, match="the database is down"):
        await session.send_turn("hello")

    [finished] = [r for r in caplog.records if r.getMessage() == "turn_finished"]
    assert (finished.levelno, cause_name(finished)) == (logging.WARNING, "RuntimeError")
    assert finished.status == "failed"  # type: ignore[attr-defined]


async def test_a_turn_cancelled_while_it_is_saved_is_logged_as_cancelled(
    caplog: pytest.LogCaptureFixture,
) -> None:
    memory = SlowWriteMemory()
    session = await make_session(memory=memory)
    caplog.clear()
    task = asyncio.create_task(session.send_turn("hello"))
    await memory.writing.wait()

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    [finished] = [r for r in caplog.records if r.getMessage() == "turn_finished"]
    assert (finished.status, cause_name(finished)) == ("cancelled", "CancelledError")  # type: ignore[attr-defined]


async def test_a_turn_whose_history_cannot_be_read_logs_nothing(
    caplog: pytest.LogCaptureFixture,
) -> None:
    session = await make_session(memory=UnreadableMemory())
    caplog.clear()

    with pytest.raises(RuntimeError, match="the database is down"):
        await session.send_turn("hello")

    assert caplog.records == []


async def test_a_failed_turn_that_cannot_be_saved_is_logged_with_the_error_of_the_save(
    caplog: pytest.LogCaptureFixture,
) -> None:
    agent = FailingAgent(
        instructions="Be brief.",
        model_name="small",
        error=ValueError("the agent broke"),
    )
    session = await make_session(agent=agent, memory=UnsavableMemory())
    caplog.clear()

    with pytest.raises(RuntimeError, match="the database is down"):
        await session.send_turn("hello")

    [finished] = [r for r in caplog.records if r.getMessage() == "turn_finished"]
    assert finished.status == "failed"  # type: ignore[attr-defined]
    assert finished.exc_info is not None
    written = logging.Formatter().formatException(finished.exc_info)
    assert "ValueError: the agent broke" not in written
    assert "RuntimeError: the database is down" in written


async def test_an_unreadable_context_window_is_a_failed_compaction_too(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(model: Model) -> int:
        msg = "the price table is broken"
        raise RuntimeError(msg)

    monkeypatch.setattr(Model, "get_context_window", broken)
    session = await make_session(compaction=FakeCompaction(after_turns=1))
    caplog.clear()

    with pytest.raises(TurnFailedError) as caught:
        await session.send_turn("hello")

    expected = "CompactionFailedError: Cannot compact history (Caused by RuntimeError)"
    assert str(caught.value) == expected
    [failed] = [r for r in caplog.records if r.getMessage() == "compaction_finished"]
    assert (failed.status, cause_name(failed)) == ("failed", "RuntimeError")  # type: ignore[attr-defined]


class EndlessCompaction(FakeCompaction):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    started: asyncio.Event = Field(default_factory=asyncio.Event)

    async def compact(
        self, turns: list[Turn], *, model: Model, spend_ledger: SpendLedger
    ) -> list[Turn]:
        self.started.set()
        await asyncio.Event().wait()
        return turns


async def test_a_cancelled_compaction_is_logged_as_cancelled_without_an_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    compaction = EndlessCompaction(after_turns=1)
    session = await make_session(compaction=compaction)
    await session.send_turn("one")
    caplog.clear()
    task = asyncio.create_task(session.send_turn("two"))
    await compaction.started.wait()

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    done = events(caplog)["compaction_finished"]
    assert (done.levelno, done.status, done.exc_info) == (logging.INFO, "cancelled", None)  # type: ignore[attr-defined]
    assert done.duration_ms >= 0  # type: ignore[attr-defined]
    assert done.turn_id == events(caplog)["turn_finished"].turn_id  # type: ignore[attr-defined]
