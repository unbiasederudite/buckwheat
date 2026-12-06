"""A TurnSaver stores a Turn and its context size, and logs how the Turn ended."""

import asyncio
import logging
import time

import pytest

from buckwheat.exceptions import SessionNotFoundError
from buckwheat.memory.in_memory import InMemoryMemory
from buckwheat.turn import Turn
from buckwheat.turn_saver import TurnSaver
from fakes import make_turn

pytestmark = pytest.mark.usefixtures("record_debug_logs")


class UnsavableMemory(InMemoryMemory):
    async def add_turn(
        self, session_id: str, turn: Turn, *, context_tokens: int | None = None
    ) -> None:
        msg = "the database is down"
        raise RuntimeError(msg)


class CancelledMemory(InMemoryMemory):
    async def add_turn(
        self, session_id: str, turn: Turn, *, context_tokens: int | None = None
    ) -> None:
        raise asyncio.CancelledError


def failed_turn() -> Turn:
    return make_turn("bad").model_copy(update={"error_message": "Cannot run agent"})


async def save(
    memory: InMemoryMemory,
    turn: Turn,
    *,
    error: BaseException | None = None,
    context_tokens: int | None = 15,
) -> str:
    session_id = await memory.create_session("helper")
    await TurnSaver(memory).save(
        session_id, turn, error=error, started=time.monotonic(), context_tokens=context_tokens
    )
    return session_id


async def test_it_stores_the_turn_and_the_context_size_of_a_completed_turn() -> None:
    memory = InMemoryMemory()
    turn = make_turn("a")

    session_id = await save(memory, turn, context_tokens=15)

    assert await memory.list_turns(session_id) == [turn]
    assert await memory.get_context_tokens(session_id) == 15


async def test_it_keeps_no_context_size_if_there_is_none() -> None:
    memory = InMemoryMemory()

    session_id = await save(memory, make_turn("a"), context_tokens=None)

    assert await memory.get_context_tokens(session_id) is None


async def test_it_stores_a_failed_turn_without_a_context_size() -> None:
    memory = InMemoryMemory()
    turn = failed_turn()

    session_id = await save(memory, turn, error=RuntimeError("boom"), context_tokens=15)

    assert await memory.list_turns(session_id) == [turn]
    assert await memory.get_context_tokens(session_id) is None


async def test_it_logs_a_completed_turn_at_info_with_its_numbers(
    caplog: pytest.LogCaptureFixture,
) -> None:
    await save(InMemoryMemory(), make_turn("a"))

    [finished] = caplog.records
    assert finished.getMessage() == "turn_finished"
    assert (finished.levelno, finished.name) == (logging.INFO, "buckwheat.turn_saver")
    assert finished.status == "completed"  # type: ignore[attr-defined]
    assert finished.requested_model_id == "test/small"  # type: ignore[attr-defined]
    assert (finished.input_tokens, finished.output_tokens) == (1, 2)  # type: ignore[attr-defined]
    assert finished.exc_info is None


async def test_it_logs_a_failed_turn_at_warning_with_the_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    error = RuntimeError("boom")

    await save(InMemoryMemory(), failed_turn(), error=error)

    [finished] = caplog.records
    assert finished.levelno == logging.WARNING
    assert finished.status == "failed"  # type: ignore[attr-defined]
    assert finished.exc_info is not None
    assert finished.exc_info[1] is error


async def test_it_logs_a_cancelled_turn_at_info(caplog: pytest.LogCaptureFixture) -> None:
    await save(InMemoryMemory(), failed_turn(), error=asyncio.CancelledError())

    [finished] = caplog.records
    assert (finished.levelno, finished.status) == (logging.INFO, "cancelled")  # type: ignore[attr-defined]


async def test_a_failed_save_is_logged_as_failed_and_raised(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with pytest.raises(RuntimeError, match="the database is down"):
        await save(UnsavableMemory(), make_turn("a"))

    [finished] = caplog.records
    assert finished.status == "failed"  # type: ignore[attr-defined]
    assert finished.exc_info is not None
    assert isinstance(finished.exc_info[1], RuntimeError)


async def test_a_cancelled_save_is_logged_as_cancelled_and_raised(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with pytest.raises(asyncio.CancelledError):
        await save(CancelledMemory(), make_turn("a"))

    [finished] = caplog.records
    assert finished.status == "cancelled"  # type: ignore[attr-defined]


async def test_it_raises_if_the_session_is_gone() -> None:
    saver = TurnSaver(InMemoryMemory())

    with pytest.raises(SessionNotFoundError):
        await saver.save(
            "missing", make_turn("a"), error=None, started=time.monotonic(), context_tokens=1
        )


@pytest.mark.parametrize(
    ("turn", "error"),
    [(make_turn("a"), RuntimeError("boom")), (failed_turn(), None)],
    ids=["error without message", "message without error"],
)
async def test_it_refuses_a_turn_whose_error_and_error_message_disagree_and_stores_nothing(
    turn: Turn, error: BaseException | None, caplog: pytest.LogCaptureFixture
) -> None:
    memory = InMemoryMemory()
    session_id = await memory.create_session("helper")

    with pytest.raises(ValueError, match="Cannot save turn"):
        await TurnSaver(memory).save(
            session_id, turn, error=error, started=time.monotonic(), context_tokens=1
        )

    assert await memory.list_turns(session_id) == []
    assert await memory.get_context_tokens(session_id) is None
    assert caplog.records == []
