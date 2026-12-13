"""A TurnSaver stores a Turn and logs what it did: the saving, nothing else."""

import asyncio
import logging
from typing import override

import pytest

from buckwheat.logs import bind_session, bind_turn
from buckwheat.session.stored_session import StoredSession
from buckwheat.session.turn_saver import TurnSaver
from buckwheat.session_stores.in_memory import InMemorySessionStore
from buckwheat.turn import Turn
from fakes import make_turn


class FailingWriteStore(InMemorySessionStore):
    """A SessionStore that cannot write a Turn."""

    def __init__(self, error: BaseException) -> None:
        super().__init__()
        self._error = error

    @override
    async def add_turn(self, session_id: str, turn: Turn) -> None:
        raise self._error


async def open_saver(
    store: InMemorySessionStore | None = None,
) -> tuple[TurnSaver, InMemorySessionStore, str]:
    store = store or InMemorySessionStore()
    session_id = await store.create_session()
    return TurnSaver(StoredSession(store, session_id)), store, session_id


def a_turn() -> Turn:
    return make_turn("hello").model_copy(update={"id": "t1", "agent_name": "helper"})


def saved(caplog: pytest.LogCaptureFixture) -> logging.LogRecord:
    [record] = [r for r in caplog.records if r.getMessage() == "turn_save_finished"]
    return record


async def test_a_turn_is_stored() -> None:
    saver, store, session_id = await open_saver()

    await saver.save(a_turn())

    assert (await store.get_conversation(session_id)).turns == [a_turn()]


async def test_the_turn_save_finished_event_has_the_bound_ids_and_the_status(
    caplog: pytest.LogCaptureFixture,
) -> None:
    saver, _, session_id = await open_saver()
    caplog.set_level(logging.DEBUG, logger="buckwheat")

    with bind_session(session_id), bind_turn("t1", "helper"):
        await saver.save(a_turn())

    record = saved(caplog)
    assert (record.levelno, record.name) == (logging.DEBUG, "buckwheat.session.turn_saver")
    assert (record.session_id, record.turn_id) == (session_id, "t1")  # type: ignore[attr-defined]
    assert record.agent_name == "helper"  # type: ignore[attr-defined]
    assert record.status == "completed"  # type: ignore[attr-defined]
    assert isinstance(record.duration_ms, int)  # type: ignore[attr-defined]


async def test_a_turn_that_cannot_be_stored_raises_the_storage_error_and_is_logged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    saver, _, _ = await open_saver(FailingWriteStore(OSError("disk full")))
    caplog.set_level(logging.DEBUG, logger="buckwheat")

    with pytest.raises(OSError, match="disk full"):
        await saver.save(a_turn())

    record = saved(caplog)
    assert (record.levelno, record.status) == (logging.WARNING, "failed")  # type: ignore[attr-defined]
    assert record.exc_info is not None
    assert str(record.exc_info[1]) == "disk full"


async def test_a_cancelled_save_is_logged_as_cancelled_and_the_cancellation_goes_on(
    caplog: pytest.LogCaptureFixture,
) -> None:
    saver, _, _ = await open_saver(FailingWriteStore(asyncio.CancelledError()))
    caplog.set_level(logging.DEBUG, logger="buckwheat")

    with pytest.raises(asyncio.CancelledError):
        await saver.save(a_turn())

    record = saved(caplog)
    assert (record.levelno, record.status) == (logging.INFO, "cancelled")  # type: ignore[attr-defined]
