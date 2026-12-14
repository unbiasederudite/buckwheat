"""The Harness logs an event, with the id of the Session, when it creates or deletes a Session."""

import logging

import pytest

from buckwheat.exceptions import SessionBusyError, SessionNotFoundError
from buckwheat.session_stores.in_memory import InMemorySessionStore
from fakes import logged, make_harness


async def test_a_new_session_is_logged_with_its_id(caplog: pytest.LogCaptureFixture) -> None:
    harness = make_harness()
    caplog.set_level(logging.INFO, logger="buckwheat")

    session = await harness.create_session()

    [found] = logged(caplog.records, "session_created")
    assert (found.name, found.levelno) == ("buckwheat.harness", logging.INFO)
    assert found.session_id == session.id  # type: ignore[attr-defined]


async def test_deleting_a_session_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    harness = make_harness()
    session = await harness.create_session()
    caplog.set_level(logging.INFO, logger="buckwheat")

    await harness.delete_session(session.id)

    [found] = logged(caplog.records, "session_deleted")
    assert (found.name, found.levelno) == ("buckwheat.harness", logging.INFO)
    assert found.session_id == session.id  # type: ignore[attr-defined]


async def test_a_delete_that_is_refused_logs_no_session_deleted(
    caplog: pytest.LogCaptureFixture,
) -> None:
    store = InMemorySessionStore()
    harness = make_harness(store=store)
    session = await harness.create_session()
    caplog.set_level(logging.INFO, logger="buckwheat")

    with pytest.raises(SessionNotFoundError):
        await harness.delete_session("missing")
    async with store.claim_session(session.id):
        with pytest.raises(SessionBusyError):
            await harness.delete_session(session.id)

    assert logged(caplog.records, "session_deleted") == []
