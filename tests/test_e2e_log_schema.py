"""The log has one schema: every event has its level, its fields and their types, no others."""

import logging

import pytest

from e2e_support import Serve
from log_support import (
    SCHEMA,
    cancel_scenario,
    check_schema,
    error_text,
    kind,
    respond,
    run_scenario,
    summarizer_fails,
)

pytestmark = pytest.mark.usefixtures("record_debug_logs")


async def test_every_event_has_its_level_its_fields_and_their_types(
    serve: Serve,
    caplog: pytest.LogCaptureFixture,
) -> None:
    events = await run_scenario(serve(respond), caplog)
    failed_compaction = (await summarizer_fails(serve, caplog)).records
    caplog.clear()
    cancelled = await cancel_scenario(serve, caplog)

    every = [*events, *failed_compaction, *cancelled]
    seen = {kind(event) for event in every}
    assert seen <= set(SCHEMA)
    assert set(SCHEMA) - seen == {"turn_save_finished failed"}  # asserted in test_session_logging
    for event in every:
        check_schema(event)


async def test_every_event_that_failed_has_the_traceback_of_its_error(
    serve: Serve,
    caplog: pytest.LogCaptureFixture,
) -> None:
    events = await run_scenario(serve(respond), caplog)
    caplog.clear()
    events += await cancel_scenario(serve, caplog)

    for event in events:
        failed = event.exc_info is not None
        status = getattr(event, "status", None)
        assert (status == "failed") is failed, event  # a cancelled one has no traceback
        if status is not None:
            at_info = {"turn_finished", "compaction_finished"}
            usual = logging.INFO if event.getMessage() in at_info else logging.DEBUG
            assert event.levelno == (logging.WARNING if failed else usual), event
        if failed:
            assert error_text(event).startswith(("Traceback", "  + Exception")), event
