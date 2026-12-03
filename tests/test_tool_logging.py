"""The events of a tool call: how long it took and how it ended, never its arguments or result."""

import asyncio
import logging

import pytest

from buckwheat.exceptions import ToolFailedError
from buckwheat.logs import bind_turn
from fakes import TimeoutRaisingTool, cause_name, python_tool

pytestmark = pytest.mark.usefixtures("record_debug_logs")


def logged_error(record: logging.LogRecord) -> str:
    """The error of a record, as any formatter writes it."""
    assert record.exc_info is not None
    return logging.Formatter().formatException(record.exc_info)


def only(caplog: pytest.LogCaptureFixture) -> logging.LogRecord:
    [record] = caplog.records
    return record


async def test_a_call_that_works_is_logged_with_its_tool_status_and_duration(
    caplog: pytest.LogCaptureFixture,
) -> None:
    await python_tool("add").call("sum", {"a": 2, "b": 3})

    found = only(caplog)
    assert (found.getMessage(), found.levelno, found.name) == (
        "tool_call_finished",
        logging.DEBUG,
        "buckwheat.tools.base",
    )
    assert found.tool_name == "sum"  # type: ignore[attr-defined]
    assert (found.status, found.exc_info) == ("completed", None)  # type: ignore[attr-defined]
    assert isinstance(found.duration_ms, int)  # type: ignore[attr-defined]


async def test_a_failing_call_is_a_warning_with_the_type_of_the_cause_and_its_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with pytest.raises(ToolFailedError):
        await python_tool("leaks_secret").call("tool", {})

    found = only(caplog)
    assert (found.levelno, found.status) == (logging.WARNING, "failed")  # type: ignore[attr-defined]
    assert cause_name(found) == "RuntimeError"
    assert "hunter2" in logged_error(found)


async def test_invalid_arguments_are_a_failed_call_whose_values_are_not_logged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with pytest.raises(ToolFailedError):
        await python_tool("add").call("tool", {"a": "PRIVATE-VALUE", "b": 1})

    found = only(caplog)
    assert (found.status, cause_name(found)) == ("failed", "ValidationError")  # type: ignore[attr-defined]
    assert "PRIVATE-VALUE" not in repr(found.__dict__)


async def test_a_call_that_takes_too_long_is_logged_as_failed_with_our_timeout_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with pytest.raises(ToolFailedError):
        await python_tool("sleep_async", timeout=0.05).call("tool", {"seconds": 5})

    found = only(caplog)
    assert (found.levelno, found.status) == (logging.WARNING, "failed")  # type: ignore[attr-defined]
    assert "ToolFailedError: Cannot run tool: timed out after 0.05 seconds" in logged_error(found)
    assert found.duration_ms >= 40  # type: ignore[attr-defined]


async def test_a_timeout_error_of_the_tool_itself_is_not_logged_as_our_timeout(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with pytest.raises(TimeoutError):
        await TimeoutRaisingTool(timeout=5).call("slow", {})

    found = only(caplog)
    assert (found.status, cause_name(found)) == ("failed", "TimeoutError")  # type: ignore[attr-defined]
    assert "timed out after" not in logged_error(found)
    assert found.tool_name == "slow"  # type: ignore[attr-defined]


async def test_a_call_carries_the_ids_of_the_turn_it_belongs_to(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with bind_turn("s1", "t1", "helper"):
        await python_tool("add").call("tool", {"a": 1, "b": 2})

    found = only(caplog)
    assert (found.session_id, found.turn_id) == ("s1", "t1")  # type: ignore[attr-defined]


async def test_a_failure_is_logged_with_its_traceback_and_its_chain(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with pytest.raises(ToolFailedError):
        await python_tool("leaks_secret").call("tool", {})

    text = logged_error(only(caplog))
    assert text.startswith("Traceback (most recent call last)")
    assert "RuntimeError: password=hunter2" in text
    assert "ToolFailedError: Cannot run tool (Caused by RuntimeError)" in text


async def test_a_call_that_works_is_logged_without_an_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    await python_tool("add").call("tool", {"a": 1, "b": 2})

    assert only(caplog).exc_info is None


async def test_a_cancelled_call_is_logged_as_cancelled_without_an_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    task = asyncio.create_task(python_tool("sleep_async").call("nap", {"seconds": 5}))
    await asyncio.sleep(0.05)

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    found = only(caplog)
    assert (found.getMessage(), found.levelno) == ("tool_call_finished", logging.DEBUG)
    assert (found.status, found.exc_info) == ("cancelled", None)  # type: ignore[attr-defined]
    assert found.tool_name == "nap"  # type: ignore[attr-defined]
    assert isinstance(found.duration_ms, int)  # type: ignore[attr-defined]
