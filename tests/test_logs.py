"""The log fields a Turn binds, and a scan of the package: every event adds them or says why not."""

import ast
import contextvars
import logging
import pathlib
import threading
from types import SimpleNamespace

import pytest

import buckwheat
from buckwheat import Spend
from buckwheat.logs import (
    bind_session,
    bind_turn,
    get_log_fields,
    milliseconds_since,
)
from log_support import OUTSIDE_A_TURN


def test_the_log_fields_are_those_of_the_turn_being_run_and_none_outside_one() -> None:
    with bind_session("s1"), bind_turn("t1", "helper"):
        inside = get_log_fields()
    outside = get_log_fields()

    assert inside == {"session_id": "s1", "turn_id": "t1", "agent_name": "helper"}
    assert outside == {}


def test_each_binding_adds_its_own_fields_and_takes_them_back() -> None:
    with bind_turn("t1", "helper"):
        turn_only = get_log_fields()
    with bind_session("s1"):
        with bind_turn("t1", "helper"):
            pass
        after_the_turn = get_log_fields()

    assert turn_only == {"turn_id": "t1", "agent_name": "helper"}
    assert after_the_turn == {"session_id": "s1"}


def test_changing_the_fields_given_out_does_not_change_the_turns_own() -> None:
    with bind_session("s1"), bind_turn("t1", "helper"):
        get_log_fields()["turn_id"] = "changed"

        assert get_log_fields()["turn_id"] == "t1"


def test_the_turn_reaches_a_worker_thread_that_copies_the_context() -> None:
    seen: list[dict[str, str]] = []
    with bind_session("s1"), bind_turn("t1", "helper"):
        context = contextvars.copy_context()
    worker = threading.Thread(target=context.run, args=(lambda: seen.append(get_log_fields()),))
    worker.start()
    worker.join()

    assert seen == [{"session_id": "s1", "turn_id": "t1", "agent_name": "helper"}]


def test_the_package_prints_nothing_of_its_own_not_even_a_warning(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(logging.getLogger(), "handlers", [])  # no application has set up logging

    logging.getLogger("buckwheat.test").warning("a_failure", extra={"error_type": "X"})

    captured = capsys.readouterr()
    assert (captured.out, captured.err) == ("", "")


LOG_METHODS = {"debug", "info", "warning", "error", "exception", "critical", "log"}
PACKAGE = pathlib.Path(buckwheat.__file__).parent


def logger_calls() -> list[tuple[str, str, ast.Dict]]:
    """List every `logger.<method>(...)` of the package: where, the event's name and its `extra`."""
    found = []
    for path in PACKAGE.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if not (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in LOG_METHODS
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "logger"
            ):
                continue
            where = f"{path.name}:{node.lineno}"
            event = node.args[1 if node.func.attr == "log" else 0]
            assert isinstance(event, ast.Constant), where
            [extra] = [keyword.value for keyword in node.keywords if keyword.arg == "extra"]
            assert isinstance(extra, ast.Dict), where
            found.append((where, str(event.value), extra))
    return found


def adds_the_log_fields(extra: ast.Dict) -> bool:
    return any(
        key is None and ast.unparse(value) == "get_log_fields()"
        for key, value in zip(extra.keys, extra.values, strict=True)
    )


def test_every_event_made_during_a_turn_adds_the_log_fields() -> None:
    calls = logger_calls()

    assert len(calls) >= 10  # the scan really found the events
    missing = [
        (where, event)
        for where, event, extra in calls
        if adds_the_log_fields(extra) is (event in OUTSIDE_A_TURN)
    ]
    assert not missing


def test_no_event_field_of_ours_clashes_with_an_attribute_of_a_log_record() -> None:
    """A clashing name makes `logging` raise a KeyError inside the code that logs."""
    reserved = set(logging.makeLogRecord({}).__dict__) | {"message", "asctime"}
    fields = {
        key.value
        for _, _, extra in logger_calls()
        for key in extra.keys
        if isinstance(key, ast.Constant)
    }

    fields |= set(Spend.model_fields)  # spread into an event, so not literal keys
    assert len(fields) > 10  # the scan really found the events
    assert fields & reserved == set()


def test_a_duration_is_whole_milliseconds_since_the_start(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("buckwheat.logs.time", SimpleNamespace(monotonic=lambda: 12.3456))

    assert milliseconds_since(10.0) == 2346
