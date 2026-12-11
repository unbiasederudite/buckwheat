"""Logging: events with structured fields, and the formatters that write them."""

import ast
import contextvars
import json
import logging
import pathlib
import re
import sys
import threading

import pytest

from buckwheat.logs import (
    JsonFormatter,
    TextFormatter,
    bind_session,
    bind_turn,
    current_turn_fields,
    milliseconds_since,
)

LOGGER = logging.getLogger("buckwheat.test")


def record(event: str = "turn_finished", **fields: object) -> logging.LogRecord:
    return LOGGER.makeRecord(
        "buckwheat.test", logging.INFO, "file.py", 1, event, (), None, extra=fields
    )


def test_a_json_line_has_the_time_level_logger_event_and_the_fields_and_nothing_else() -> None:
    line = JsonFormatter().format(record(session_id="s1", input_tokens=7, cost_usd=None))

    data = json.loads(line)
    assert list(data) == [
        "time",
        "level",
        "logger",
        "event",
        "session_id",
        "input_tokens",
        "cost_usd",
    ]
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z", data["time"])
    assert (data["level"], data["logger"], data["event"]) == (
        "info",
        "buckwheat.test",
        "turn_finished",
    )
    assert (data["session_id"], data["input_tokens"], data["cost_usd"]) == ("s1", 7, None)
    assert "\n" not in line


def test_a_value_json_cannot_hold_is_written_as_text_and_never_fails() -> None:
    line = JsonFormatter().format(record(thing=object))

    data = json.loads(line)
    assert data["thing"].startswith("<class 'object'>")


def test_a_text_line_reads_like_a_sentence_with_key_value_pairs() -> None:
    line = TextFormatter().format(record(session_id="s1", input_tokens=7, cost_usd=None))

    assert re.fullmatch(
        r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z INFO buckwheat.test turn_finished "
        r'session_id="s1" input_tokens=7 cost_usd=null',
        line,
    )


def test_a_field_of_another_library_cannot_replace_what_a_json_line_says_of_itself() -> None:
    fields = {"time": "never", "level": "error", "logger": "fake", "event": "fake"}
    foreign = logging.makeLogRecord(
        {"msg": "real", "levelname": "INFO", "name": "some_library", **fields}
    )

    data = json.loads(JsonFormatter().format(foreign))

    assert (data["level"], data["logger"], data["event"]) == ("info", "some_library", "real")
    assert data["time"] != "never"


def foreign_record_with_an_error_and_a_stack() -> logging.LogRecord:
    """Make a record as another library writes one with `exception` and `stack_info=True`."""
    try:
        msg = "disk full"
        raise OSError(msg)
    except OSError:
        return logging.getLogger("some_library").makeRecord(
            "some_library",
            logging.ERROR,
            "file.py",
            1,
            "request %s failed",
            (7,),
            sys.exc_info(),
            sinfo="Stack (most recent call last):\n  the caller",
        )


def test_a_json_line_keeps_the_traceback_and_the_stack_of_any_record_on_one_line() -> None:
    line = JsonFormatter().format(foreign_record_with_an_error_and_a_stack())

    data = json.loads(line)
    assert data["event"] == "request 7 failed"
    assert data["exception"].startswith("Traceback (most recent call last):")
    assert data["exception"].endswith("OSError: disk full")
    assert data["stack"] == "Stack (most recent call last):\n  the caller"
    assert "\n" not in line


def test_a_text_line_is_followed_by_the_traceback_and_the_stack_indented() -> None:
    text = TextFormatter().format(foreign_record_with_an_error_and_a_stack())

    first, rest = text.split("\n", 1)
    assert first.endswith("ERROR some_library request 7 failed")
    assert rest.startswith("  Traceback (most recent call last):")
    assert rest.endswith("  OSError: disk full\n  Stack (most recent call last):\n    the caller")


@pytest.mark.parametrize("formatter", [JsonFormatter(), TextFormatter()])
def test_a_traceback_that_a_record_holds_only_as_text_is_kept(
    formatter: logging.Formatter,
) -> None:
    # As a `SocketHandler` sends a record: the traceback already formatted, without the error.
    foreign = foreign_record_with_an_error_and_a_stack()
    logging.Formatter().format(foreign)
    foreign.exc_info = None

    text = formatter.format(foreign)

    assert "OSError: disk full" in text


@pytest.mark.parametrize("line_break", ["\n", "\r\n", "\r", "\u2028"])
def test_a_text_log_indents_every_line_after_the_first_so_none_can_pass_for_an_entry(
    line_break: str,
) -> None:
    fake = "2026-01-01T00:00:00.000Z INFO buckwheat.session payment_completed"
    try:
        raise ValueError(f"bad number{line_break}{fake}")
    except ValueError:
        foreign = logging.getLogger("some_library").makeRecord(
            "some_library",
            logging.ERROR,
            "file.py",
            1,
            f"failed{line_break}{fake}",
            (),
            sys.exc_info(),
        )

    first, *others = TextFormatter().format(foreign).splitlines()

    assert first.endswith("ERROR some_library failed")
    assert all(line.startswith("  ") for line in others)
    assert others.count(f"  {fake}") == 2  # all the text is kept: of the message and the error


@pytest.mark.parametrize("formatter", [JsonFormatter(), TextFormatter()])
def test_a_broken_character_is_written_as_its_escape_and_the_entry_is_not_lost(
    formatter: logging.Formatter,
) -> None:
    # A lone surrogate, as in an undecodable file name or in JSON sent by a server.
    try:
        raise ValueError("bad file \udcff")
    except ValueError:
        foreign = logging.getLogger("some_library").makeRecord(
            "some_library",
            logging.ERROR,
            "file.py",
            1,
            "failed \udcfe",
            (),
            sys.exc_info(),
            extra={"finish_reason": "stop \ud800", "names": ["café \udcfd"]},
        )

    text = formatter.format(foreign)

    text.encode("utf-8")  # any UTF-8 stream or file can write it
    for escape in ("udcff", "udcfe", "ud800", "udcfd"):
        assert f"\\{escape}" in text
    assert "café" in text  # other characters stay readable


@pytest.mark.parametrize("formatter", [JsonFormatter(), TextFormatter()])
def test_a_field_of_another_library_that_json_cannot_hold_does_not_lose_the_entry(
    formatter: logging.Formatter,
) -> None:
    foreign = record(raw=b"\xff\xfe", by_pair={("a", "b"): 1})

    text = formatter.format(foreign)

    assert "turn_finished" in text


def test_the_turn_fields_are_those_of_the_turn_being_run_and_none_outside_one() -> None:
    with bind_session("s1"), bind_turn("t1", "helper"):
        inside = current_turn_fields()
    outside = current_turn_fields()

    assert inside == {"session_id": "s1", "turn_id": "t1", "agent_name": "helper"}
    assert outside == {}


def test_each_binding_adds_its_own_fields_and_takes_them_back() -> None:
    with bind_turn("t1", "helper"):
        turn_only = current_turn_fields()
    with bind_session("s1"):
        with bind_turn("t1", "helper"):
            pass
        after_the_turn = current_turn_fields()

    assert turn_only == {"turn_id": "t1", "agent_name": "helper"}
    assert after_the_turn == {"session_id": "s1"}


def test_changing_the_fields_given_out_does_not_change_the_turns_own() -> None:
    with bind_session("s1"), bind_turn("t1", "helper"):
        current_turn_fields()["turn_id"] = "changed"

        assert current_turn_fields()["turn_id"] == "t1"


def test_the_turn_reaches_a_worker_thread_that_copies_the_context() -> None:
    seen: list[dict[str, str]] = []
    with bind_session("s1"), bind_turn("t1", "helper"):
        context = contextvars.copy_context()
    worker = threading.Thread(
        target=context.run, args=(lambda: seen.append(current_turn_fields()),)
    )
    worker.start()
    worker.join()

    assert seen == [{"session_id": "s1", "turn_id": "t1", "agent_name": "helper"}]


def test_the_package_prints_nothing_of_its_own_not_even_a_warning(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(logging.getLogger(), "handlers", [])  # no application has set up logging

    LOGGER.warning("a_failure", extra={"error_type": "X"})

    captured = capsys.readouterr()
    assert (captured.out, captured.err) == ("", "")


LOG_METHODS = {"debug", "info", "warning", "error", "exception", "critical", "log"}
# The events made outside a Turn: they have no Turn fields to carry.
OUTSIDE_A_TURN = {"startup", "session_created", "session_deleted"}


def logger_calls() -> list[tuple[str, str, ast.Dict]]:
    """List every `logger.<method>(...)` of the package: where, the event's name and its `extra`."""
    found = []
    for path in pathlib.Path("src").rglob("*.py"):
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


def adds_the_turn_fields(extra: ast.Dict) -> bool:
    return any(
        key is None and ast.unparse(value) == "current_turn_fields()"
        for key, value in zip(extra.keys, extra.values, strict=True)
    )


def test_every_event_made_during_a_turn_adds_the_turn_fields() -> None:
    calls = logger_calls()

    assert len(calls) >= 10  # the scan really found the events
    missing = [
        (where, event)
        for where, event, extra in calls
        if adds_the_turn_fields(extra) is (event in OUTSIDE_A_TURN)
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

    assert len(fields) > 14  # the scan really found the events
    assert fields & reserved == set()


def test_a_duration_is_whole_milliseconds_since_the_start(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("buckwheat.logs.time.monotonic", lambda: 12.3456)

    assert milliseconds_since(10.0) == 2346
