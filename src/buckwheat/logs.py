"""The fields and formatters of log events."""

import json
import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Any, override

logging.getLogger("buckwheat").addHandler(logging.NullHandler())

_STANDARD_ATTRIBUTES = frozenset(logging.makeLogRecord({}).__dict__) | {"message", "asctime"}
_turn_fields: ContextVar[dict[str, str] | None] = ContextVar("turn_fields", default=None)


class JsonFormatter(logging.Formatter):
    """A Formatter that writes a record as a JSON object."""

    @override
    def format(self, record: logging.LogRecord) -> str:
        """Format a record as one JSON object.

        Args:
            record: The log record.

        Returns:
            The JSON text.
        """
        head = {
            "time": _time(record),
            "level": record.levelname.lower(),
            "logger": record.name,
            "event": record.getMessage(),
        }
        tail = {}
        exception = self.formatException(record.exc_info) if record.exc_info else record.exc_text
        if exception:
            tail["exception"] = exception
        if record.stack_info:
            tail["stack"] = self.formatStack(record.stack_info)
        return _writable(_to_json({**head, **_fields(record), **head, **tail}))


class TextFormatter(logging.Formatter):
    """A Formatter that writes a record as a line of `key=value` pairs."""

    @override
    def format(self, record: logging.LogRecord) -> str:
        """Format a record as text, indenting the lines after the first.

        Args:
            record: The log record.

        Returns:
            The text.
        """
        return _writable("\n  ".join(super().format(record).splitlines()))

    @override
    def formatMessage(self, record: logging.LogRecord) -> str:
        """Format the time, level, logger, event and fields of a record.

        Args:
            record: The log record.

        Returns:
            The text.
        """
        pairs = (f"{key}={_to_json(value)}" for key, value in _fields(record).items())
        head = f"{_time(record)} {record.levelname} {record.name} {record.getMessage()}"
        return " ".join([head, *pairs])


def milliseconds_since(started: float) -> int:
    """Measure the time since a starting point.

    Args:
        started: The starting `time.monotonic()` value.

    Returns:
        The time in whole milliseconds.
    """
    return round((time.monotonic() - started) * 1000)


@contextmanager
def bind_session(session_id: str) -> Iterator[None]:
    """Bind the log field of a Session within a block.

    Args:
        session_id: The id of the Session.
    """
    with _bound({"session_id": session_id}):
        yield


@contextmanager
def bind_turn(turn_id: str, agent_name: str) -> Iterator[None]:
    """Bind the log fields of a Turn within a block.

    Args:
        turn_id: The id of the Turn.
        agent_name: The name of the Agent that runs the Turn.
    """
    with _bound({"turn_id": turn_id, "agent_name": agent_name}):
        yield


@contextmanager
def _bound(fields: dict[str, str]) -> Iterator[None]:
    token = _turn_fields.set({**current_turn_fields(), **fields})
    try:
        yield
    finally:
        _turn_fields.reset(token)


def current_turn_fields() -> dict[str, str]:
    """Get the log fields of the current Turn.

    Returns:
        Those bound of `session_id`, `turn_id` and `agent_name`; an empty dict outside a Turn.
    """
    return dict(_turn_fields.get() or {})


def _fields(record: logging.LogRecord) -> dict[str, Any]:
    return {key: value for key, value in record.__dict__.items() if key not in _STANDARD_ATTRIBUTES}


def _to_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str, skipkeys=True)


def _writable(text: str) -> str:
    return text.encode(errors="backslashreplace").decode()


def _time(record: logging.LogRecord) -> str:
    moment = datetime.fromtimestamp(record.created, UTC)
    return moment.isoformat(timespec="milliseconds").replace("+00:00", "Z")
