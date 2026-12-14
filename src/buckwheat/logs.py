"""The log fields of a Session and a Turn, and the helpers that bind, read and time them."""

import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

logging.getLogger("buckwheat").addHandler(logging.NullHandler())

_log_fields: ContextVar[dict[str, str] | None] = ContextVar("log_fields", default=None)


def milliseconds_since(started: float) -> int:
    """Measure the milliseconds since a starting point.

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

    Yields:
        None, while the field is bound.
    """
    with _bind_fields({"session_id": session_id}):
        yield


@contextmanager
def bind_turn(turn_id: str, agent_name: str) -> Iterator[None]:
    """Bind the log fields of a Turn within a block.

    Args:
        turn_id: The id of the Turn.
        agent_name: The name of the Agent that runs the Turn.

    Yields:
        None, while the fields are bound.
    """
    with _bind_fields({"turn_id": turn_id, "agent_name": agent_name}):
        yield


@contextmanager
def _bind_fields(fields: dict[str, str]) -> Iterator[None]:
    token = _log_fields.set({**get_log_fields(), **fields})
    try:
        yield
    finally:
        _log_fields.reset(token)


def get_log_fields() -> dict[str, str]:
    """Get the log fields bound now.

    Returns:
        The bound fields, any of `session_id`, `turn_id` and `agent_name`; empty if none is bound.
    """
    return dict(_log_fields.get() or {})
