"""The helpers that make the spans of the package, and bind and get the id of a tool call."""

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from importlib.metadata import version

from opentelemetry import trace
from opentelemetry.trace import Span, SpanKind, StatusCode
from opentelemetry.util.types import AttributeValue

from buckwheat.logs import get_log_fields

_tracer = trace.get_tracer("buckwheat", version("buckwheat"))

_tool_call_id: ContextVar[str | None] = ContextVar("tool_call_id", default=None)


@contextmanager
def bind_tool_call_id(tool_call_id: str | None) -> Iterator[None]:
    """Bind the id of a tool call within a block.

    Args:
        tool_call_id: The id; None if there is none.

    Yields:
        None, while the id is bound.
    """
    token = _tool_call_id.set(tool_call_id)
    try:
        yield
    finally:
        _tool_call_id.reset(token)


def get_tool_call_id() -> str | None:
    """Get the id of the tool call bound now.

    Returns:
        The id; None if none is bound.
    """
    return _tool_call_id.get()


@contextmanager
def start_as_current_span(
    name: str,
    attributes: Mapping[str, AttributeValue],
    kind: SpanKind = SpanKind.INTERNAL,
) -> Iterator[Span]:
    """Start a span that is current within a block and ends with it.

    Args:
        name: The name of the span.
        attributes: The attributes at the start; the Session's id is added if one is bound.
        kind: The kind of the span; `SpanKind.INTERNAL` if omitted.

    Yields:
        The span.
    """
    session_id = get_log_fields().get("session_id")
    if session_id is not None:
        attributes = {**attributes, "gen_ai.conversation.id": session_id}
    # Not the exception itself: its message and traceback can hold chat text.
    with _tracer.start_as_current_span(
        name,
        kind=kind,
        attributes=attributes,
        record_exception=False,
        set_status_on_exception=False,
    ) as span:
        try:
            yield span
        except BaseException as error:
            set_span_error(span, error)
            raise


def set_span_error(span: Span, error: BaseException) -> None:
    """Set a span to failed with the class of the error.

    Args:
        span: The span.
        error: The error that ended the operation, also a cancellation.
    """
    error_class = type(error)
    module = "" if error_class.__module__ == "builtins" else f"{error_class.__module__}."
    span.set_attribute("error.type", f"{module}{error_class.__qualname__}")
    span.set_status(StatusCode.ERROR)
