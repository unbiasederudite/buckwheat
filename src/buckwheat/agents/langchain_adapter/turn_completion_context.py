"""The TurnCompletionContext, and the functions that bind and get it."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

from buckwheat.exceptions import AgentFailedError
from buckwheat.model import CompletionRunner


@dataclass(frozen=True)
class TurnCompletionContext:
    """What a completion takes from the Turn it is made in."""

    completion_runner: CompletionRunner
    """What calls a Model and records each call."""

    instructions: str
    """The instructions added to every call."""


_turn_completion_context: ContextVar[TurnCompletionContext] = ContextVar("turn_completion_context")


@contextmanager
def bind_turn_completion_context(context: TurnCompletionContext) -> Iterator[None]:
    """Bind the context to the chat models called within the block.

    Args:
        context: What a completion takes from the Turn.

    Yields:
        None, while the context is bound.
    """
    token = _turn_completion_context.set(context)
    try:
        yield
    finally:
        _turn_completion_context.reset(token)


def get_turn_completion_context() -> TurnCompletionContext:
    """Get the context of the Turn that is running.

    Returns:
        The context of the graph run in progress.

    Raises:
        AgentFailedError: If no graph run of a Turn is in progress in this context, for example
            in a thread that the graph's code started itself.
    """
    context = _turn_completion_context.get(None)
    if context is None:
        msg = "Cannot call chat model: no Turn is running"
        raise AgentFailedError(msg)
    return context
