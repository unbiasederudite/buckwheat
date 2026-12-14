"""Reading the reason of a failure that a library error wraps."""

import re
from collections.abc import Iterator
from contextlib import contextmanager

import pytest


def chain_text(error: BaseException) -> str:
    """The class and the text of an error and of every cause under it, as one text."""
    parts = []
    current: BaseException | None = error
    while current is not None:
        parts.append(f"{type(current).__name__}: {current}")
        current = current.__cause__
    return " <- ".join(parts)


@contextmanager
def raises_because(error_type: type[BaseException], pattern: str) -> Iterator[None]:
    """Expect an error, and a text of its chain, as the class and text of it and its causes."""
    with pytest.raises(error_type) as caught:
        yield
    assert re.search(pattern, chain_text(caught.value)), chain_text(caught.value)
