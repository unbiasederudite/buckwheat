"""Functions used as Python tools by the tests."""

import asyncio
import dataclasses
import datetime
import functools
import threading
import time
from collections.abc import AsyncIterator, Callable, Iterator
from typing import Annotated, Any

from pydantic import AfterValidator, BaseModel, Field

from buckwheat.exceptions import ToolFailedError


def add(a: int, b: int) -> int:
    """Add two numbers.

    The second paragraph is not part of the description.
    """
    return a + b


def wrapped_summary(a: int) -> int:
    """Return the number it is given, with a summary that is long enough to wrap
    onto a second line.

    The second paragraph is not part of the description.
    """  # noqa: D205 -- the wrapped summary is what is tested
    return a


async def add_async(a: int, b: int) -> int:
    """Add two numbers without blocking."""
    return a + b


def greet(name: str, greeting: str = "Hello") -> str:
    """Greet someone."""
    return f"{greeting}, {name}"


def as_dict() -> dict[str, int]:
    """Return a dict."""
    return {"sum": 5}


def thread_name() -> str:
    """Return the name of the thread that runs the function."""
    return threading.current_thread().name


def fails() -> None:
    """Always fail."""
    msg = "boom"
    raise RuntimeError(msg)


def fails_on_purpose() -> None:
    """Fail with a message meant for the model."""
    msg = "document 42 not found"
    raise ToolFailedError(msg)


def leaks_secret() -> None:
    """Fail with a message that holds a secret."""
    msg = "password=hunter2"
    raise RuntimeError(msg)


def not_json() -> Any:
    """Return something that cannot be turned into JSON."""
    return object()


def no_hint(a) -> None:  # type: ignore[no-untyped-def]
    """A parameter without a type hint."""


def star_args(*numbers: int) -> int:
    """A function with variable arguments."""
    return sum(numbers)


class Result(BaseModel):
    number: int


def returns_model() -> Result:
    """Return a pydantic model."""
    return Result(number=1)


def returns_date() -> datetime.date:
    """Return a date."""
    return datetime.date(2026, 1, 2)


def returns_accents() -> dict[str, str]:
    """Return non-ASCII text."""
    return {"name": "\u00e9"}


def described(a: Annotated[int, Field(description="the first number")]) -> int:
    """Take a described number."""
    return a


def _decorated(function: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(function)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        return function(*args, **kwargs)

    return wrapper


@_decorated
async def wrapped_async(a: int, b: int) -> int:
    """Add two numbers; a sync decorator hides that the function is async."""
    return a + b


def bad_hint(a: "Undefined") -> None:  # type: ignore[name-defined]  # noqa: F821
    """A hint that names something that does not exist."""


def private_name(_x: int) -> int:
    """A parameter name pydantic would silently drop."""
    return _x


def json_name(json: str) -> str:
    """A parameter name that shadows an attribute of the argument model."""
    return json


def callback_parameter(callback: Callable[[int], int]) -> int:
    """A parameter type that pydantic accepts but cannot describe in a JSON schema."""
    return callback(1)


class SomeClass:
    """A class, which is not a function."""

    def __init__(self, a: int) -> None:
        self.a = a


class CallableObject:
    def __call__(self, a: int) -> int:
        """A callable object."""
        return a


callable_object = CallableObject()
partial_function = functools.partial(add, 1)


def generator() -> Iterator[int]:
    """A generator."""
    yield 1


async def async_generator() -> AsyncIterator[int]:
    """An async generator."""
    yield 1


@dataclasses.dataclass
class Client:
    """A callable object whose repr shows its field."""

    token: str

    def __call__(self) -> str:
        """Call the client."""
        return "called"


@_decorated
def decorated_generator() -> Iterator[int]:
    """A generator behind a decorator."""
    yield 1


def self_name(self: str) -> str:
    """Take a parameter named like the object of a method."""
    return self


def no_docstring(a: int) -> int:
    return a


class Unsupported:
    """A class pydantic cannot build a schema for."""


def unsupported_type(a: Unsupported) -> None:
    """A parameter type pydantic cannot handle."""


NOT_CALLABLE = 42


def repeat(text: str, times: int) -> str:
    """Repeat a text."""
    return text * times


# Set when a sleeping tool starts, for a test that cancels it; such a test clears it first.
sleeping = threading.Event()


async def sleep_async(seconds: float) -> str:
    """Sleep without blocking, then say so."""
    sleeping.set()
    await asyncio.sleep(seconds)
    return "slept"


def sleep_sync(seconds: float) -> str:
    """Sleep, blocking its thread, then say so."""
    sleeping.set()
    time.sleep(seconds)
    return "slept"


def _crash(value: str) -> str:
    msg = f"the check crashed on {value}"
    raise RuntimeError(msg)


def picky(name: Annotated[str, AfterValidator(_crash)]) -> str:
    """Take a name whose check crashes."""
    return name
