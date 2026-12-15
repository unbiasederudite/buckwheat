"""Tests of `PythonTool`."""

import functools
import threading
from collections.abc import Callable
from typing import Any

import pytest
from pydantic import ValidationError
from pydantic_core import PydanticSerializationError

import tool_samples
from buckwheat.exceptions import ToolFailedError
from buckwheat.tools.base import Tool
from buckwheat.tools.python import PythonTool


@pytest.mark.parametrize(
    ("function", "arguments", "expected"),
    [
        (tool_samples.add, {"a": 2, "b": 3}, "5"),
        (tool_samples.add_async, {"a": 2, "b": 3}, "5"),
        (tool_samples.greet, {"name": "Ada"}, "Hello, Ada"),
        (tool_samples.as_dict, {}, '{"sum":5}'),
        (tool_samples.wrapped_async, {"a": 2, "b": 3}, "5"),
        (tool_samples.returns_model, {}, '{"number":1}'),
        (tool_samples.returns_date, {}, '"2026-01-02"'),
        (tool_samples.returns_accents, {}, '{"name":"\u00e9"}'),
    ],
)
async def test_a_tool_runs_its_function_and_returns_text(
    function: Callable[..., Any], arguments: dict[str, object], expected: str
) -> None:
    tool = PythonTool(function=function)

    assert await tool.call(arguments) == expected


@pytest.mark.parametrize(
    ("function", "description"),
    [(tool_samples.add, "Add two numbers."), (tool_samples.greet, "Greet someone.")],
)
def test_the_description_is_the_first_line_of_the_docstring(
    function: Callable[..., Any], description: str
) -> None:
    assert PythonTool(function=function).description == description


def test_a_summary_that_wraps_onto_a_second_line_is_not_cut() -> None:
    tool = PythonTool(function=tool_samples.wrapped_summary)

    assert tool.description == (
        "Return the number it is given, with a summary that is long enough to wrap "
        "onto a second line."
    )


def test_a_parameter_description_given_with_annotated_reaches_the_schema() -> None:
    tool = PythonTool(function=tool_samples.described)

    assert tool.input_schema["properties"]["a"]["description"] == "the first number"


def test_the_input_schema_comes_from_the_type_hints() -> None:
    tool = PythonTool(function=tool_samples.greet)

    schema = tool.input_schema

    assert schema["properties"]["name"]["type"] == "string"
    assert schema["properties"]["greeting"]["default"] == "Hello"
    assert schema["required"] == ["name"]
    assert schema["additionalProperties"] is False


@pytest.mark.parametrize(
    ("function", "arguments"),
    [
        (tool_samples.add, {"a": 1}),
        (tool_samples.add, {"a": 1, "b": "x"}),
        (tool_samples.add, {"a": 1, "b": 2, "c": 3}),
        (tool_samples.greet, {"name": 5}),
    ],
    ids=["missing", "wrong_type", "unknown", "number_for_text"],
)
async def test_invalid_arguments_are_rejected_before_the_function_runs(
    function: Callable[..., Any], arguments: dict[str, object]
) -> None:
    tool = PythonTool(function=function)

    with pytest.raises(ToolFailedError, match="invalid arguments"):
        await tool.call(arguments)


async def test_invalid_arguments_are_named_but_their_values_are_not_echoed() -> None:
    tool = PythonTool(function=tool_samples.add)

    with pytest.raises(ToolFailedError, match=r"\bb\b") as raised:
        await tool.call({"a": 1, "b": "sk-NOT-TO-BE-SHOWN"})

    assert "NOT-TO-BE-SHOWN" not in str(raised.value)


@pytest.mark.parametrize(
    ("function", "cause"),
    [
        (tool_samples.fails, RuntimeError),
        (tool_samples.not_json, PydanticSerializationError),
    ],
)
async def test_a_failing_function_or_unserializable_result_names_only_the_error_type(
    function: Callable[..., Any], cause: type[Exception]
) -> None:
    tool = PythonTool(function=function)

    with pytest.raises(ToolFailedError) as raised:
        await tool.call({})

    assert str(raised.value) == "Cannot run tool"
    assert isinstance(raised.value.__cause__, cause)


async def test_a_tool_error_raised_by_the_function_reaches_the_model_as_it_is() -> None:
    tool = PythonTool(function=tool_samples.fails_on_purpose)

    with pytest.raises(ToolFailedError) as raised:
        await tool.call({})

    assert str(raised.value) == "document 42 not found"
    assert raised.value.__cause__ is None


async def test_an_argument_check_that_crashes_is_a_tool_error_too() -> None:
    tool = PythonTool(function=tool_samples.picky)

    with pytest.raises(ToolFailedError) as raised:
        await tool.call({"name": "bob"})

    assert str(raised.value) == "Cannot run tool"
    assert isinstance(raised.value.__cause__, RuntimeError)


async def test_a_sync_function_runs_in_a_worker_thread_not_in_the_event_loop() -> None:
    tool = PythonTool(function=tool_samples.thread_name)

    assert await tool.call({}) != threading.current_thread().name


@pytest.mark.parametrize(
    ("function", "problem"),
    [
        (
            tool_samples.no_hint,
            r"Invalid 'function': parameter 'a' of 'tool_samples.no_hint' has no type hint",
        ),
        (
            tool_samples.star_args,
            r"Invalid 'function': parameter 'numbers' of 'tool_samples.star_args' "
            r"must be a named parameter",
        ),
        (
            tool_samples.unsupported_type,
            r"Invalid 'function': parameter types of .* not supported",
        ),
        (
            tool_samples.callback_parameter,
            r"Invalid 'function': .* has a parameter with no JSON schema",
        ),
        (
            tool_samples.bad_hint,
            r"Invalid 'function': cannot read the signature or type hints of "
            r"'tool_samples.bad_hint'",
        ),
        (max, r"Invalid 'function': cannot read the signature or type hints of 'builtins.max'"),
        (
            tool_samples.private_name,
            r"parameter '_x' of 'tool_samples.private_name' has a reserved name",
        ),
        (
            tool_samples.json_name,
            r"parameter 'json' of 'tool_samples.json_name' has a reserved name",
        ),
        (tool_samples.SomeClass, r"Invalid 'function': .* must be a function"),
        (tool_samples.callable_object, r"Invalid 'function': .* must be a function"),
        (tool_samples.partial_function, r"Invalid 'function': .* must be a function"),
        (tool_samples.decorated_generator, r"Invalid 'function': .* cannot be a generator"),
        (
            tool_samples.self_name,
            r"parameter 'self' of 'tool_samples.self_name' has a reserved name",
        ),
        (tool_samples.no_docstring, r"Invalid 'function': .* has no docstring"),
        (tool_samples.generator, r"Invalid 'function': .* cannot be a generator"),
        (tool_samples.async_generator, r"Invalid 'function': .* cannot be a generator"),
    ],
)
def test_a_function_that_cannot_be_a_tool_is_rejected_at_creation(
    function: Callable[..., Any], problem: str
) -> None:
    with pytest.raises(ValidationError, match=problem):
        PythonTool(function=function, name="x")  # a callable object has no name of its own


def test_a_callable_object_cannot_be_a_tool_without_a_name() -> None:
    with pytest.raises(ValidationError, match=r"name\n"):
        PythonTool(function=tool_samples.callable_object)


@pytest.mark.parametrize(
    ("function", "shown"),
    [
        (functools.partial(tool_samples.greet, greeting="sk-NOT-TO-BE-SHOWN"), "functools.partial"),
        (tool_samples.Client(token="sk-NOT-TO-BE-SHOWN"), "tool_samples.Client"),  # noqa: S106
    ],
    ids=["partial", "callable object"],
)
def test_a_rejected_function_without_a_name_is_shown_by_its_type_not_its_values(
    function: Callable[..., Any], shown: str
) -> None:
    with pytest.raises(ValidationError) as raised:
        PythonTool(function=function, name="x")

    assert f"Invalid 'function': '{shown}' must be a function" in str(raised.value)
    assert "NOT-TO-BE-SHOWN" not in str(raised.value)


def timed_tool(name: str, timeout: float | None) -> Tool:
    return PythonTool(function=getattr(tool_samples, name), timeout=timeout)


async def test_a_call_within_the_timeout_returns_its_result() -> None:
    assert await timed_tool("sleep_async", 30).call({"seconds": 0.01}) == "slept"


@pytest.mark.parametrize(
    ("name", "seconds"), [("sleep_async", 5), ("sleep_sync", 0.5)], ids=["async", "sync"]
)
async def test_a_call_over_the_timeout_fails_with_a_tool_error(name: str, seconds: float) -> None:
    # The async sleep is cancelled at once; the sync one cannot be, so it is kept short.
    tool = timed_tool(name, 0.05)

    with pytest.raises(
        ToolFailedError, match=r"Cannot run tool: timed out after 0\.05 seconds \('timeout'\)"
    ) as raised:
        await tool.call({"seconds": seconds})

    assert isinstance(raised.value.__cause__, TimeoutError)


async def test_a_tool_without_a_timeout_may_take_as_long_as_it_needs() -> None:
    assert await timed_tool("sleep_async", None).call({"seconds": 0.05}) == "slept"


@pytest.mark.parametrize("timeout", [0, -1.0, float("nan"), float("inf"), True], ids=str)
def test_a_timeout_that_is_not_a_positive_finite_number_is_rejected(timeout: object) -> None:
    with pytest.raises(ValidationError, match="timeout"):
        timed_tool("add", timeout)  # type: ignore[arg-type]


def test_a_tiny_positive_timeout_is_accepted() -> None:
    assert timed_tool("add", 1e-9).timeout == 1e-9


@pytest.mark.parametrize(
    "function", [3, None, tool_samples.NOT_CALLABLE, "add", [tool_samples.add]]
)
def test_a_function_that_is_not_callable_is_rejected(
    function: object,
) -> None:
    with pytest.raises(ValidationError, match="function"):
        PythonTool(function=function, name="x")  # type: ignore[arg-type]
