"""Tests of the `python` Tool plugin."""

import threading

import pytest
from pydantic import ValidationError
from pydantic_core import PydanticSerializationError

import tool_samples
from buckwheat.exceptions import ConfigError, ToolFailedError
from buckwheat.tools.base import Tool
from buckwheat.tools.python import PythonTool


@pytest.mark.parametrize(
    ("function", "arguments", "expected"),
    [
        ("tool_samples:add", {"a": 2, "b": 3}, "5"),
        ("tool_samples:add_async", {"a": 2, "b": 3}, "5"),
        ("tool_samples:greet", {"name": "Ada"}, "Hello, Ada"),
        ("tool_samples:as_dict", {}, '{"sum":5}'),
        ("tool_samples:wrapped_async", {"a": 2, "b": 3}, "5"),
        ("tool_samples:returns_model", {}, '{"number":1}'),
        ("tool_samples:returns_date", {}, '"2026-01-02"'),
        ("tool_samples:returns_accents", {}, '{"name":"\u00e9"}'),
    ],
)
async def test_a_tool_built_from_an_entry_runs_its_function_and_returns_text(
    function: str, arguments: dict[str, object], expected: str
) -> None:
    tool = Tool.registry.build({"type": "python", "function": function})

    assert await tool.call(arguments) == expected


@pytest.mark.parametrize(
    ("function", "description"),
    [("tool_samples:add", "Add two numbers."), ("tool_samples:greet", "Greet someone.")],
)
def test_the_description_is_the_first_line_of_the_docstring(
    function: str, description: str
) -> None:
    assert Tool.registry.build({"type": "python", "function": function}).description == description


def test_a_summary_that_wraps_onto_a_second_line_is_not_cut() -> None:
    tool = Tool.registry.build({"type": "python", "function": "tool_samples:wrapped_summary"})

    assert tool.description == (
        "Return the number it is given, with a summary that is long enough to wrap "
        "onto a second line."
    )


def test_a_parameter_description_given_with_annotated_reaches_the_schema() -> None:
    tool = Tool.registry.build({"type": "python", "function": "tool_samples:described"})

    assert tool.input_schema["properties"]["a"]["description"] == "the first number"


def test_the_input_schema_comes_from_the_type_hints() -> None:
    tool = Tool.registry.build({"type": "python", "function": "tool_samples:greet"})

    schema = tool.input_schema

    assert schema["properties"]["name"]["type"] == "string"
    assert schema["properties"]["greeting"]["default"] == "Hello"
    assert schema["required"] == ["name"]
    assert schema["additionalProperties"] is False


@pytest.mark.parametrize(
    ("function", "arguments"),
    [
        ("tool_samples:add", {"a": 1}),
        ("tool_samples:add", {"a": 1, "b": "x"}),
        ("tool_samples:add", {"a": 1, "b": 2, "c": 3}),
        ("tool_samples:greet", {"name": 5}),
    ],
    ids=["missing", "wrong_type", "unknown", "number_for_text"],
)
async def test_invalid_arguments_are_rejected_before_the_function_runs(
    function: str, arguments: dict[str, object]
) -> None:
    tool = Tool.registry.build({"type": "python", "function": function})

    with pytest.raises(ToolFailedError, match="invalid arguments"):
        await tool.call(arguments)


async def test_invalid_arguments_are_named_but_their_values_are_not_echoed() -> None:
    tool = Tool.registry.build({"type": "python", "function": "tool_samples:add"})

    with pytest.raises(ToolFailedError, match=r"\bb\b") as raised:
        await tool.call({"a": 1, "b": "sk-NOT-TO-BE-SHOWN"})

    assert "NOT-TO-BE-SHOWN" not in str(raised.value)


@pytest.mark.parametrize(
    ("function", "cause"),
    [
        ("tool_samples:fails", RuntimeError),
        ("tool_samples:not_json", PydanticSerializationError),
    ],
)
async def test_a_failing_function_or_unserializable_result_names_only_the_error_type(
    function: str, cause: type[Exception]
) -> None:
    tool = Tool.registry.build({"type": "python", "function": function})

    with pytest.raises(ToolFailedError) as raised:
        await tool.call({})

    assert str(raised.value) == f"Cannot run tool (Caused by {cause.__name__})"
    assert isinstance(raised.value.__cause__, cause)


async def test_an_argument_check_that_crashes_is_a_tool_error_too() -> None:
    tool = Tool.registry.build({"type": "python", "function": "tool_samples:picky"})

    with pytest.raises(ToolFailedError) as raised:
        await tool.call({"name": "bob"})

    assert str(raised.value) == "Cannot run tool (Caused by RuntimeError)"


async def test_a_sync_function_runs_in_a_worker_thread_not_in_the_event_loop() -> None:
    tool = Tool.registry.build({"type": "python", "function": "tool_samples:thread_name"})

    assert await tool.call({}) != threading.current_thread().name


@pytest.mark.parametrize(
    ("function", "problem"),
    [
        ("tool_samples:nowhere", r"Cannot load 'tool_samples:nowhere'"),
        (
            "tool_samples:NOT_CALLABLE",
            r"Invalid 'function': 'tool_samples:NOT_CALLABLE' is not callable",
        ),
        ("tool_samples:no_hint", r"Invalid 'function': parameter 'a' has no type hint"),
        (
            "tool_samples:star_args",
            r"Invalid 'function': parameter 'numbers' must be a named parameter",
        ),
        (
            "tool_samples:unsupported_type",
            r"Invalid 'function': parameter types of .* not supported",
        ),
        (
            "tool_samples:callback_parameter",
            r"Invalid 'function': .* has a parameter with no JSON schema "
            r"\(Caused by .*Cannot generate a JsonSchema for core_schema\.CallableSchema",
        ),
        (
            "tool_samples:bad_hint",
            r"Invalid 'function': cannot read the signature or type hints of",
        ),
        ("builtins:max", r"Invalid 'function': cannot read the signature or type hints of"),
        ("tool_samples:private_name", r"parameter '_x' has a reserved name"),
        ("tool_samples:json_name", r"parameter 'json' has a reserved name"),
        ("tool_samples:SomeClass", r"Invalid 'function': .* must be a function"),
        ("tool_samples:callable_object", r"Invalid 'function': .* must be a function"),
        ("tool_samples:partial_function", r"Invalid 'function': .* must be a function"),
        ("tool_samples:no_docstring", r"Invalid 'function': .* has no docstring"),
    ],
)
def test_check_setup_rejects_a_function_that_cannot_be_a_tool(function: str, problem: str) -> None:
    tool = Tool.registry.build({"type": "python", "function": function})

    with pytest.raises(ConfigError, match=problem):
        tool.check_setup()


@pytest.mark.parametrize(
    "function", ["tool_samples:add", "tool_samples:add_async", "tool_samples:greet"]
)
def test_check_setup_accepts_a_function_with_type_hints(function: str) -> None:
    Tool.registry.build({"type": "python", "function": function}).check_setup()


def timed_tool(name: str, timeout: float | None) -> Tool:
    return Tool.registry.build(
        {"type": "python", "function": f"tool_samples:{name}", "timeout": timeout}
    )


async def test_a_call_within_the_timeout_returns_its_result() -> None:
    assert await timed_tool("sleep_async", 1).call({"seconds": 0.01}) == "slept"


@pytest.mark.parametrize("name", ["sleep_async", "sleep_sync"])
async def test_a_call_over_the_timeout_fails_with_a_tool_error(name: str) -> None:
    tool = timed_tool(name, 0.05)

    with pytest.raises(ToolFailedError, match=r"Cannot run tool: timed out after 0\.05 seconds"):
        await tool.call({"seconds": 0.3})


async def test_a_tool_without_a_timeout_may_take_as_long_as_it_needs() -> None:
    assert await timed_tool("sleep_async", None).call({"seconds": 0.1}) == "slept"


def test_a_timeout_of_zero_is_rejected() -> None:
    with pytest.raises(ValueError, match="greater than 0"):
        timed_tool("add", 0)


# --- the function is given directly or as `module:function` text ---


async def test_a_function_can_be_given_directly() -> None:
    tool = PythonTool(function=tool_samples.add)

    assert tool.name == "add"
    assert tool.description == "Add two numbers."
    assert await tool.call({"a": 2, "b": 3}) == "5"


def test_a_function_given_directly_is_checked_like_one_given_as_text() -> None:
    PythonTool(function=tool_samples.add).check_setup()
    with pytest.raises(ConfigError, match=r"Invalid 'function': .*no_docstring.* has no docstring"):
        PythonTool(function=tool_samples.no_docstring).check_setup()


@pytest.mark.parametrize("function", [3, None, ["tool_samples:add"]])
def test_a_function_that_is_neither_callable_nor_text_is_rejected(function: object) -> None:
    with pytest.raises(ValidationError, match="function"):
        PythonTool(function=function, name="x")  # type: ignore[arg-type]
