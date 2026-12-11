"""A Tool has a name: given, or for a `python` Tool taken from its function."""

import functools

import pytest
from pydantic import ValidationError

import tool_samples
from buckwheat.tools.base import Tool
from buckwheat.tools.python import PythonTool
from fakes import TimeoutRaisingTool


def test_a_python_tool_is_named_after_its_function_if_no_name_is_given() -> None:
    tool = PythonTool(function="tool_samples:add")

    assert tool.name == "add"


def test_a_given_name_wins_over_the_name_of_the_function() -> None:
    tool = Tool.registry.build({"type": "python", "function": "tool_samples:add", "name": "plus"})

    assert tool.name == "plus"


def test_a_tool_that_is_not_a_python_tool_must_be_named() -> None:
    with pytest.raises(ValidationError, match="name"):
        TimeoutRaisingTool()  # type: ignore[call-arg]


def test_a_tool_name_cannot_be_blank() -> None:
    with pytest.raises(ValidationError, match="name"):
        TimeoutRaisingTool(name="")


def test_a_function_without_a_name_needs_a_given_name() -> None:
    nameless = functools.partial(tool_samples.add, a=1)

    with pytest.raises(ValidationError, match="name"):
        PythonTool(function=nameless)
    assert PythonTool(function=nameless, name="add_one").name == "add_one"
