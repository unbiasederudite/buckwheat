"""A Tool has a name: given, or for a `PythonTool` taken from its function."""

import pytest
from pydantic import ValidationError

import tool_samples
from buckwheat.tools.python import PythonTool
from fakes import TimeoutRaisingTool


def test_a_python_tool_is_named_after_its_function_if_no_name_is_given() -> None:
    tool = PythonTool(function=tool_samples.add)

    assert tool.name == "add"


def test_a_given_name_wins_over_the_name_of_the_function() -> None:
    tool = PythonTool(function=tool_samples.add, name="plus")

    assert tool.name == "plus"


def test_a_tool_that_is_not_a_python_tool_must_be_named() -> None:
    with pytest.raises(ValidationError, match=r"name\n\s+Field required"):
        TimeoutRaisingTool()  # type: ignore[call-arg]


def test_a_tool_name_cannot_be_blank() -> None:
    with pytest.raises(ValidationError, match=r"name\n\s+String should have at least 1 character"):
        TimeoutRaisingTool(name="")


@pytest.mark.parametrize("name", ["a", "get_weather-2", "x" * 64])
def test_a_tool_name_that_providers_accept_is_allowed(name: str) -> None:
    assert PythonTool(function=tool_samples.add, name=name).name == name


@pytest.mark.parametrize("name", ["my tool", "files.read", "café", "x" * 65, "add\n"])
def test_a_tool_name_that_providers_refuse_is_rejected_at_creation(name: str) -> None:
    with pytest.raises(ValidationError, match=r"name\n\s+String should match pattern"):
        PythonTool(function=tool_samples.add, name=name)


def test_every_tool_is_held_to_the_name_pattern() -> None:
    with pytest.raises(ValidationError, match=r"name\n\s+String should match pattern"):
        TimeoutRaisingTool(name="my tool")
