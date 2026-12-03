"""A Tool's own limit on the characters of its result."""

import pytest
from pydantic import ValidationError

from buckwheat.exceptions import ToolFailedError
from buckwheat.tools.base import cap_text
from fakes import python_tool


def test_a_text_within_the_limit_is_unchanged() -> None:
    assert cap_text("abcde", 5) == "abcde"


def test_a_longer_text_keeps_its_beginning_and_says_how_much_was_cut() -> None:
    assert cap_text("abcdefghij", 4) == ("abcd\n[truncated: showing 4 of 10 characters]")


def test_a_tool_has_no_limit_unless_it_is_given_one() -> None:
    assert python_tool("repeat").max_result_chars is None


async def test_a_result_over_the_limit_is_cut() -> None:
    tool = python_tool("repeat", max_result_chars=6)

    result = await tool.call("tool", {"text": "ab", "times": 10})

    assert result.startswith("ababab\n[truncated: showing 6 of 20 characters")


async def test_a_result_at_the_limit_is_unchanged() -> None:
    tool = python_tool("repeat", max_result_chars=6)

    assert await tool.call("tool", {"text": "ab", "times": 3}) == "ababab"


async def test_a_tool_without_a_limit_returns_any_size() -> None:
    result = await python_tool("repeat").call("tool", {"text": "ab", "times": 10_000})

    assert len(result) == 20_000


async def test_a_result_that_is_not_text_is_cut_after_it_is_turned_into_text() -> None:
    tool = python_tool("as_dict", max_result_chars=3)

    result = await tool.call("tool", {})

    assert result.startswith('{"s')
    assert "[truncated: showing 3 of " in result


async def test_a_failure_is_not_cut() -> None:
    tool = python_tool("add", max_result_chars=3)

    with pytest.raises(ToolFailedError, match="invalid arguments"):
        await tool.call("tool", {"a": "x"})


def test_a_limit_below_one_is_rejected() -> None:
    with pytest.raises(ValidationError):
        python_tool("add", max_result_chars=0)
