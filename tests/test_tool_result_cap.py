"""A Tool's own limit on the characters of its result, and `cap_text`, which applies it."""

import pytest
from pydantic import ValidationError

from buckwheat.exceptions import ToolFailedError
from buckwheat.tools.base import cap_text
from fakes import python_tool


async def test_a_result_over_the_limit_is_cut() -> None:
    tool = python_tool("repeat", max_result_chars=6)

    result = await tool.call({"text": "ab", "times": 10})

    assert result.startswith("ababab\n[truncated: showing 6 of 20 characters")


async def test_a_result_at_the_limit_is_unchanged() -> None:
    tool = python_tool("repeat", max_result_chars=6)

    assert await tool.call({"text": "ab", "times": 3}) == "ababab"


async def test_a_tool_without_a_limit_returns_any_size() -> None:
    result = await python_tool("repeat").call({"text": "ab", "times": 10_000})

    assert len(result) == 20_000


async def test_a_result_that_is_not_text_is_cut_after_it_is_turned_into_text() -> None:
    tool = python_tool("as_dict", max_result_chars=3)

    result = await tool.call({})

    assert result.startswith('{"s')
    assert "[truncated: showing 3 of " in result


async def test_a_failure_is_not_cut() -> None:
    tool = python_tool("add", max_result_chars=3)

    with pytest.raises(ToolFailedError, match="invalid arguments"):
        await tool.call({"a": "x"})


@pytest.mark.parametrize("limit", [0, -1, 2.0, True], ids=str)
def test_a_limit_that_is_not_a_positive_whole_number_is_rejected(limit: object) -> None:
    with pytest.raises(ValidationError, match="max_result_chars"):
        python_tool("add", max_result_chars=limit)


def test_a_limit_of_one_character_is_accepted() -> None:
    assert python_tool("add", max_result_chars=1).max_result_chars == 1


def cut(kept: str, limit: int, total: int) -> str:
    return f"{kept}\n[truncated: showing {limit} of {total} characters]"


@pytest.mark.parametrize(
    ("text", "limit", "expected"),
    [
        ("", 1, ""),
        ("a", 1, "a"),
        ("abcde", 5, "abcde"),
        ("abcdef", 5, cut("abcde", 5, 6)),
        ("abcdefghij", 4, cut("abcd", 4, 10)),
        ("😀😀😀", 2, cut("😀😀", 2, 3)),
        ("日本語です", 3, cut("日本語", 3, 5)),
        ("e\u0301e\u0301", 3, cut("e\u0301e", 3, 4)),
        ("line1\nline2\nline3", 8, cut("line1\nli", 8, 17)),
    ],
)
def test_the_cap_counts_characters_and_keeps_the_beginning(
    text: str, limit: int, expected: str
) -> None:
    assert cap_text(text, limit) == expected
