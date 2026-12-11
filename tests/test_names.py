"""Tests of finding a name that is used twice."""

from dataclasses import dataclass

import pytest

from buckwheat.names import find_repeated_name


@dataclass
class Thing:
    name: str


def things(*names: str) -> list[Thing]:
    return [Thing(name) for name in names]


@pytest.mark.parametrize("names", [(), ("a",), ("a", "b", "c")])
def test_things_with_different_names_have_no_repeated_name(names: tuple[str, ...]) -> None:
    assert find_repeated_name(things(*names)) is None


def test_the_first_name_that_is_used_twice_is_found() -> None:
    assert find_repeated_name(things("a", "b", "c", "b", "a")) == "a"
