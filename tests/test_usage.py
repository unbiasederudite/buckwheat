"""Tests of Usage sums and validation."""

import pytest
from pydantic import ValidationError

from buckwheat.usage import Usage


def test_usages_add_their_input_and_output_tokens() -> None:
    first = Usage(input_tokens=100, output_tokens=7)
    second = Usage(input_tokens=50, output_tokens=3)

    assert first + second == Usage(input_tokens=150, output_tokens=10)


def test_the_default_usage_is_zero_and_changes_nothing_when_added() -> None:
    usage = Usage(input_tokens=5, output_tokens=2)

    assert Usage() == Usage(input_tokens=0, output_tokens=0)
    assert Usage() + usage == usage
    assert usage + Usage() == usage


@pytest.mark.parametrize("field", ["input_tokens", "output_tokens"])
def test_no_token_count_can_be_negative(field: str) -> None:
    with pytest.raises(ValidationError, match=field):
        Usage(**{field: -1})


@pytest.mark.parametrize("field", ["cache_read_input_tokens", "cache_write_input_tokens"])
def test_cache_counts_are_not_part_of_usage(field: str) -> None:
    with pytest.raises(ValidationError, match=field):
        Usage(input_tokens=10, **{field: 1})
