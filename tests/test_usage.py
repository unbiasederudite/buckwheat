import pytest
from pydantic import ValidationError

from agent.usage import Usage


def test_usages_add_their_tokens() -> None:
    first = Usage(input_tokens=1, output_tokens=2)
    second = Usage(input_tokens=3, output_tokens=4)

    assert first + second == Usage(input_tokens=4, output_tokens=6)


def test_cache_read_input_tokens_are_added_like_the_other_tokens() -> None:
    first = Usage(input_tokens=10, cache_read_input_tokens=4)
    second = Usage(input_tokens=5, cache_read_input_tokens=1)

    total = first + second

    assert (total.input_tokens, total.cache_read_input_tokens) == (15, 5)


def test_no_input_tokens_are_cached_by_default() -> None:
    assert Usage(input_tokens=10).cache_read_input_tokens == 0


@pytest.mark.parametrize("cached", [-1, 11])
def test_cache_read_input_tokens_must_be_between_zero_and_the_input_tokens(cached: int) -> None:
    with pytest.raises(ValidationError, match="cache_read_input_tokens"):
        Usage(input_tokens=10, cache_read_input_tokens=cached)


@pytest.mark.parametrize(
    "field",
    ["input_tokens", "output_tokens", "cache_read_input_tokens", "cache_write_input_tokens"],
)
def test_no_token_count_can_be_negative(field: str) -> None:
    with pytest.raises(ValidationError, match=field):
        Usage(**{field: -1})


def test_read_and_write_cache_tokens_together_cannot_exceed_the_input_tokens() -> None:
    with pytest.raises(ValidationError, match="together exceed"):
        Usage(input_tokens=10, cache_read_input_tokens=6, cache_write_input_tokens=6)

    assert Usage(input_tokens=10, cache_read_input_tokens=6, cache_write_input_tokens=4)
