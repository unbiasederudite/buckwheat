"""Tokens consumed by model calls."""

from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Usage(BaseModel):
    """Tokens consumed.

    Attributes:
        input_tokens: Tokens sent to the Model.
        output_tokens: Tokens the Model produced.
        cache_read_input_tokens: The part of the input tokens that the provider served from its
            prompt cache.
        cache_write_input_tokens: The part of the input tokens that the provider wrote to its
            prompt cache.
    """

    model_config = ConfigDict(frozen=True)

    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    cache_read_input_tokens: int = Field(default=0, ge=0)
    cache_write_input_tokens: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _cache_tokens_are_part_of_the_input_tokens(self) -> Self:
        cache_tokens = self.cache_read_input_tokens + self.cache_write_input_tokens
        if cache_tokens > self.input_tokens:
            msg = (
                f"cache_read_input_tokens {self.cache_read_input_tokens} and "
                f"cache_write_input_tokens {self.cache_write_input_tokens} together exceed "
                f"input_tokens {self.input_tokens}"
            )
            raise ValueError(msg)
        return self

    def __add__(self, other: Self) -> Self:
        """Add two Usages together.

        Args:
            other: The Usage to add.

        Returns:
            A new Usage with the summed tokens.
        """
        return type(self)(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cache_read_input_tokens=self.cache_read_input_tokens + other.cache_read_input_tokens,
            cache_write_input_tokens=self.cache_write_input_tokens + other.cache_write_input_tokens,
        )
