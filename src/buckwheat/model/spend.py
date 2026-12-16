"""The Spend, the tokens and cost of model calls."""

from typing import Self

from pydantic import Field

from buckwheat.strict import StrictModel


class Spend(StrictModel):
    """The tokens and cost of model calls."""

    input_tokens: int = Field(default=0, ge=0, strict=True)
    """The number of input tokens, with the cache tokens; 0 if omitted."""

    output_tokens: int = Field(default=0, ge=0, strict=True)
    """The number of output tokens, without the reasoning tokens; 0 if omitted."""

    reasoning_tokens: int = Field(default=0, ge=0, strict=True)
    """The number of tokens the model used to reason before its output; 0 if omitted."""

    cache_read_tokens: int = Field(default=0, ge=0, strict=True)
    """The number of the `input_tokens` read from the provider's prompt cache; 0 if omitted."""

    cache_write_tokens: int = Field(default=0, ge=0, strict=True)
    """The number of the `input_tokens` written to the provider's prompt cache; 0 if omitted."""

    cost_usd: float | None = Field(default=0.0, ge=0, strict=True, allow_inf_nan=False)
    """The price in US dollars; None if unknown, 0.0 if omitted."""

    def __add__(self, other: Self) -> Self:
        """Add two Spends.

        Args:
            other: The Spend to add.

        Returns:
            The sum; its cost is unknown if either cost is.
        """
        cost_usd = (
            None
            if self.cost_usd is None or other.cost_usd is None
            else self.cost_usd + other.cost_usd
        )
        return type(self)(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            reasoning_tokens=self.reasoning_tokens + other.reasoning_tokens,
            cache_read_tokens=self.cache_read_tokens + other.cache_read_tokens,
            cache_write_tokens=self.cache_write_tokens + other.cache_write_tokens,
            cost_usd=cost_usd,
        )
