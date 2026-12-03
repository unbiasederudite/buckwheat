"""The Usage of model calls."""

from typing import Self

from pydantic import Field

from buckwheat.strict import StrictModel


class Usage(StrictModel):
    """The input and output tokens consumed by model calls."""

    input_tokens: int = Field(default=0, ge=0, strict=True)
    """The number of input tokens."""

    output_tokens: int = Field(default=0, ge=0, strict=True)
    """The number of output tokens."""

    def __add__(self, other: Self) -> Self:
        """Add two Usages.

        Args:
            other: The Usage to add.

        Returns:
            The sum.
        """
        return type(self)(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
        )
