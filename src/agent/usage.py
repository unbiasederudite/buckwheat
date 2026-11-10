"""Tokens consumed by model calls."""

from typing import Self

from pydantic import Field

from agent.strict import StrictModel


class Usage(StrictModel):
    """Tokens consumed.

    Attributes:
        input_tokens: Tokens sent to the Model.
        output_tokens: Tokens the Model produced.
    """

    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)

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
        )
