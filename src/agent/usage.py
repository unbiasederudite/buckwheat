"""Tokens consumed by model calls."""

from typing import Self

from pydantic import BaseModel, ConfigDict


class Usage(BaseModel):
    """Tokens consumed.

    Attributes:
        input_tokens: Tokens sent to the Model.
        output_tokens: Tokens the Model produced.
    """

    model_config = ConfigDict(frozen=True)

    input_tokens: int = 0
    output_tokens: int = 0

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
