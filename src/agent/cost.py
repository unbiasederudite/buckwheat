"""What consumed tokens cost."""

from typing import Self

from pydantic import BaseModel, ConfigDict


class Cost(BaseModel):
    """Estimated cost in US dollars.

    Attributes:
        input_usd: Cost of the input tokens; None when unknown.
        output_usd: Cost of the output tokens; None when unknown.
    """

    model_config = ConfigDict(frozen=True)

    input_usd: float | None = 0.0
    output_usd: float | None = 0.0

    def __add__(self, other: Self) -> Self:
        """Add two Costs together.

        Args:
            other: The Cost to add.

        Returns:
            A new Cost with the summed amounts; a side is unknown if either is.
        """
        return type(self)(
            input_usd=_add(self.input_usd, other.input_usd),
            output_usd=_add(self.output_usd, other.output_usd),
        )


def _add(first: float | None, second: float | None) -> float | None:
    return None if first is None or second is None else first + second
