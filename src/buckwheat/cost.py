"""The Cost of model calls."""

from typing import Self

from pydantic import Field

from buckwheat.strict import StrictModel


class Cost(StrictModel):
    """The estimated price of model calls in US dollars."""

    usd: float | None = Field(default=0.0, ge=0, strict=True, allow_inf_nan=False)
    """The amount in US dollars; None if unknown."""

    def __add__(self, other: Self) -> Self:
        """Add two Costs.

        Args:
            other: The Cost to add.

        Returns:
            The sum; unknown if either Cost is.
        """
        if self.usd is None or other.usd is None:
            return type(self)(usd=None)
        return type(self)(usd=self.usd + other.usd)
