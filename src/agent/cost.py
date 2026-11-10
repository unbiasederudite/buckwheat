"""What consumed tokens cost."""

from typing import Self

from pydantic import Field

from agent.strict import StrictModel


class Cost(StrictModel):
    """Cost in US dollars, as calculated by LiteLLM.

    Attributes:
        usd: The amount; None when unknown.
    """

    usd: float | None = Field(default=0.0, ge=0)

    def __add__(self, other: Self) -> Self:
        """Add two Costs together.

        Args:
            other: The Cost to add.

        Returns:
            A new Cost with the summed amount; unknown if either is.
        """
        if self.usd is None or other.usd is None:
            return type(self)(usd=None)
        return type(self)(usd=self.usd + other.usd)
