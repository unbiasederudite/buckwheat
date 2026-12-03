"""The Spend of model calls."""

from typing import Self

from buckwheat.cost import Cost
from buckwheat.strict import StrictModel
from buckwheat.usage import Usage


class Spend(StrictModel):
    """The Usage and Cost of one answering model."""

    usage: Usage
    """The tokens consumed."""

    cost: Cost
    """The cost of the tokens."""

    def __add__(self, other: Self) -> Self:
        """Add two Spends.

        Args:
            other: The Spend to add.

        Returns:
            The sum.
        """
        return type(self)(usage=self.usage + other.usage, cost=self.cost + other.cost)
