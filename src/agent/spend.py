"""What one answering model consumed and what it cost."""

from typing import Self

from agent.cost import Cost
from agent.strict import StrictModel
from agent.usage import Usage


class Spend(StrictModel):
    """The tokens one answering model consumed and what they cost.

    Attributes:
        usage: Tokens consumed.
        cost: What those tokens cost.
    """

    usage: Usage
    cost: Cost

    def __add__(self, other: Self) -> Self:
        """Add two Spends together.

        Args:
            other: The Spend to add.

        Returns:
            A new Spend with the summed usage and cost.
        """
        return type(self)(usage=self.usage + other.usage, cost=self.cost + other.cost)
