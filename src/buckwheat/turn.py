"""The Turn."""

from pydantic import Field

from buckwheat.cost import Cost
from buckwheat.messages import Message
from buckwheat.spend import Spend
from buckwheat.strict import StrictModel
from buckwheat.usage import Usage


class Turn(StrictModel):
    """One user message and the response to it."""

    turn_id: str | None = None
    """The id of the Turn; None if it was never run."""

    requested_model_id: str
    """The id of the requested model."""

    offered_tool_names: list[str] = Field(default_factory=list)
    """The names of the offered Tools."""

    user_message: Message
    """The user's Message."""

    response_messages: list[Message] = Field(default_factory=list)
    """The response Messages; empty if the Turn failed."""

    spend: dict[str, Spend] = Field(default_factory=dict)
    """The tokens and cost, by the id of the model that answered."""

    error_message: str | None = None
    """The error message; None if the Turn completed."""

    @property
    def usage(self) -> Usage:
        """The total tokens of all models."""
        return sum((spend.usage for spend in self.spend.values()), Usage())

    @property
    def cost(self) -> Cost:
        """The total cost of all models."""
        return sum((spend.cost for spend in self.spend.values()), Cost())


def completed_messages(turns: list[Turn]) -> list[Message]:
    """Collect the Messages of the completed Turns.

    Args:
        turns: The Turns, oldest first.

    Returns:
        The Messages, oldest first.
    """
    return [
        message
        for turn in turns
        if turn.error_message is None
        for message in (turn.user_message, *turn.response_messages)
    ]
