"""A Turn: one user message and the response it produces."""

from pydantic import Field

from agent.cost import Cost
from agent.messages import Message
from agent.spend import Spend
from agent.strict import StrictModel
from agent.usage import Usage


class Turn(StrictModel):
    """One user message and the response it produces.

    Attributes:
        turn_id: The id of the run, which its log events carry; `None` for a Turn that was never
            run, such as a summary made by a compaction.
        requested_model_id: LiteLLM id of the Model requested.
        offered_tool_names: Names of the Tools offered to the Agent.
        user_message: The user's Message.
        response_messages: The Messages produced in response; none if the Turn failed.
        spend: Tokens consumed and their cost, by the id of the model that answered.
        error_message: What went wrong, if the Turn failed.
    """

    turn_id: str | None
    requested_model_id: str
    offered_tool_names: list[str] = Field(default_factory=list)
    user_message: Message
    response_messages: list[Message]
    spend: dict[str, Spend]
    error_message: str | None = None

    @property
    def usage(self) -> Usage:
        """The tokens consumed by all the models, summed."""
        return sum((spend.usage for spend in self.spend.values()), Usage())

    @property
    def cost(self) -> Cost:
        """The cost of all the models, summed."""
        return sum((spend.cost for spend in self.spend.values()), Cost())


def completed_messages(turns: list[Turn]) -> list[Message]:
    """Collect the Messages of the Turns that did not fail.

    Args:
        turns: The Turns, oldest first.

    Returns:
        Their user and response Messages, in order.
    """
    return [
        message
        for turn in turns
        if turn.error_message is None
        for message in (turn.user_message, *turn.response_messages)
    ]
