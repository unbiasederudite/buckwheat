"""A Turn: one user message and the response it produces."""

from agent.cost import Cost
from agent.messages import Message
from agent.strict import StrictModel
from agent.usage import Usage


class Turn(StrictModel):
    """One user message and the response it produces.

    Attributes:
        model_name: Name of the Model used.
        user_message: The user's Message.
        response_messages: The Messages produced in response.
        usage: Tokens consumed by the Turn.
        cost: Estimated cost of those tokens.
        error_message: What went wrong, if the Turn failed.
    """

    model_name: str
    user_message: Message
    response_messages: list[Message]
    usage: Usage
    cost: Cost
    error_message: str | None = None
