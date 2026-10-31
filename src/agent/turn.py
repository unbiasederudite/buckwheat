"""A Turn: one user message and the response it produces."""

from pydantic import BaseModel, ConfigDict

from agent.messages import Message
from agent.usage import Usage


class Turn(BaseModel):
    """One user message and the response it produces.

    Attributes:
        agent_name: Name of the Agent that ran the Turn.
        model_name: Name of the Model used.
        user_message: The user's Message.
        response_messages: The Messages produced in response.
        usage: Tokens consumed by the Turn.
        error_message: What went wrong if the Turn failed; None if it completed.
    """

    model_config = ConfigDict(frozen=True)

    agent_name: str
    model_name: str
    user_message: Message
    response_messages: list[Message]
    usage: Usage
    error_message: str | None = None
