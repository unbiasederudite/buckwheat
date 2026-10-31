"""A Turn: one user message and the response it produces."""

from pydantic import BaseModel, ConfigDict

from agent.messages import Message
from agent.usage import Usage


class Turn(BaseModel):
    """One user message and the response it produces.

    Attributes:
        agent: Name of the Agent that ran the Turn.
        model: Name of the Model used.
        user: The user's Message.
        response: The Messages produced in response.
        usage: Tokens consumed by the Turn.
        error: What went wrong if the Turn failed; None if it completed.
    """

    model_config = ConfigDict(frozen=True)

    agent: str
    model: str
    user: Message
    response: list[Message]
    usage: Usage
    error: str | None = None
