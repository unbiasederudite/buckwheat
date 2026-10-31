"""A Turn: one user message and the response it produces."""

from pydantic import BaseModel

from agent.messages import Message


class Turn(BaseModel):
    """One user message and the response it produces.

    Attributes:
        user: The user's Message.
        response: The Messages produced in response.
    """

    user: Message
    response: list[Message]
