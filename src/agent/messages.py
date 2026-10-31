"""Framework-neutral Messages that make up a Session's history."""

from typing import Literal

from pydantic import BaseModel


class TextPart(BaseModel):
    """A piece of plain text inside a Message."""

    text: str


class Message(BaseModel):
    """A framework-neutral entry in a Session's history.

    Attributes:
        role: Who produced the Message.
        parts: The content of the Message.
    """

    role: Literal["user", "assistant"]
    parts: list[TextPart]
