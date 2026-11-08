"""Framework-neutral Messages that make up a Session's history."""

from typing import Literal

from agent.strict import StrictModel


class TextPart(StrictModel):
    """A piece of plain text inside a Message.

    Attributes:
        text: The text.
    """

    text: str


class Message(StrictModel):
    """A framework-neutral entry in a Session's history.

    Attributes:
        role: Who produced the Message.
        parts: The content of the Message.
    """

    role: Literal["user", "assistant"]
    parts: list[TextPart]

    @property
    def text(self) -> str:
        """The text of all the parts, joined."""
        return "".join(part.text for part in self.parts)
