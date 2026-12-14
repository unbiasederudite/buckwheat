"""The framework-neutral Messages and their parts."""

from typing import Annotated, Any, Literal, Self
from uuid import uuid4

from pydantic import Field, model_validator

from buckwheat.strict import StrictModel


class TextPart(StrictModel):
    """Plain text in a Message."""

    type: Literal["text"] = "text"
    """The type of the part."""

    text: str
    """The text."""


class ToolCallPart(StrictModel):
    """A model's request to call a Tool."""

    type: Literal["tool_call"] = "tool_call"
    """The type of the part."""

    tool_call_id: str
    """The id of the tool call."""

    tool_name: str
    """The name of the Tool."""

    arguments: dict[str, Any]
    """The arguments of the tool call, by name."""


class ToolResultPart(StrictModel):
    """The result of a Tool call."""

    type: Literal["tool_result"] = "tool_result"
    """The type of the part."""

    tool_call_id: str
    """The id of the tool call."""

    text: str
    """The result, or the error message."""

    is_error: bool = Field(default=False, strict=True)
    """Whether the tool call failed."""


MessagePart = Annotated[TextPart | ToolCallPart | ToolResultPart, Field(discriminator="type")]
"""A part of a Message: text, a tool call or a tool result."""


class Message(StrictModel):
    """A framework-neutral entry in a Session's Conversation."""

    id: str = Field(default_factory=lambda: uuid4().hex)
    """The id of the Message."""

    role: Literal["user", "assistant", "tool"]
    """The role of the Message's author."""

    parts: list[MessagePart]
    """The parts that make up the Message."""

    @model_validator(mode="after")
    def _parts_fit_the_role(self) -> Self:
        for part in self.parts:
            if part.type == "tool_call" and self.role != "assistant":
                msg = "Invalid 'parts': a tool_call part is only allowed in an assistant message"
                raise ValueError(msg)
            if part.type == "tool_result" and self.role != "tool":
                msg = "Invalid 'parts': a tool_result part is only allowed in a tool message"
                raise ValueError(msg)
            if self.role == "tool" and part.type != "tool_result":
                msg = "Invalid 'parts': a tool message holds only tool_result parts"
                raise ValueError(msg)
        return self

    @property
    def text(self) -> str:
        """The joined text of all text parts."""
        return "".join(part.text for part in self.parts if part.type == "text")
