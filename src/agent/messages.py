"""Framework-neutral Messages that make up a Session's history."""

from typing import Annotated, Any, Literal, Self

from pydantic import Field, model_validator

from agent.strict import StrictModel


class TextPart(StrictModel):
    """A piece of plain text inside a Message.

    Attributes:
        type: The kind of part.
        text: The text.
    """

    type: Literal["text"] = "text"
    text: str


class ToolCallPart(StrictModel):
    """A request, made by the model, to run a Tool.

    Attributes:
        type: The kind of part.
        tool_call_id: Identifier that pairs the call with its result.
        tool_name: Name of the configured Tool to run.
        arguments: The arguments to run it with.
    """

    type: Literal["tool_call"] = "tool_call"
    tool_call_id: str
    tool_name: str
    arguments: dict[str, Any]


class ToolResultPart(StrictModel):
    """The outcome of a tool call.

    Attributes:
        type: The kind of part.
        tool_call_id: Identifier of the call it answers.
        text: The text the Tool returned, or the error text.
        is_error: Whether the call failed.
    """

    type: Literal["tool_result"] = "tool_result"
    tool_call_id: str
    text: str
    is_error: bool = False


Part = Annotated[TextPart | ToolCallPart | ToolResultPart, Field(discriminator="type")]


class Message(StrictModel):
    """A framework-neutral entry in a Session's history.

    Attributes:
        role: Who produced the Message.
        parts: The content of the Message.
    """

    role: Literal["user", "assistant", "tool"]
    parts: list[Part]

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
        """The text of all the text parts, joined."""
        return "".join(part.text for part in self.parts if part.type == "text")
