"""The CompletionRequest, what a Model is asked in one call."""

from collections.abc import Mapping
from dataclasses import dataclass, field

from buckwheat.message import Message
from buckwheat.model.model import Model
from buckwheat.model.tool_definition import ToolDefinition


@dataclass(frozen=True)
class CompletionRequest:
    """What a Model is asked in one call."""

    model: Model
    """The Model to call."""

    instructions: str
    """What the Model is told to do."""

    messages: list[Message]
    """The Messages to reply to, oldest first."""

    tools: Mapping[str, ToolDefinition] = field(default_factory=dict)
    """The tools that may be called, by name; none if omitted."""
