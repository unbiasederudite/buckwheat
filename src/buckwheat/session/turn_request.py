"""The TurnRequest."""

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property

from buckwheat.agents.base import Agent
from buckwheat.exceptions import NotAllowedError
from buckwheat.message import Message, TextPart
from buckwheat.model import Model
from buckwheat.names import find_repeated_name
from buckwheat.tools.base import Tool


@dataclass(frozen=True)
class TurnRequest:
    """What a Turn is asked: the Agent, the user's message, and a Model and Tools."""

    agent: Agent
    """The Agent that runs the Turn."""

    prompt: str
    """The text of the user's message."""

    model: Model | None = None
    """The Model to use; the Agent's if omitted."""

    tools: Sequence[Tool] | None = None
    """The Tools to offer; the Agent's if omitted, none if empty."""

    def __post_init__(self) -> None:
        """Refuse a request that cannot be run.

        Raises:
            NotAllowedError: If the message is blank or a Tool is listed twice.
        """
        if not self.prompt.strip():
            msg = "Cannot send message: it is empty"
            raise NotAllowedError(msg)
        repeated_name = find_repeated_name(self.tools or [])
        if repeated_name is not None:
            msg = f"Tool {repeated_name!r} is listed twice"
            raise NotAllowedError(msg)

    @property
    def effective_model(self) -> Model:
        """The Model the Turn uses: the one given, or the Agent's."""
        return self.agent.model if self.model is None else self.model

    @property
    def effective_tools(self) -> dict[str, Tool]:
        """The Tools the Turn offers, by name: the ones given, or the Agent's."""
        tools = self.agent.tools if self.tools is None else self.tools
        return {tool.name: tool for tool in tools}

    # Cached, so that the Message keeps its id each time it is read.
    @cached_property
    def user_message(self) -> Message:
        """The user's Message."""
        return Message(role="user", parts=[TextPart(text=self.prompt)])
