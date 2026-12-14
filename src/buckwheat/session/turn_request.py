"""The TurnRequest, what a Turn is asked."""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Any

from buckwheat.agents.base import Agent
from buckwheat.message import Message, TextPart
from buckwheat.model import Model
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

    model_params: Mapping[str, Any] | None = None
    """Extra arguments for the model calls, over the Agent's and the Model's; none if omitted."""

    tools: Sequence[Tool] | None = None
    """The Tools to offer; the Agent's if omitted, none if empty."""

    def __post_init__(self) -> None:
        """Refuse a request that cannot be run.

        Raises:
            ValueError: If the prompt is blank or a Tool is listed twice.
        """
        if not self.prompt.strip():
            msg = "Invalid 'prompt': it is blank"
            raise ValueError(msg)
        for name, count in Counter(tool.name for tool in self.tools or []).items():
            if count > 1:
                msg = f"Tool {name!r} is listed twice"
                raise ValueError(msg)

    @property
    def effective_model(self) -> Model:
        """The Model the Turn uses: the one given, or the Agent's."""
        return self.agent.model if self.model is None else self.model

    @property
    def effective_model_params(self) -> dict[str, Any]:
        """The `model_params` of the Turn over those of the Agent, key by key."""
        return {**self.agent.model_params, **(self.model_params or {})}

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
