"""The base of Agent plugins."""

from abc import abstractmethod
from collections import Counter
from collections.abc import Mapping
from typing import Any, final

from pydantic import Field, SerializeAsAny, field_validator

from buckwheat.compactors.base import Compactor
from buckwheat.exceptions import AgentError, AgentFailedError
from buckwheat.message import Message
from buckwheat.model import CompletionRunner, Model
from buckwheat.plugin import Plugin
from buckwheat.tools.base import Tool


class Agent(Plugin):
    """Instructions with a default Model and default Tools, run on one agent framework."""

    name: str = Field(min_length=1)
    """The name of the Agent."""

    instructions: str = Field(min_length=1)
    """What the Agent is told to do."""

    model: Model
    """The Agent's default Model."""

    model_params: dict[str, Any] = Field(default_factory=dict, repr=False)
    """Extra arguments for the Agent's model calls, such as `temperature`; none if not set."""

    tools: list[SerializeAsAny[Tool]] = Field(default_factory=list)
    """The Agent's default Tools."""

    compactor: SerializeAsAny[Compactor] | None = None
    """The Compactor that shortens the Conversation of a Session; no compaction if not set."""

    max_model_calls: int | None = Field(default=None, gt=0, strict=True)
    """The most model calls the Agent may make in a Turn, not a Compactor's; no limit if not set."""

    @field_validator("tools")
    @classmethod
    def _tools_have_different_names(cls, tools: list[Tool]) -> list[Tool]:
        for name, count in Counter(tool.name for tool in tools).items():
            if count > 1:
                msg = f"Tool {name!r} is listed twice"
                raise ValueError(msg)
        return tools

    @final
    async def run(
        self,
        completion_runner: CompletionRunner,
        model: Model,
        messages: list[Message],
        tools: Mapping[str, Tool] | None = None,
    ) -> list[Message]:
        """Run the Agent once.

        Args:
            completion_runner: What calls a Model and records each call.
            model: The Model to call.
            messages: The Messages so far, ending with the new user Message.
            tools: The Tools that may be called, by name; none if omitted.

        Returns:
            The response Messages, at least one.

        Raises:
            AgentFailedError: If the run fails with an error that is not an AgentError, or returns
                anything but a non-empty list of Messages.
            AgentError: Any AgentError that the run raises passes through unchanged.
        """
        try:
            response_messages = await self._run(completion_runner, model, messages, tools or {})
        except AgentError:
            raise
        except Exception as error:
            msg = "Cannot run agent"
            raise AgentFailedError(msg) from error
        if not isinstance(response_messages, list):
            msg = (
                f"Cannot run agent: it returned {type(response_messages).__name__}, "
                "not a list of Messages"
            )
            raise AgentFailedError(msg)
        for message in response_messages:
            if not isinstance(message, Message):
                msg = (
                    f"Cannot run agent: it returned a list holding {type(message).__name__}, "
                    "not Messages"
                )
                raise AgentFailedError(msg)
        if not response_messages:
            msg = "Cannot run agent: it returned no Messages"
            raise AgentFailedError(msg)
        return response_messages

    @abstractmethod
    async def _run(
        self,
        completion_runner: CompletionRunner,
        model: Model,
        messages: list[Message],
        tools: Mapping[str, Tool],
    ) -> list[Message]:
        """Run the Agent on its framework.

        Args:
            completion_runner: What calls a Model and records each call.
            model: The Model to call.
            messages: The Messages so far, ending with the new user Message.
            tools: The Tools that may be called, by name.

        Returns:
            The response Messages, at least one.

        Raises:
            AgentFailedError: If the run fails.

        @public
        """
