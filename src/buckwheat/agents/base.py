"""The base of Agent plugins."""

from abc import abstractmethod
from collections.abc import Mapping
from typing import Annotated, Any, ClassVar, final

from pydantic import BeforeValidator, Field, SerializeAsAny, field_validator

from buckwheat.compactors.base import Compactor
from buckwheat.exceptions import AgentFailedError
from buckwheat.ledger import SpendLedger
from buckwheat.messages import Message
from buckwheat.model import Model
from buckwheat.names import find_repeated_name
from buckwheat.plugin import Plugin
from buckwheat.registry import PluginRegistry
from buckwheat.tools.base import Tool


def _build_compactor(entry: object) -> object:
    # An entry of a configuration is built by its type; a Compactor is used as it is.
    return entry if isinstance(entry, Compactor) else Compactor.registry.build(entry)


CompactorEntry = Annotated[Compactor, BeforeValidator(_build_compactor), SerializeAsAny()]


class Agent(Plugin, package_name="buckwheat.agents"):
    """Instructions with a default Model and default Tools, run on one agent framework."""

    registry: ClassVar[PluginRegistry["Agent"]]

    name: str = Field(min_length=1)
    """The name of the Agent, which each of its Turns records."""

    instructions: str
    """What the Agent is told to do."""

    model: Model
    """The Agent's default Model."""

    model_params: dict[str, Any] = Field(default_factory=dict, repr=False)
    """Extra arguments for the Agent's model calls, such as `temperature`."""

    tools: list[SerializeAsAny[Tool]] = Field(default_factory=list)
    """The Agent's default Tools."""

    compactor: CompactorEntry | None = None
    """How the Conversation of a Session is shortened; never if not set."""

    max_model_calls: int | None = Field(default=None, gt=0, strict=True)
    """The most model calls in one Turn; no limit if not set."""

    @field_validator("tools")
    @classmethod
    def _tools_have_different_names(cls, tools: list[Tool]) -> list[Tool]:
        repeated_name = find_repeated_name(tools)
        if repeated_name is not None:
            msg = f"Tool {repeated_name!r} is listed twice"
            raise ValueError(msg)
        return tools

    @final
    async def run(
        self,
        model: Model,
        history: list[Message],
        tools: Mapping[str, Tool] | None = None,
        *,
        spend_ledger: SpendLedger,
    ) -> list[Message]:
        """Run the Agent once.

        Args:
            model: The Model to call.
            history: The Messages so far, ending with the new user Message.
            tools: The Tools that may be called, by name; none if omitted.
            spend_ledger: Where the tokens and cost are recorded.

        Returns:
            The response Messages, at least one.

        Raises:
            AgentFailedError: If the run fails.
        """
        response_messages = await self._run(
            model.with_params(self.model_params), history, tools or {}, spend_ledger=spend_ledger
        )
        if not (
            isinstance(response_messages, list)
            and all(isinstance(message, Message) for message in response_messages)
        ):
            msg = "Cannot run agent: it did not return a list of Messages"
            raise AgentFailedError(msg)
        if not response_messages:
            msg = "Cannot run agent: it returned no Messages"
            raise AgentFailedError(msg)
        return response_messages

    @abstractmethod
    async def _run(
        self,
        model: Model,
        history: list[Message],
        tools: Mapping[str, Tool],
        *,
        spend_ledger: SpendLedger,
    ) -> list[Message]:
        """Run the Agent on its framework.

        Args:
            model: The Model to call.
            history: The Messages so far, ending with the new user Message.
            tools: The Tools that may be called, by name.
            spend_ledger: Where the tokens and cost are recorded.

        Returns:
            The response Messages, at least one.

        Raises:
            AgentFailedError: If the run fails.

        @public
        """
