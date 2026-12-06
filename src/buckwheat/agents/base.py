"""The base of Agent plugins."""

from abc import abstractmethod
from collections.abc import Mapping
from typing import Any, ClassVar, final

from pydantic import Field

from buckwheat.exceptions import AgentFailedError
from buckwheat.ledger import SpendLedger
from buckwheat.messages import Message
from buckwheat.model import Model
from buckwheat.plugin import Plugin
from buckwheat.tools.base import Tool


class Agent(Plugin):
    """Instructions with a default Model and default Tools, run on one agent framework."""

    _plugins: ClassVar[dict[str, type[Plugin]]] = {}
    _package_name: ClassVar[str] = "buckwheat.agents"

    instructions: str
    """What the Agent is told to do."""

    model_name: str
    """The name of the Agent's default Model."""

    model_params: dict[str, Any] = Field(default_factory=dict, repr=False)
    """Extra arguments for the Agent's model calls, such as `temperature`."""

    tool_names: list[str] = Field(default_factory=list)
    """The names of the Agent's default Tools."""

    max_model_calls: int | None = Field(default=None, gt=0, strict=True)
    """The most model calls in one Turn; no limit if not set."""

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
            The response Messages.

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
            The response Messages.

        Raises:
            AgentFailedError: If the run fails.

        @public
        """
